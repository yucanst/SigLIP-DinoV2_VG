import argparse
import os
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.boxes import CORRECT_IOU, gaussian_heatmap_target, giou_loss, iou_giou
from src.dataset import CachedFeatures
from src.model import GroundingHead
from src.utils import append_csv_row, checkpoint_path, forward_head, move_cached

def add_training_args(parser):
    parser.add_argument("--dataset", choices=["refcocog", "refcoco+"], default="refcoco+")
    parser.add_argument("--mode", choices=["dino", "siglip", "combined"], default="combined")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--max_samples", type=int, default=80512)
    parser.add_argument("--val_max_samples", type=int, default=4896)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--connector_layers", type=int, choices=[2, 3], default=3)
    parser.add_argument("--heatmap_weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

def setup(args):
    train_set = CachedFeatures(args.cache_dir, args.dataset, "train", args.mode, args.max_samples)
    val_set = CachedFeatures(args.cache_dir, args.dataset, "val", args.mode, args.val_max_samples)
    print(f"train {len(train_set)} | val {len(val_set)}")
    meta = train_set.meta
    vision_dim = {"dino": meta["dino_dim"], "siglip": meta["siglip_dim"], "combined": meta["dino_dim"] + meta["siglip_dim"]}[args.mode]
    config = {"hidden_dim": args.hidden_dim, "dropout": args.dropout, "connector_layers": args.connector_layers}
    make_head = lambda: GroundingHead(vision_dim, meta["text_dim"], **config).to(args.device)
    loaders = tuple(DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
                               persistent_workers=args.num_workers > 0)
                    for ds, shuffle in ((train_set, True), (val_set, False)))
    return make_head, config, loaders

def compute_loss(out, boxes, heatmap_weight):
    box_loss = giou_loss(out["box"].float(), boxes)
    h, w = out["heatmap"].shape[-2:]
    heatmap_loss = F.binary_cross_entropy_with_logits(out["heatmap"].float(), gaussian_heatmap_target(boxes, h, w))
    return box_loss + heatmap_weight * heatmap_loss, box_loss, heatmap_loss

def run_epoch(head, loader, args, amp, optimizer=None, scaler=None, tag="", epoch=0):
    training = optimizer is not None
    head.train(training)
    loss_sum, iou_sum, hits, n = 0.0, 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for step, raw in enumerate(loader):
            batch = move_cached(raw, args.device)
            out = forward_head(head, batch, amp)
            loss, box_loss, heatmap_loss = compute_loss(out, batch["boxes"], args.heatmap_weight)
            if not torch.isfinite(loss):
                return None
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if step % 200 == 0:
                    print(f"[{tag}] epoch {epoch} step {step} loss {loss.item():.4f} (box {box_loss.item():.4f}, heatmap {heatmap_loss.item():.4f})")
            iou = iou_giou(out["box"].detach().float(), batch["boxes"])[0]
            loss_sum += loss.item()
            iou_sum += iou.sum().item()
            hits += (iou >= CORRECT_IOU).sum().item()
            n += iou.numel()
    return {"loss": loss_sum / len(loader), "iou": iou_sum / n, "acc": hits / n}

def fit(head, config, loaders, args, *, lr, epochs, patience=None, checkpoint=None, log_path=None, tag=""):
    train_loader, val_loader = loaders
    amp = args.device.startswith("cuda")
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=3)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs-3, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[3])
    history, best, stale = [], -1.0, 0
    for epoch in range(epochs):
        train = run_epoch(head, train_loader, args, amp, optimizer, scaler, tag, epoch)
        val = run_epoch(head, val_loader, args, amp) if train else None
        scheduler.step()
        if train is None or val is None:
            print(f"[{tag}] non-finite loss at epoch {epoch}; stopping this run")
            return history, True
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        if log_path:
            append_csv_row(log_path, row)
        print(f"[{tag}] " + " ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "epoch"))
        if val["iou"] > best:
            best, stale = val["iou"], 0
            if checkpoint:
                torch.save({"head": head.state_dict(), "config": config}, checkpoint)
        else:
            stale += 1
            if patience is not None and stale >= patience:
                print(f"[{tag}] early stopping at epoch {epoch}")
                break
    return history, False

def plot_curves(history, path, title):
    epochs = [r["epoch"] for r in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for split in ("train", "val"):
        ax1.plot(epochs, [r[f"{split}_loss"] for r in history], label=split)
        ax2.plot(epochs, [r[f"{split}_iou"] for r in history], label=f"{split} mean IoU")
        ax2.plot(epochs, [r[f"{split}_acc"] for r in history], "--", label=f"{split} acc@0.5")
    ax1.set(xlabel="epoch", ylabel="loss", title=f"{title} loss")
    ax2.set(xlabel="epoch", ylabel="score", title=f"{title} IoU / accuracy")
    ax1.legend()
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_training_args(parser)
    parser.add_argument("--run_name", default="final")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--checkpoint_dir", default="jxu124_checkpoints")
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    output = checkpoint_path(args.checkpoint_dir, args.dataset, args.mode, args.run_name)
    stem = output[: -len("_head.pt")]
    log_path = f"{stem}_training_log.csv"
    if os.path.exists(log_path):
        os.remove(log_path)

    make_head, config, loaders = setup(args)
    head = make_head()
    print(f"trainable parameters: {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M")
    history, _ = fit(head, config, loaders, args, lr=args.lr, epochs=args.epochs, patience=args.patience,
                     checkpoint=output, log_path=log_path, tag=os.path.basename(stem))
    plot_curves(history, f"{stem}_training_curve.png", os.path.basename(stem))
    print(f"best val IoU {max(r['val_iou'] for r in history):.4f} -> {output}")