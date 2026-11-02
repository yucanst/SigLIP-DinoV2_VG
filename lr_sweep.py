import argparse
import json
import os
import matplotlib.pyplot as plt
import torch

from src.utils import write_csv
from train import add_training_args, fit, setup

def plot_sweep(histories, diverged, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (key, label) in zip(axes, (("val_iou", "validation mean IoU"), ("val_loss", "validation loss"), ("train_loss", "training loss"))):
        for lr, rows in histories.items():
            ax.plot([r["epoch"] + 1 for r in rows], [r[key] for r in rows], marker="o",
                    label=f"lr={lr:g}" + (" (diverged)" if diverged[lr] else ""))
        ax.set(xlabel="epoch", ylabel=label, title=label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_training_args(parser)
    parser.set_defaults(epochs=8)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-2, 1e-3, 1e-4, 1e-5])
    parser.add_argument("--tie_margin", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()
    out_dir = args.output_dir or os.path.join("results", "lr_sweep", f"{args.dataset}_{args.mode}")
    os.makedirs(out_dir, exist_ok=True)

    make_head, config, loaders = setup(args)
    histories, diverged = {}, {}
    for lr in args.lrs:
        torch.manual_seed(args.seed)
        head = make_head()
        histories[lr], diverged[lr] = fit(head, config, loaders, args, lr=lr, epochs=args.epochs, tag=f"lr={lr:g}")

    summary = []
    for lr, rows in histories.items():
        best = max(rows, key=lambda r: r["val_iou"]) if rows else None
        summary.append({"lr": lr, "diverged": diverged[lr], "epochs_run": len(rows),
                        "best_val_iou": best["val_iou"] if best else float("nan"),
                        "best_epoch": best["epoch"] + 1 if best else None,
                        "last_val_iou": rows[-1]["val_iou"] if rows else float("nan"),
                        "last_train_loss": rows[-1]["train_loss"] if rows else float("nan")})
    write_csv(os.path.join(out_dir, "lr_curves.csv"), [{"lr": lr, **r} for lr, rows in histories.items() for r in rows])
    write_csv(os.path.join(out_dir, "lr_summary.csv"), summary)
    plot_sweep(histories, diverged, os.path.join(out_dir, "lr_sweep.png"),
               f"{args.dataset} / {args.mode}: first {args.epochs} epochs, seed {args.seed}")
    for row in summary:
        print(row)

    candidates = [s for s in summary if not s["diverged"] and s["epochs_run"] == args.epochs]
    if not candidates:
        raise SystemExit("every learning rate diverged; widen the grid downwards")
    top = max(s["best_val_iou"] for s in candidates)
    chosen = min((s for s in candidates if top - s["best_val_iou"] <= args.tie_margin), key=lambda s: s["lr"])
    with open(os.path.join(out_dir, "best_lr.json"), "w") as f:
        json.dump({"lr": chosen["lr"], "best_val_iou": chosen["best_val_iou"]}, f, indent=2)
    print(f"selected lr = {chosen['lr']:g} (peak val IoU {chosen['best_val_iou']:.4f} at epoch {chosen['best_epoch']})")
    if chosen["best_epoch"] == args.epochs:
        print("note: still improving at the last epoch; a lower rate may catch up with longer training")