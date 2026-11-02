import csv
import os
import torch

from src.model import GroundingHead, VisualGroundingModel

def checkpoint_path(checkpoint_dir, dataset, mode, run_name=""):
    suffix = f"_{run_name}" if run_name else ""
    return os.path.join(checkpoint_dir, f"{dataset}_{mode}{suffix}_head.pt")

def move_cached(raw, device):
    return {k: v.to(device, non_blocking=True) for k, v in raw.items()}

def forward_head(head, batch, use_amp=False):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        heatmap, box = head(batch["vision"], batch["text"])
    return {"heatmap": heatmap, "box": box}

def move_batch(raw, device):
    batch = {"input_ids": raw["input_ids"].to(device), "boxes": raw["boxes"].to(device)}
    for key in ("dino_pixels", "siglip_pixels"):
        if key in raw:
            batch[key] = raw[key].to(device, dtype=torch.float16)
    return batch

def forward_batch(model, batch, use_amp=False):
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        return model(dino_pixels=batch.get("dino_pixels"), siglip_pixels=batch.get("siglip_pixels"), input_ids=batch["input_ids"])

def load_trained_model(path, mode, dino_bits, siglip_bits, device):
    state = torch.load(path, map_location="cpu")
    model = VisualGroundingModel(dino_bits, siglip_bits, mode, device, **state["config"])
    model.head.load_state_dict(state["head"])
    model.head.eval()
    return model

def load_head(path, mode, meta, device):
    state = torch.load(path, map_location="cpu")
    vision_dim = {"dino": meta["dino_dim"], "siglip": meta["siglip_dim"], "combined": meta["dino_dim"] + meta["siglip_dim"]}[mode]
    head = GroundingHead(vision_dim, meta["text_dim"], **state["config"]).to(device)
    head.load_state_dict(state["head"])
    return head.eval()

def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)

def append_csv_row(path, row):
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
