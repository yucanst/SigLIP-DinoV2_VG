import argparse
import gc
import os
import time
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from src.boxes import CORRECT_IOU, iou_giou
from src.dataset import CachedFeatures, GroundingPreprocessor, build_dataset, make_loader
from src.model import SIGLIP_V1_MODEL_ID, TEXT_LENGTH, DinoEncoder, SiglipEncoder
from src.utils import (checkpoint_path, forward_batch, forward_head, load_head, load_trained_model,
                       move_batch, move_cached, write_csv)
from src.vizualize import save_before_after, save_ranked
from src.zeroshot import heatmap_to_box, refine_heatmap_with_dino, siglip_gradcam

TRANSITIONS = ("correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong", "borderline_crossing")
SPATIAL_WORDS = {"left", "right", "front", "behind", "back", "top", "bottom", "middle", "center", "centre",
                 "next", "near", "far", "above", "below", "under", "beside", "between"}
COLOR_WORDS = {"red", "blue", "green", "yellow", "orange", "purple", "pink", "white", "black",
               "gray", "grey", "brown", "silver", "gold", "beige", "tan"}
QUANT_CONFIGS = [("fp16", 16, 16, "FP16"),
                 ("dino8", 8, 16, "INT8 DINOv2 only"), ("dino4", 4, 16, "INT4 DINOv2 only"),
                 ("siglip8", 16, 8, "INT8 SigLIP2 only"), ("siglip4", 16, 4, "INT4 SigLIP2 only"),
                 ("both8", 8, 8, "INT8 both"), ("both4", 4, 4, "INT4 both")]

def mean(values):
    return sum(values) / len(values) if values else 0.0

def make_result(text, file, gt, pred, heatmap=None):
    g, p = torch.tensor(gt), torch.tensor(pred)
    iou, giou = (v.item() for v in iou_giou(p, g))
    gt_area, pred_area = ((g[2] - g[0]) * (g[3] - g[1])).item(), ((p[2] - p[0]) * (p[3] - p[1])).item()
    if heatmap is not None:
        h, w = heatmap.shape
        row, col = divmod(heatmap.argmax().item(), w)
        point = ((col + 0.5) / w, (row + 0.5) / h)
    else:
        point = ((pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2)
    return {"text": text, "image_file": file, "gt_box": gt, "pred_box": pred, "iou": iou, "giou": giou,
            "center_dist": ((p[:2] + p[2:]) / 2 - (g[:2] + g[2:]) / 2).norm().item(),
            "gt_area": gt_area, "area_ratio": pred_area / gt_area if gt_area > 0 else 0.0,
            "correct": iou >= CORRECT_IOU,
            "pointing_hit": gt[0] <= point[0] <= gt[2] and gt[1] <= point[1] <= gt[3]}

def summarize(results, tag, stage):
    n = len(results)
    areas = sorted(r["gt_area"] for r in results)
    low, high = areas[n // 3], areas[2 * n // 3]
    sizes = {"small": [], "medium": [], "large": []}
    for r in results:
        sizes["small" if r["gt_area"] <= low else "medium" if r["gt_area"] <= high else "large"].append(r["iou"])
    return {"tag": tag, "stage": stage, "n": n,
            "mean_iou": mean([r["iou"] for r in results]), "mean_giou": mean([r["giou"] for r in results]),
            "acc@0.5": mean([r["iou"] >= 0.5 for r in results]), "acc@0.75": mean([r["iou"] >= 0.75 for r in results]),
            "pointing_acc": mean([r["pointing_hit"] for r in results]),
            "center_dist": mean([r["center_dist"] for r in results]), "area_ratio": mean([r["area_ratio"] for r in results]),
            **{f"iou_{k}": mean(v) for k, v in sizes.items()}}

def log_predictions(results, tag, tables):
    tables["predictions"].extend({"tag": tag, "i": i, "image": r["image_file"], "iou": r["iou"]} for i, r in enumerate(results))

def prompt_breakdown(results, tag):
    groups = {}
    for r in results:
        words = [w.strip(".,;:!?") for w in r["text"].lower().split()]
        keys = [("length", "short (<=5 words)" if len(words) <= 5 else "medium (6-9)" if len(words) <= 9 else "long (>=10)"),
                ("spatial", "has spatial word" if SPATIAL_WORDS & set(words) else "no spatial word"),
                ("color", "has color word" if COLOR_WORDS & set(words) else "no color word")]
        for key in keys:
            groups.setdefault(key, []).append(r)
    return [{"tag": tag, "group_type": kind, "group": group, "n": len(rs),
             "mean_iou": mean([r["iou"] for r in rs]), "acc@0.5": mean([r["correct"] for r in rs])}
            for (kind, group), rs in sorted(groups.items())]

def classify(before, after, margin):
    if before["correct"] == after["correct"]:
        return "correct_to_correct" if before["correct"] else "wrong_to_wrong"
    if abs(after["iou"] - before["iou"]) < margin:
        return "borderline_crossing"
    return "correct_to_wrong" if before["correct"] else "wrong_to_correct"

def compare(before, after, labels, name, args, top=2):
    pairs = [(b, a, classify(b, a, args.flip_margin)) for b, a in zip(before, after)]
    row = {"comparison": name, "before": labels[0], "after": labels[1], "flip_margin": args.flip_margin}
    for kind in TRANSITIONS:
        row[kind] = sum(c == kind for _, _, c in pairs)
        row[f"{kind}_pct"] = row[kind] / max(len(pairs), 1)
    for kind in ("correct_to_wrong", "wrong_to_correct"):
        flips = sorted((p for p in pairs if p[2] == kind), key=lambda p: -abs(p[1]["iou"] - p[0]["iou"]))
        for i, (b, a, _) in enumerate(flips[:top]):
            save_before_after(b, a, labels[0], labels[1], os.path.join(args.output_dir, "before_after", name, f"{kind}_{i}.png"))
    print(f"[{name}] " + " ".join(f"{k}={row[k]}" for k in TRANSITIONS))
    return row

def check_alignment(dataset, cached):
    if len(dataset) != len(cached):
        raise RuntimeError(f"pixel dataset ({len(dataset)}) and cache ({len(cached)}) differ; rebuild the test cache without --max_images")
    for k in {0, len(cached) // 2, len(cached) - 1}:
        if max(abs(a - b) for a, b in zip(dataset.get_box(k), cached.box_of(k))) > 1e-4:
            raise RuntimeError("pixel dataset and cache are misaligned")

def save_tables(tables, directory):
    for name, rows in tables.items():
        write_csv(os.path.join(directory, f"{name}.csv"), rows)
    print(f"saved {', '.join(n for n, r in tables.items() if r)} to {directory}")

def timed(name, fn, *fn_args):
    start = time.perf_counter()
    out = fn(*fn_args)
    print(f"[{name}] finished in {time.perf_counter() - start:.0f}s")
    return out

def run_reference(dataset, args, tables):
    boxes = [dataset.get_box(i) for i in range(len(dataset))]
    prior = [mean([b[j] for b in boxes]) for j in range(4)]
    tables["results_summary"].append(summarize([make_result("", None, b, prior) for b in boxes], f"{args.dataset}_oracle_mean_box", "reference"))
    print(tables["results_summary"][-1])

def run_understanding(args, dataset, tables):
    dataset.configure("combined", keep_image=True)
    v1_processor = AutoProcessor.from_pretrained(SIGLIP_V1_MODEL_ID)
    dino, siglip2 = DinoEncoder(16, args.device), SiglipEncoder(16, args.device)
    siglip1 = SiglipEncoder(16, args.device, model_id=SIGLIP_V1_MODEL_ID)
    results = {"siglip_v1": [], "siglip2": [], "fused": []}
    embeds = {"siglip_v1": [], "siglip2": []}

    for raw in make_loader(dataset, args.batch_size, False, args.num_workers):
        batch = move_batch(raw, args.device)
        texts = raw["texts"]
        v1_pixels = v1_processor(images=raw["images"], return_tensors="pt")["pixel_values"].to(args.device, torch.float16)
        v1_ids = v1_processor(text=[t.lower() for t in texts], return_tensors="pt", padding="max_length",
                              max_length=TEXT_LENGTH, truncation=True)["input_ids"].to(args.device)
        cam1, img1, txt1 = siglip_gradcam(siglip1, v1_pixels, v1_ids)
        cam2, img2, txt2 = siglip_gradcam(siglip2, batch["siglip_pixels"], batch["input_ids"])
        maps = {"siglip_v1": cam1, "siglip2": cam2, "fused": refine_heatmap_with_dino(cam2, dino(batch["dino_pixels"]))}
        for name, heatmaps in maps.items():
            for k, hm in enumerate(heatmaps):
                results[name].append(make_result(texts[k], raw["files"][k], raw["boxes"][k].tolist(), heatmap_to_box(hm), hm))
        embeds["siglip_v1"].append((img1, txt1))
        embeds["siglip2"].append((img2, txt2))

    for name, pairs in embeds.items():
        img, txt = (torch.cat(t) for t in zip(*pairs))
        print(f"[alignment check] {name}: matched cos {(img * txt).sum(-1).mean():.3f} "
              f"vs mismatched {(img * txt.roll(1, 0)).sum(-1).mean():.3f} (matched should be higher)")
    for name, rs in results.items():
        tag = f"{args.dataset}_untrained_{name}"
        tables["results_summary"].append(summarize(rs, tag, "untrained"))
        tables["prompt_breakdown"].extend(prompt_breakdown(rs, tag))
        log_predictions(rs, tag, tables)
        print(tables["results_summary"][-1])
    tables["transitions"].append(compare(results["siglip_v1"], results["siglip2"], ("SigLIP v1", "SigLIP2"), "untrained_v1_to_v2", args))
    tables["transitions"].append(compare(results["siglip2"], results["fused"], ("SigLIP2", "SigLIP2+DINOv2"), "untrained_siglip2_to_fused", args))
    return results

@torch.no_grad()
def predict_cached(head, cached, args):
    amp = args.device.startswith("cuda")
    results = []
    for raw in DataLoader(cached, batch_size=args.batch_size, shuffle=False):
        out = forward_head(head, move_cached(raw, args.device), amp)
        boxes, heatmaps = out["box"].float().cpu(), torch.sigmoid(out["heatmap"].float()).cpu()
        for k, i in enumerate(raw["index"].tolist()):
            results.append(make_result(cached.text_of(i), cached.file_of(i), raw["boxes"][k].tolist(), boxes[k].tolist(), heatmaps[k]))
    return results

def run_trained(args, dataset, untrained, tables):
    trained = {}
    for mode in ("siglip", "dino", "combined"):
        path = checkpoint_path(args.checkpoint_dir, args.dataset, mode, args.run_name)
        if not os.path.exists(path):
            print(f"skipping {mode}: no checkpoint at {path}")
            continue
        cached = CachedFeatures(args.cache_dir, args.dataset, "test", mode, args.max_samples)
        check_alignment(dataset, cached)
        trained[mode] = predict_cached(load_head(path, mode, cached.meta, args.device), cached, args)
        tag = f"{args.dataset}_trained_{mode}"
        tables["results_summary"].append({**summarize(trained[mode], tag, "trained"), "mode": mode})
        tables["prompt_breakdown"].extend(prompt_breakdown(trained[mode], tag))
        log_predictions(trained[mode], tag, tables)
        print(tables["results_summary"][-1])
    if "combined" in trained:
        save_ranked(trained["combined"], "trained SigLIP2+DINOv2", os.path.join(args.output_dir, "best_worst"))
    steps = [(untrained and untrained["fused"], trained.get("combined"), ("untrained SigLIP2+DINOv2", "trained SigLIP2+DINOv2"), "untrained_to_trained_combined"),
             (untrained and untrained["siglip2"], trained.get("siglip"), ("untrained SigLIP2", "trained SigLIP2"), "untrained_to_trained_siglip"),
             (trained.get("siglip"), trained.get("combined"), ("trained SigLIP2", "trained SigLIP2+DINOv2"), "trained_siglip_to_combined")]
    for before, after, labels, name in steps:
        if before and after:
            tables["transitions"].append(compare(before, after, labels, name, args))
    return trained

def prepare_pixels(dataset, args):
    dataset.configure("combined")
    chunks = {"dino_pixels": [], "siglip_pixels": [], "input_ids": [], "boxes": []}
    texts, files = [], []
    for raw in make_loader(dataset, 64, False, args.num_workers):
        chunks["dino_pixels"].append(raw["dino_pixels"].half())
        chunks["siglip_pixels"].append(raw["siglip_pixels"].half())
        chunks["input_ids"].append(raw["input_ids"])
        chunks["boxes"].append(raw["boxes"])
        texts += raw["texts"]
        files += raw["files"]
    data = {k: torch.cat(v) for k, v in chunks.items()}
    data["texts"], data["files"] = texts, files
    return data

@torch.no_grad()
def predict_pixels(model, data, args):
    amp = args.device.startswith("cuda")
    results = []
    for start in range(0, len(data["boxes"]), args.batch_size):
        part = slice(start, start + args.batch_size)
        batch = {"dino_pixels": data["dino_pixels"][part].to(args.device),
                 "siglip_pixels": data["siglip_pixels"][part].to(args.device),
                 "input_ids": data["input_ids"][part].to(args.device)}
        out = forward_batch(model, batch, amp)
        boxes, heatmaps = out["box"].float().cpu(), torch.sigmoid(out["heatmap"].float()).cpu()
        for k in range(len(boxes)):
            i = start + k
            results.append(make_result(data["texts"][i], data["files"][i], data["boxes"][i].tolist(), boxes[k].tolist(), heatmaps[k]))
    return results

def run_quantization(args, dataset, trained, tables):
    path = checkpoint_path(args.checkpoint_dir, args.dataset, "combined", args.run_name)
    if not os.path.exists(path):
        print(f"skipping quantization: no checkpoint at {path}")
        return
    data = timed("preprocess test images", prepare_pixels, dataset, args)
    reference = None
    for name, dino_bits, siglip_bits, label in QUANT_CONFIGS:
        gc.collect()
        torch.cuda.empty_cache()
        start = time.perf_counter()
        model = load_trained_model(path, "combined", dino_bits, siglip_bits, args.device)
        results = predict_pixels(model, data, args)
        tag = f"{args.dataset}_quant_{name}"
        row = {**summarize(results, tag, "quantization"), "config": name, "label": label,
               "dino_bits": dino_bits, "siglip_bits": siglip_bits,
               "weights_mb": model.dino.memory_footprint_mb() + model.siglip.memory_footprint_mb(),
               "seconds": time.perf_counter() - start}
        if reference is None:
            reference = (results, row)
            if trained and "combined" in trained:
                gap = mean([abs(a["iou"] - b["iou"]) for a, b in zip(results, trained["combined"])])
                print(f"[consistency] FP16 live pipeline vs cached features: mean |IoU difference| = {gap:.4f} (expect close to 0)")
        else:
            row["delta_mean_iou"] = row["mean_iou"] - reference[1]["mean_iou"]
            row["delta_acc@0.5"] = row["acc@0.5"] - reference[1]["acc@0.5"]
            tables["transitions"].append(compare(reference[0], results, ("combined FP16", f"combined {label}"), f"quant_{name}", args, top=1))
        tables["results_summary"].append(row)
        log_predictions(results, tag, tables)
        print(row)
        del model
        save_tables(tables, args.output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["refcocog", "refcoco+"], default="refcoco+")
    parser.add_argument("--coco_dir", default="train2014")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--flip_margin", type=float, default=0.05)
    parser.add_argument("--checkpoint_dir", default="jxu124_checkpoints")
    parser.add_argument("--run_name", default="final")
    parser.add_argument("--stages", nargs="+", default=["understanding", "trained", "quantization"],
                        choices=["understanding", "trained", "quantization"])
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output_dir = args.output_dir or os.path.join("results", args.run_name, args.dataset)
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = build_dataset(args.dataset, "test", args.coco_dir, args.max_samples, GroundingPreprocessor())
    print(f"test examples: {len(dataset)}")
    tables = {"results_summary": [], "transitions": [], "prompt_breakdown": [], "predictions": []}
    untrained, trained = None, None
    try:
        timed("reference", run_reference, dataset, args, tables)
        if "understanding" in args.stages:
            untrained = timed("understanding", run_understanding, args, dataset, tables)
            save_tables(tables, args.output_dir)
        if "trained" in args.stages:
            trained = timed("trained", run_trained, args, dataset, untrained, tables)
            save_tables(tables, args.output_dir)
        if "quantization" in args.stages:
            timed("quantization", run_quantization, args, dataset, trained, tables)
    finally:
        save_tables(tables, args.output_dir)