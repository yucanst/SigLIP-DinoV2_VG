import argparse
import gc
import itertools
import os
import torch

from src.model import DINO_INPUT_SIZE, SIGLIP_INPUT_SIZE, TEXT_LENGTH, VisualGroundingModel
from src.utils import forward_batch, write_csv

BITS = {"fp16": 16, "int8": 8, "nf4": 4}

def median_latency_ms(model, batch, warmup, iters):
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            forward_batch(model, batch, True)
        torch.cuda.synchronize()
        for _ in range(iters):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            forward_batch(model, batch, True)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join("results", "compute.csv"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    batch = {
        "dino_pixels": torch.randn(1, 3, DINO_INPUT_SIZE, DINO_INPUT_SIZE, device="cuda", dtype=torch.float16),
        "siglip_pixels": torch.randn(1, 3, SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE, device="cuda", dtype=torch.float16),
        "input_ids": torch.randint(0, 1000, (1, TEXT_LENGTH), device="cuda"),
    }

    rows, baseline = [], None
    for dino, siglip in itertools.product(BITS, BITS):
        gc.collect()
        torch.cuda.empty_cache()
        model = VisualGroundingModel(BITS[dino], BITS[siglip], "combined", "cuda")
        model.head.eval()
        weight_mb = model.dino.memory_footprint_mb() + model.siglip.memory_footprint_mb()
        baseline = baseline or weight_mb
        rows.append({"config": f"dino-{dino}_siglip-{siglip}",
                     "latency_ms": round(median_latency_ms(model, batch, args.warmup, args.iters), 3),
                     "weight_mb": round(weight_mb, 1),
                     "compression_ratio": round(baseline / weight_mb, 3)})
        write_csv(args.output, rows)
        print(rows[-1])
        del model
    print(f"wrote {args.output}")