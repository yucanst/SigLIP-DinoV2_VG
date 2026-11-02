import argparse
import json
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset import GroundingPreprocessor, build_dataset
from src.model import DINO_MODEL_ID, SIGLIP_MODEL_ID, DinoEncoder, SiglipEncoder


class ImageFiles(Dataset):
    def __init__(self, files, preprocessor):
        self.files, self.preprocessor = files, preprocessor

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.preprocessor.process_image(Image.open(self.files[i]), ("dino", "siglip"))


def cache_split(args, preprocessor, dino, siglip, split):
    dataset = build_dataset(args.dataset, split, "train2014", preprocessor=preprocessor)
    images = dataset.unique_images()
    ids = sorted(images)[: args.max_images]
    row_of = {image_id: k for k, image_id in enumerate(ids)}
    examples = [e for e, (r, _) in enumerate(dataset.index) if dataset.image_ids[r] in row_of]
    stem = os.path.join(args.cache_dir, f"{args.dataset}_{split}")
    print(f"{split}: {len(ids)} images, {len(examples)} expressions")

    loader = DataLoader(ImageFiles([images[i] for i in ids], preprocessor), batch_size=args.batch_size, num_workers=args.num_workers)
    arrays, offset, grid = {}, 0, None
    with torch.no_grad():
        for batch in loader:
            feats = {"dino": dino(batch["dino_pixels"].to(args.device, torch.float16)),
                     "siglip": siglip(batch["siglip_pixels"].to(args.device, torch.float16))}
            for key, feat in feats.items():
                if key not in arrays:
                    arrays[key] = np.lib.format.open_memmap(f"{stem}_{key}.npy", mode="w+", dtype=np.float16,
                                                            shape=(len(ids), *feat.shape[1:]))
                arrays[key][offset: offset + len(feat)] = feat.cpu().numpy()
            grid = list(feats["dino"].shape[2:])
            offset += len(feats["dino"])
    for array in arrays.values():
        array.flush()

    texts = []
    with torch.no_grad():
        for start in range(0, len(examples), 256):
            chunk = [dataset.index[e] for e in examples[start: start + 256]]
            input_ids = torch.stack([preprocessor.process_text(dataset.sentences[r][c]) for r, c in chunk]).to(args.device)
            texts.append(siglip.encode_text(input_ids).cpu().numpy().astype(np.float16))
    texts = np.concatenate(texts)
    np.save(f"{stem}_text.npy", texts)
    np.save(f"{stem}_boxes.npy", np.array([dataset.get_box(e) for e in examples], dtype=np.float32))
    np.save(f"{stem}_image_row.npy", np.array([row_of[dataset.image_ids[dataset.index[e][0]]] for e in examples], dtype=np.int64))
    
    with open(f"{stem}_files.json", "w") as f:
        json.dump([images[i] for i in ids], f)
    with open(f"{stem}_texts.json", "w") as f:
        json.dump([dataset.sentences[r][c] for r, c in (dataset.index[e] for e in examples)], f)
    with open(f"{stem}_meta.json", "w") as f:
        json.dump({"n_images": len(ids), "n_expressions": len(examples), "dino_dim": dino.out_dim,
                   "siglip_dim": siglip.out_dim, "text_dim": int(texts.shape[-1]), "grid": grid,
                   "dino_model": DINO_MODEL_ID, "siglip_model": SIGLIP_MODEL_ID}, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["refcocog", "refcoco+"], default="refcoco+")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    os.makedirs(args.cache_dir, exist_ok=True)

    preprocessor = GroundingPreprocessor()
    dino, siglip = DinoEncoder(16, args.device), SiglipEncoder(16, args.device)
    for split in args.splits:
        cache_split(args, preprocessor, dino, siglip, split)