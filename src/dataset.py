import json
import os
import random
import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoProcessor

from src.model import DINO_INPUT_SIZE, DINO_MODEL_ID, SIGLIP_INPUT_SIZE, SIGLIP_MODEL_ID, TEXT_LENGTH

HF_IDS = {"refcoco+": "jxu124/refcocoplus", "refcocog": "jxu124/refcocog"}
VIEWS = {"dino": ("dino",), "siglip": ("siglip",), "combined": ("dino", "siglip")}


class GroundingPreprocessor:
    def __init__(self):
        self.dino_processor = AutoImageProcessor.from_pretrained(
            DINO_MODEL_ID, do_center_crop=False, size={"height": DINO_INPUT_SIZE, "width": DINO_INPUT_SIZE}
        )
        self.siglip_processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        probe = Image.new("RGB", (640, 480), (0, 0, 0))
        probe.paste((255, 255, 255), (0, 0, 32, 480))
        for name, processor, size in (("dino", self.dino_processor, DINO_INPUT_SIZE), ("siglip", self.siglip_processor, SIGLIP_INPUT_SIZE)):
            pixels = processor(images=probe, return_tensors="pt")["pixel_values"][0]
            if tuple(pixels.shape[-2:]) != (size, size) or pixels[:, :, :4].mean() <= pixels[:, :, size // 2].mean():
                raise RuntimeError(f"{name} preprocessing does not preserve the full frame at {size}x{size}")

    def process_image(self, image, views):
        image = image.convert("RGB")
        out = {}
        if "dino" in views:
            out["dino_pixels"] = self.dino_processor(images=image, return_tensors="pt")["pixel_values"][0]
        if "siglip" in views:
            out["siglip_pixels"] = self.siglip_processor(images=image, return_tensors="pt")["pixel_values"][0]
        return out

    def process_text(self, text):
        tokens = self.siglip_processor(text=[text.lower()], return_tensors="pt", padding="max_length",
                                       max_length=TEXT_LENGTH, truncation=True)
        return tokens["input_ids"][0]


def split_names(available, split):
    if split == "train":
        return ["train"]
    if split == "val":
        return [n for n in available if n in ("validation", "val")]
    return [n for n in available if n not in ("train", "validation", "val")]

def check_box_format(data, n=25):
    for i in range(min(n, len(data))):
        row = data[i]
        x, y, w, h = json.loads(row["raw_anns"])["bbox"]
        x0, y0, x1, y1 = row["bbox"]
        if max(abs(x - x0), abs(y - y0), abs(x + w - x1), abs(y + h - y1)) > 1.0:
            raise ValueError("bbox is not [x0, y0, x1, y1] in pixels; the dataset format differs from what the loader expects")


class CachedFeatures(Dataset):
    def __init__(self, cache_dir, name, split, mode, max_samples=None, seed=0):
        self.stem = os.path.join(cache_dir, f"{name}_{split}")
        with open(f"{self.stem}_meta.json") as f:
            self.meta = json.load(f)
        self.image_keys = [k for k in ("dino", "siglip") if k in VIEWS[mode]]
        self.index = list(range(self.meta["n_expressions"]))
        if max_samples is not None and max_samples < len(self.index):
            self.index = random.Random(seed).sample(self.index, max_samples)
        self._arrays, self._lists = {}, {}

    def __len__(self):
        return len(self.index)

    def _array(self, key):
        if key not in self._arrays:
            self._arrays[key] = np.load(f"{self.stem}_{key}.npy", mmap_mode="r")
        return self._arrays[key]

    def _list(self, key):
        if key not in self._lists:
            with open(f"{self.stem}_{key}.json") as f:
                self._lists[key] = json.load(f)
        return self._lists[key]

    def box_of(self, k):
        return self._array("boxes")[self.index[k]].tolist()

    def text_of(self, i):
        return self._list("texts")[i]

    def file_of(self, i):
        return self._list("files")[int(self._array("image_row")[i])]

    def __getitem__(self, k):
        i = self.index[k]
        row = int(self._array("image_row")[i])
        vision = torch.cat([torch.from_numpy(np.array(self._array(key)[row])) for key in self.image_keys], dim=0)
        return {"vision": vision, "text": torch.from_numpy(np.array(self._array("text")[i])),
                "boxes": torch.from_numpy(np.array(self._array("boxes")[i])), "index": torch.tensor(i)}


class RefCOCODataset(Dataset):
    def __init__(self, name, split, coco_dir, preprocessor=None, max_samples=None, seed=0):
        parts = load_dataset(HF_IDS[name])
        chosen = split_names(list(parts.keys()), split)
        print(f"{name} {split}: using partitions {chosen} of {list(parts.keys())}")
        data = concatenate_datasets([parts[n] for n in chosen])
        check_box_format(data)
        keep = ("bbox", "raw_image_info", "raw_sentences")
        columns = data.remove_columns([c for c in data.column_names if c not in keep])
        infos = [json.loads(s) for s in columns["raw_image_info"]]
        self.boxes_xyxy = [list(b) for b in columns["bbox"]]
        self.sizes = [(i["width"], i["height"]) for i in infos]
        self.files = [os.path.join(coco_dir, i["file_name"]) for i in infos]
        self.image_ids = [i["id"] for i in infos]
        self.sentences = [[s["sent"] for s in json.loads(t)] for t in columns["raw_sentences"]]
        self.index = [(r, c) for r, caps in enumerate(self.sentences) for c in range(len(caps))]
        if max_samples is not None and max_samples < len(self.index):
            self.index = random.Random(seed).sample(self.index, max_samples)
        if not os.path.exists(self.files[0]):
            raise FileNotFoundError(f"{self.files[0]} not found; set --coco_dir to the folder that contains train2014/")
        self.preprocessor = preprocessor or GroundingPreprocessor()
        self.views, self.keep_image = VIEWS["combined"], False

    def configure(self, mode, keep_image=False):
        self.views, self.keep_image = VIEWS[mode], keep_image

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _normalize(box, size):
        (x0, y0, x1, y1), (w, h) = box, size
        return [max(0.0, x0) / w, max(0.0, y0) / h, min(float(w), x1) / w, min(float(h), y1) / h]

    def get_box(self, idx):
        r = self.index[idx][0]
        return self._normalize(self.boxes_xyxy[r], self.sizes[r])

    def unique_images(self):
        return {self.image_ids[r]: self.files[r] for r, _ in self.index}

    def __getitem__(self, idx):
        r, c = self.index[idx]
        image = Image.open(self.files[r]).convert("RGB")
        text = self.sentences[r][c]
        sample = {
            "input_ids": self.preprocessor.process_text(text),
            "box": torch.tensor(self._normalize(self.boxes_xyxy[r], image.size), dtype=torch.float32),
            "text": text,
            "file": self.files[r],
            **self.preprocessor.process_image(image, self.views),
        }
        if self.keep_image:
            sample["image"] = image
        return sample


def build_dataset(name, split, coco_dir, max_samples=None, preprocessor=None):
    return RefCOCODataset(name, split, coco_dir, preprocessor, max_samples)

def collate(batch):
    out = {"input_ids": torch.stack([b["input_ids"] for b in batch]),
           "boxes": torch.stack([b["box"] for b in batch]),
           "files": [b["file"] for b in batch],
           "texts": [b["text"] for b in batch]}
    for key in ("dino_pixels", "siglip_pixels"):
        if key in batch[0]:
            out[key] = torch.stack([b[key] for b in batch])
    if "image" in batch[0]:
        out["images"] = [b["image"] for b in batch]
    return out

def make_loader(dataset, batch_size, shuffle, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)