import torch
import torch.nn as nn
from transformers import AutoModel, BitsAndBytesConfig

DINO_MODEL_ID = "facebook/dinov2-base"
SIGLIP_MODEL_ID = "google/siglip2-base-patch16-224"
SIGLIP_V1_MODEL_ID = "google/siglip-base-patch16-224"
DINO_INPUT_SIZE = 196
SIGLIP_INPUT_SIZE = 224
TEXT_LENGTH = 64

def build_quant_config(bits):
    if bits == 16:
        return None
    if bits == 8:
        return BitsAndBytesConfig(load_in_8bit=True)
    if bits == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    raise ValueError(f"unsupported bit-width: {bits}")

def load_backbone(model_id, bits, device):
    qc = build_quant_config(bits)
    if qc is not None:
        model = AutoModel.from_pretrained(model_id, quantization_config=qc, device_map={"": device}, dtype=torch.float16)
    else:
        model = AutoModel.from_pretrained(model_id, dtype=torch.float16).to(device)
    return model.eval().requires_grad_(False)


class DinoEncoder(nn.Module):
    def __init__(self, bits=16, device="cuda"):
        super().__init__()
        self.model = load_backbone(DINO_MODEL_ID, bits, device)
        self.out_dim = self.model.config.hidden_size

    @torch.no_grad()
    def forward(self, pixel_values):
        tokens = self.model(pixel_values=pixel_values).last_hidden_state[:, 1:, :]
        patch = self.model.config.patch_size
        h, w = pixel_values.shape[2] // patch, pixel_values.shape[3] // patch
        return tokens.reshape(len(tokens), h, w, -1).permute(0, 3, 1, 2).contiguous()

    def memory_footprint_mb(self):
        return self.model.get_memory_footprint() / 1024 ** 2


class SiglipEncoder(nn.Module):
    def __init__(self, bits=16, device="cuda", model_id=SIGLIP_MODEL_ID):
        super().__init__()
        self.model = load_backbone(model_id, bits, device)
        self.out_dim = self.model.config.vision_config.hidden_size
        self.text_dim = self.encode_text(torch.zeros(1, TEXT_LENGTH, dtype=torch.long, device=device)).shape[-1]

    @torch.no_grad()
    def forward(self, pixel_values):
        tokens = self.model.vision_model(pixel_values=pixel_values).last_hidden_state
        side = int(tokens.shape[1] ** 0.5)
        return tokens.reshape(len(tokens), side, side, -1).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def encode_text(self, input_ids):
        return self.model.text_model(input_ids=input_ids).pooler_output

    def memory_footprint_mb(self):
        return self.model.get_memory_footprint() / 1024 ** 2


def conv1x1(in_dim, out_dim):
    return nn.Conv2d(in_dim, out_dim, kernel_size=1)

def mlp(layer, in_dim, out_dim, layers):
    modules = [layer(in_dim, out_dim)]
    for _ in range(layers - 1):
        modules += [nn.GELU(), layer(out_dim, out_dim)]
    return nn.Sequential(*modules)


class GroundingHead(nn.Module):
    def __init__(self, vision_dim, text_dim, hidden_dim=256, dropout=0.1, connector_layers=3):
        super().__init__()
        self.connector = mlp(conv1x1, vision_dim, hidden_dim, connector_layers)
        self.text_proj = mlp(nn.Linear, text_dim, hidden_dim, 2)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.heatmap_head = conv1x1(hidden_dim, 1)
        self.size_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))

    def forward(self, vision, text):
        v = self.connector(vision.float())
        t = self.text_proj(text.float())
        b, c, h, w = v.shape
        x = self.fuse(torch.cat([v, t.view(b, c, 1, 1).expand(-1, -1, h, w)], dim=1))
        heatmap = self.heatmap_head(x).squeeze(1)
        attn = torch.softmax(heatmap.flatten(1).float(), dim=1).view(b, h, w)
        xs = (torch.arange(w, device=x.device, dtype=attn.dtype) + 0.5) / w
        ys = (torch.arange(h, device=x.device, dtype=attn.dtype) + 0.5) / h
        cx, cy = (attn.sum(1) * xs).sum(1), (attn.sum(2) * ys).sum(1)
        bw, bh = self.size_head((x * attn.unsqueeze(1)).sum((2, 3))).sigmoid().unbind(-1)
        box = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1).clamp(0, 1)
        return heatmap, box


class VisualGroundingModel(nn.Module):
    def __init__(self, dino_bits=16, siglip_bits=16, mode="combined", device="cuda",
                 hidden_dim=256, dropout=0.1, connector_layers=3):
        super().__init__()
        self.mode, self.device = mode, device
        self.dino = DinoEncoder(dino_bits, device) if mode in ("dino", "combined") else None
        self.siglip = SiglipEncoder(siglip_bits, device)
        vision_dim = (self.dino.out_dim if self.dino is not None else 0) + (self.siglip.out_dim if mode != "dino" else 0)
        self.head_config = {"hidden_dim": hidden_dim, "dropout": dropout, "connector_layers": connector_layers}
        self.head_args = {"vision_dim": vision_dim, "text_dim": self.siglip.text_dim, **self.head_config}
        self.reset_head()

    def reset_head(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.head = GroundingHead(**self.head_args).to(self.device)

    def forward(self, dino_pixels=None, siglip_pixels=None, input_ids=None):
        feats = []
        if self.dino is not None:
            feats.append(self.dino(dino_pixels))
        if self.mode != "dino":
            feats.append(self.siglip(siglip_pixels))
        if len(feats) == 2 and feats[0].shape[-2:] != feats[1].shape[-2:]:
            raise ValueError(f"encoder grids differ: {tuple(feats[0].shape[-2:])} vs {tuple(feats[1].shape[-2:])}")
        return dict(zip(("heatmap", "box"), self.head(torch.cat(feats, dim=1), self.siglip.encode_text(input_ids))))