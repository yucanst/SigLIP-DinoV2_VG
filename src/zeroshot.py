import torch
import torch.nn.functional as F

def siglip_gradcam(siglip_encoder, pixel_values, input_ids):
    model = siglip_encoder.model
    with torch.no_grad():
        txt_embed = F.normalize(siglip_encoder.encode_text(input_ids).float(), dim=-1)
    with torch.enable_grad():
        pixel_values = pixel_values.detach().clone().requires_grad_(True)
        vision_out = model.vision_model(pixel_values=pixel_values)
        tokens = vision_out.last_hidden_state
        tokens.retain_grad()
        img_embed = F.normalize(vision_out.pooler_output.float(), dim=-1)
        (img_embed * txt_embed).sum().mul(1024.0).backward()
    weights = tokens.grad.float().mean(dim=1, keepdim=True)
    cam = F.relu((weights * tokens.detach().float()).sum(dim=-1))
    side = int(cam.shape[1] ** 0.5)
    cam = cam.reshape(-1, side, side)
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-6)
    return cam.detach(), img_embed.detach(), txt_embed

def refine_heatmap_with_dino(heatmap, dino_feat, temperature=10.0):
    dh, dw = dino_feat.shape[-2:]
    hm = F.interpolate(heatmap.float().unsqueeze(1), size=(dh, dw), mode="bilinear", align_corners=False)
    feat = F.normalize(dino_feat.float().flatten(2).transpose(1, 2), dim=-1)
    affinity = torch.softmax(torch.bmm(feat, feat.transpose(1, 2)) * temperature, dim=-1)
    refined = torch.bmm(affinity, hm.flatten(1).unsqueeze(-1)).squeeze(-1).reshape(-1, dh, dw)
    refined = refined - refined.amin(dim=(1, 2), keepdim=True)
    return refined / (refined.amax(dim=(1, 2), keepdim=True) + 1e-6)

def heatmap_to_box(heatmap, threshold_std=1.0):
    h, w = heatmap.shape
    ys, xs = torch.where(heatmap > heatmap.mean() + threshold_std * heatmap.std())
    if len(xs) == 0:
        py, px = divmod(heatmap.argmax().item(), w)
        return [px / w, py / h, (px + 1) / w, (py + 1) / h]
    return [xs.min().item() / w, ys.min().item() / h, (xs.max().item() + 1) / w, (ys.max().item() + 1) / h]