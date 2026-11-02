import torch

CORRECT_IOU = 0.5
EPS = 1e-7

def iou_giou(pred, target):
    px0, py0, px1, py1 = pred.unbind(-1)
    tx0, ty0, tx1, ty1 = target.unbind(-1)
    inter = (torch.min(px1, tx1) - torch.max(px0, tx0)).clamp(min=0) * (torch.min(py1, ty1) - torch.max(py0, ty0)).clamp(min=0)
    union = (px1 - px0) * (py1 - py0) + (tx1 - tx0) * (ty1 - ty0) - inter + EPS
    enclosing = (torch.max(px1, tx1) - torch.min(px0, tx0)) * (torch.max(py1, ty1) - torch.min(py0, ty0)) + EPS
    iou = inter / union
    return iou, iou - (enclosing - union) / enclosing

def giou_loss(pred, target):
    return (1.0 - iou_giou(pred, target)[1]).mean()

def gaussian_heatmap_target(box, grid_h, grid_w, sigma=0.1):
    x0, y0, x1, y1 = box.unbind(-1)
    cx, cy = ((x0 + x1) / 2).view(-1, 1, 1), ((y0 + y1) / 2).view(-1, 1, 1)
    ys = ((torch.arange(grid_h, device=box.device, dtype=box.dtype) + 0.5) / grid_h).view(1, grid_h, 1)
    xs = ((torch.arange(grid_w, device=box.device, dtype=box.dtype) + 0.5) / grid_w).view(1, 1, grid_w)
    return torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))