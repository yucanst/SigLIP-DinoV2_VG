import os
from PIL import Image, ImageDraw, ImageFont

PANEL_W, PANEL_H, HEADER_H, FOOTER_H, GAP = 480, 360, 30, 28, 12
GREEN, RED = (0, 200, 0), (255, 50, 50)
HEADER_OK, HEADER_BAD = (30, 130, 60), (170, 40, 40)

def _font():
    try:
        return ImageFont.load_default(size=14)
    except TypeError:
        return ImageFont.load_default()

def _panel(result, header):
    image = Image.open(result["image_file"]).convert("RGB")
    scale = min(PANEL_W / image.width, PANEL_H / image.height)
    width, height = round(image.width * scale), round(image.height * scale)
    image = image.resize((width, height))
    draw = ImageDraw.Draw(image)
    for box, color in ((result["gt_box"], GREEN), (result["pred_box"], RED)):
        draw.rectangle([box[0] * width, box[1] * height, box[2] * width, box[3] * height], outline=color, width=4)
    panel = Image.new("RGB", (PANEL_W, HEADER_H + PANEL_H + FOOTER_H), "white")
    panel.paste(image, ((PANEL_W - width) // 2, HEADER_H))
    draw = ImageDraw.Draw(panel)
    draw.rectangle([0, 0, PANEL_W, HEADER_H], fill=HEADER_OK if result["correct"] else HEADER_BAD)
    verdict = "CORRECT" if result["correct"] else "WRONG"
    draw.text((6, 7), f"{header} | IoU {result['iou']:.2f} | {verdict}", fill="white", font=_font())
    draw.text((6, HEADER_H + PANEL_H + 6), f"query: {result['text'][:60]}", fill="black", font=_font())
    return panel

def _save(panels, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    height = panels[0].height
    canvas = Image.new("RGB", (len(panels) * PANEL_W + (len(panels) - 1) * GAP, height + FOOTER_H), "white")
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * (PANEL_W + GAP), 0))
    draw = ImageDraw.Draw(canvas)
    x, y = canvas.width - 270, height + 6
    draw.rectangle([x, y + 2, x + 14, y + 16], outline=GREEN, width=3)
    draw.text((x + 20, y), "ground truth", fill="black", font=_font())
    draw.rectangle([x + 135, y + 2, x + 149, y + 16], outline=RED, width=3)
    draw.text((x + 155, y), "prediction", fill="black", font=_font())
    canvas.save(path)

def save_before_after(before, after, before_label, after_label, path):
    _save([_panel(before, f"BEFORE: {before_label}"), _panel(after, f"AFTER: {after_label}")], path)

def save_ranked(results, label, folder, k=3):
    ranked = sorted(results, key=lambda r: r["iou"], reverse=True)
    for i, r in enumerate(ranked[:k]):
        _save([_panel(r, f"BEST #{i + 1}: {label}")], os.path.join(folder, f"best_{i + 1}.png"))
    for i, r in enumerate(reversed(ranked[-k:])):
        _save([_panel(r, f"WORST #{i + 1}: {label}")], os.path.join(folder, f"worst_{i + 1}.png"))