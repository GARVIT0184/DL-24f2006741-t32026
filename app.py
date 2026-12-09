import json
import os
from pathlib import Path

import spaces

import cv2
import gradio as gr
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv


ROOT = Path(__file__).resolve().parent
H, W = 128, 800
GRAY_MEAN, GRAY_STD = 0.449, 0.226
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
DISPLAY_NAMES = {
    "defect_a": "Defect A",
    "defect_b": "Defect B",
    "defect_c": "Defect C",
    "defect_d": "Defect D",
}
COLORS = [
    (255, 70, 70),
    (255, 190, 40),
    (40, 210, 130),
    (70, 150, 255),
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


def grow(x, like):
    return F.interpolate(
        x, size=like.shape[-2:], mode="bilinear", align_corners=False
    )


class SegNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        if backbone == "resnet34":
            r = tv.models.resnet34(weights=None)
            channels = [64, 64, 128, 256, 512]
        elif backbone == "resnet50":
            r = tv.models.resnet50(weights=None)
            channels = [64, 256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, 2, 3, bias=False),
            r.bn1,
            r.relu,
        )
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = (
            r.layer1, r.layer2, r.layer3, r.layer4
        )
        self.d4 = ConvBlock(channels[4] + channels[3], 256)
        self.d3 = ConvBlock(256 + channels[2], 128)
        self.d2 = ConvBlock(128 + channels[1], 64)
        self.d1 = ConvBlock(64 + channels[0], 64)
        self.seg_head = nn.Conv2d(64, 4, 1)
        self.cls_head = nn.Linear(channels[4], 4)

    def forward(self, x):
        input_size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        cls = self.cls_head(s4.mean((2, 3)))

        d = self.d4(torch.cat([grow(s4, s3), s3], dim=1))
        d = self.d3(torch.cat([grow(d, s2), s2], dim=1))
        d = self.d2(torch.cat([grow(d, s1), s1], dim=1))
        d = self.d1(torch.cat([grow(d, s0), s0], dim=1))
        seg = F.interpolate(
            self.seg_head(d), size=input_size,
            mode="bilinear", align_corners=False
        )
        return seg, cls


def load_checkpoint(model, filename):
    path = ROOT / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


def load_settings():
    path = ROOT / "settings_v2.json"
    if not path.is_file():
        raise FileNotFoundError("settings_v2.json is missing from the Space repository.")
    with path.open("r", encoding="utf-8") as f:
        settings = json.load(f)
    for defect in DEFECTS:
        if defect not in settings:
            raise ValueError(f"Missing configuration for {defect} in settings_v2.json")
        cfg = settings[defect]
        if len(cfg.get("weights", [])) != 2:
            raise ValueError(f"{defect} must contain two blend weights (ResNet34, ResNet50).")
    return settings


print(f"Loading SurfaceGuard AI models on {DEVICE}...")
SETTINGS = load_settings()
R34 = load_checkpoint(SegNet("resnet34"), "r34_os.pth")
R50 = load_checkpoint(SegNet("resnet50"), "r50_os.pth")
print("Both ensemble checkpoints loaded.")


@torch.inference_mode()
def predict_four_view(model, x):
    seg_sum = None
    cls_sum = None
    for dims in [(), (-1,), (-2,), (-1, -2)]:
        inp = x if not dims else x.flip(dims)
        seg_logits, cls_logits = model(inp)
        seg_prob = torch.sigmoid(seg_logits.float())
        cls_prob = torch.sigmoid(cls_logits.float())
        if dims:
            seg_prob = seg_prob.flip(dims)
        seg_sum = seg_prob if seg_sum is None else seg_sum + seg_prob
        cls_sum = cls_prob if cls_sum is None else cls_sum + cls_prob
    return (seg_sum / 4.0)[0].cpu().numpy(), (cls_sum / 4.0)[0].cpu().numpy()


def remove_small_components(mask, min_area):
    if min_area <= 0:
        return mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    keep = np.zeros(count, dtype=bool)
    if count > 1:
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_area)
    return keep[labels].astype(np.uint8)


def postprocess_mask(prob2d, cls_prob, cfg):
    mask = (prob2d >= float(cfg["threshold"])).astype(np.uint8)
    close = int(cfg.get("close", 0))
    if close > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = remove_small_components(mask, int(cfg.get("cc_min", 0)))
    if (
        int(mask.sum()) < int(cfg.get("area_gate", 0))
        or float(cls_prob) < float(cfg.get("cls_gate", 0.0))
    ):
        mask[:] = 0
    return mask


def prepare_input(image):
    if image is None:
        raise gr.Error("Please upload a surface image first.")
    gray = image.convert("L").resize((W, H), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    arr = (arr - GRAY_MEAN) / GRAY_STD
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return gray, tensor


@spaces.GPU
def run_surfaceguard(image):
    gray, x = prepare_input(image)
    p34, c34 = predict_four_view(R34, x)
    p50, c50 = predict_four_view(R50, x)

    blended = np.zeros((4, H, W), dtype=np.float32)
    blended_cls = np.zeros(4, dtype=np.float32)
    masks = np.zeros((4, H, W), dtype=np.uint8)
    rows = []

    for k, defect in enumerate(DEFECTS):
        cfg = SETTINGS[defect]
        weights = cfg["weights"]
        blended[k] = float(weights[0]) * p34[k] + float(weights[1]) * p50[k]
        blended_cls[k] = float(weights[0]) * c34[k] + float(weights[1]) * c50[k]
        masks[k] = postprocess_mask(blended[k], blended_cls[k], cfg)

        pixels = int(masks[k].sum())
        rows.append({
            "Defect": DISPLAY_NAMES[defect],
            "Classifier score": round(float(blended_cls[k]), 4),
            "Max pixel probability": round(float(blended[k].max()), 4),
            "Pixel threshold": float(cfg["threshold"]),
            "Detected pixels": pixels,
            "Result": "Detected" if pixels > 0 else "Not detected",
        })

    base = np.asarray(gray.convert("RGB"), dtype=np.uint8)
    overlay = base.astype(np.float32)
    combined_mask = np.zeros((H, W, 3), dtype=np.uint8)

    for k, color in enumerate(COLORS):
        active = masks[k].astype(bool)
        if active.any():
            color_arr = np.asarray(color, dtype=np.float32)
            overlay[active] = 0.48 * overlay[active] + 0.52 * color_arr
            combined_mask[active] = color

    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    mask_img = Image.fromarray(combined_mask)

    detected = [r["Defect"] for r in rows if r["Result"] == "Detected"]
    summary = {
        "status": "Defects detected" if detected else "No defects detected by the model",
        "detected_classes": detected,
        "input_size_used": f"{W} x {H} (grayscale)",
        "inference": "ResNet34 + ResNet50, four-view test-time augmentation",
        "class_results": rows,
        "note": "This is an AI screening result, not a certified industrial quality inspection."
    }
    return overlay_img, mask_img, summary


with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown(
        """
        # 🏭 SurfaceGuard AI
        ### Industrial Surface Defect Segmentation

        Upload a steel-surface image to generate class-wise defect segmentation.
        The deployed ensemble uses the trained ResNet34 and ResNet50 checkpoints
        with the validation-selected settings from the Kaggle notebook.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                label="Upload surface image",
                type="pil",
                sources=["upload"],
                height=260,
            )
            analyze = gr.Button("Analyze surface", variant="primary")
            gr.Markdown(
                "**Supported input:** common image formats. Images are converted to grayscale "
                "and resized to 800 × 128 for model inference."
            )
        with gr.Column(scale=1):
            overlay_output = gr.Image(label="Defect overlay", type="pil", height=260)
            mask_output = gr.Image(label="Segmentation mask", type="pil", height=260)

    result_output = gr.JSON(label="Class-wise prediction details")
    analyze.click(
        fn=run_surfaceguard,
        inputs=input_image,
        outputs=[overlay_output, mask_output, result_output],
    )
    gr.Markdown(
        """
        ---
        **Model notes:** The U-Net checkpoint is retained in the repository as the
        from-scratch baseline. The notebook's final validation-selected blend uses
        ResNet34 and ResNet50. Predictions are for demonstration and screening only.
        """
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(theme=gr.themes.Soft())
