from pathlib import Path
import sys

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_infer import MASt3RSegFeatInfer
from ours.runtime import get_torch_device
from segmentor import SegmentationPipeline


DEFAULT_CFG = {
    "DATASET": {
        "DATA_SOURCE": "ScanNetPPResized",
    },
    "FEATURE_MATCHER": {
        "TYPE": "Sinkhorn",
        "SINKHORN": {
            "NUM_IT": 50,
            "DUSTBIN_SCORE_INIT": 1.0,
        },
    },
}


def get_device():
    return get_torch_device()


def load_rgb_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_square(image_np, target_size=512):
    return cv2.resize(image_np, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


def image_to_tensor(image_np):
    tensor = torch.from_numpy(image_np).float().permute(2, 0, 1) / 255.0
    return tensor.unsqueeze(0)


def resize_masks(masks, size_hw):
    if masks.numel() == 0:
        return masks.to(torch.uint8)
    return torch.nn.functional.interpolate(
        masks.unsqueeze(1).float(),
        size=size_hw,
        mode="nearest",
    ).squeeze(1).to(torch.uint8)


def build_segmentor(fastsam_ckpt):
    return SegmentationPipeline(fastsam_model_path=str(fastsam_ckpt))


def segment_image(segmentor, image_np, conf=0.3, iou=0.4, imgsz=768):
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
        temp_path = Path(handle.name)
        cv2.imwrite(str(temp_path), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))

    try:
        segments = segmentor.segment(str(temp_path), conf=conf, iou=iou, imgsz=imgsz)
        if segments is None or segments.masks is None:
            return torch.zeros((0, image_np.shape[0], image_np.shape[1]), dtype=torch.uint8)

        masks = segments.masks.data
        if tuple(masks.shape[-2:]) != tuple(image_np.shape[:2]):
            masks = resize_masks(masks, image_np.shape[:2])
        return masks.to(torch.uint8)
    finally:
        temp_path.unlink(missing_ok=True)


def build_model(model_ckpt, device):
    model = MASt3RSegFeatInfer(DEFAULT_CFG)
    checkpoint = torch.load(model_ckpt, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.prepare(device)
    return model


def overlay_heatmap(image_np, heatmap, alpha=0.45):
    heatmap_np = heatmap.detach().cpu().numpy()
    heatmap_norm = heatmap_np - heatmap_np.min()
    denom = max(float(heatmap_norm.max()), 1e-6)
    heatmap_norm = heatmap_norm / denom
    heatmap_color = cv2.applyColorMap((heatmap_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * image_np.astype(np.float32) + alpha * heatmap_color.astype(np.float32)
    return blended.clip(0, 255).astype(np.uint8)


def mask_to_outline(mask):
    mask_np = mask.detach().cpu().numpy().astype(np.uint8)
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def draw_mask_outline(image_np, mask, color=(0, 255, 0), thickness=2):
    output = image_np.copy()
    contours = mask_to_outline(mask)
    cv2.drawContours(output, contours, -1, color, thickness)
    return output


def draw_labeled_masks(image_np, masks, indices, colors=None, thickness=2):
    output = image_np.copy()
    if colors is None:
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 128, 255),
            (255, 255, 0),
            (255, 0, 255),
        ]

    for rank, idx in enumerate(indices):
        mask = masks[idx]
        color = colors[rank % len(colors)]
        contours = mask_to_outline(mask)
        cv2.drawContours(output, contours, -1, color, thickness)

        mask_np = mask.detach().cpu().numpy().astype(np.uint8)
        ys, xs = np.where(mask_np > 0)
        if len(xs) == 0:
            continue
        cx = int(xs.mean())
        cy = int(ys.mean())
        label = f"#{rank+1}: {idx}"
        cv2.putText(
            output,
            label,
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return output
