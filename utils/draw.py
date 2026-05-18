"""Frame annotation helpers (draw masks / boxes / labels).

Deterministic per-id colour so the same tracked object has the same colour
across frames, even if ids aren't contiguous.
"""
from __future__ import annotations

import colorsys
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np


def color_for_id(obj_id: int) -> tuple[int, int, int]:
    """Golden-ratio hue sampling — visually distinct for small ids."""
    golden = 0.61803398875
    h = (obj_id * golden) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95)
    return int(r * 255), int(g * 255), int(b * 255)


def overlay_mask(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend a boolean/binary mask onto the frame. Non-destructive."""
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.shape[:2] != frame_rgb.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (frame_rgb.shape[1], frame_rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    out = frame_rgb.copy()
    color_arr = np.array(color, dtype=np.uint8)
    blended = (out[mask].astype(np.float32) * (1 - alpha) + color_arr.astype(np.float32) * alpha)
    out[mask] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def mask_to_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) or None if mask is empty."""
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def draw_box(
    frame_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    label: Optional[str] = None,
    thickness: int = 2,
) -> np.ndarray:
    out = frame_rgb.copy()
    x1, y1, x2, y2 = box
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        pad = 3
        y_top = max(0, y1 - th - 2 * pad)
        cv2.rectangle(
            out,
            (x1, y_top),
            (x1 + tw + 2 * pad, y_top + th + 2 * pad),
            color,
            thickness=cv2.FILLED,
        )
        # Black text if color is bright, white otherwise — quick luminance test.
        luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
        cv2.putText(
            out,
            label,
            (x1 + pad, y_top + th + pad - 1),
            font,
            scale,
            text_color,
            1,
            cv2.LINE_AA,
        )
    return out


def annotate_frame(
    frame_rgb: np.ndarray,
    masks: Mapping[int, np.ndarray],
    labels: Mapping[int, str] | None = None,
    *,
    draw_masks: bool = True,
    draw_boxes: bool = True,
    draw_labels: bool = True,
    mask_alpha: float = 0.45,
) -> np.ndarray:
    """Compose all overlays in a single pass."""
    out = frame_rgb
    labels = labels or {}
    for obj_id, mask in masks.items():
        color = color_for_id(obj_id)
        if draw_masks:
            out = overlay_mask(out, mask, color, alpha=mask_alpha)
        if draw_boxes or draw_labels:
            bbox = mask_to_bbox(mask)
            if bbox is None:
                continue
            label_txt = None
            if draw_labels:
                name = labels.get(obj_id, f"id {obj_id}")
                label_txt = f"{name} #{obj_id}"
            if draw_boxes:
                out = draw_box(out, bbox, color, label=label_txt if draw_labels else None)
            elif draw_labels and label_txt:
                out = draw_box(out, bbox, color, label=label_txt, thickness=0)
    return out
