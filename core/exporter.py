"""Export utilities.

All exporters pull from a TrackingSession's cached masks. A session must have
been propagated already — we don't re-run the model here.

Exporters:
    - AnnotatedVideoExporter  : input frames with boxes + masks burned in
    - MaskVideoExporter       : B/W mask-only video (one channel per object by color)
    - PerFrameMaskExporter    : directory of PNGs, one per (frame, object)
    - CocoJsonExporter        : COCO-format annotations (video frames = images)
    - BoxCsvExporter          : simple CSV of per-frame boxes
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from core.tracker import TrackingSession
from utils.draw import annotate_frame, color_for_id, mask_to_bbox
from utils.video_io import VideoWriter

logger = logging.getLogger(__name__)

ProgressCb = Optional[Callable[[int, int], None]]
CancelCb = Optional[Callable[[], bool]]


@dataclass
class ExportOptions:
    draw_boxes: bool = True
    draw_masks: bool = True
    draw_labels: bool = True
    mask_alpha: float = 0.45
    fps: Optional[float] = None      # None => use source fps


# ----------------------------------------------------------------------
# annotated video
# ----------------------------------------------------------------------
class AnnotatedVideoExporter:
    def __init__(self, session: TrackingSession, options: ExportOptions | None = None) -> None:
        if session.meta is None:
            raise RuntimeError("session has no video")
        self._session = session
        self._opts = options or ExportOptions()

    def export(
        self,
        out_path: str | Path,
        *,
        progress: ProgressCb = None,
        cancel: CancelCb = None,
    ) -> Path:
        meta = self._session.meta
        assert meta is not None
        fps = self._opts.fps or meta.fps
        out_path = Path(out_path)

        labels = self._session.labels_map()
        total = meta.num_frames

        with VideoWriter(out_path, fps=fps, size=(meta.width, meta.height)) as writer:
            for i in range(total):
                if cancel and cancel():
                    break
                frame = self._session.frame(i)
                masks = self._session.masks_for_frame(i)
                annotated = annotate_frame(
                    frame,
                    masks,
                    labels=labels,
                    draw_masks=self._opts.draw_masks,
                    draw_boxes=self._opts.draw_boxes,
                    draw_labels=self._opts.draw_labels,
                    mask_alpha=self._opts.mask_alpha,
                )
                writer.write(annotated)
                if progress:
                    progress(i + 1, total)
        return out_path


# ----------------------------------------------------------------------
# mask-only video (black background + per-object color)
# ----------------------------------------------------------------------
class MaskVideoExporter:
    def __init__(self, session: TrackingSession) -> None:
        if session.meta is None:
            raise RuntimeError("session has no video")
        self._session = session

    def export(
        self,
        out_path: str | Path,
        *,
        progress: ProgressCb = None,
        cancel: CancelCb = None,
    ) -> Path:
        meta = self._session.meta
        assert meta is not None
        out_path = Path(out_path)
        total = meta.num_frames

        with VideoWriter(out_path, fps=meta.fps, size=(meta.width, meta.height)) as writer:
            for i in range(total):
                if cancel and cancel():
                    break
                canvas = np.zeros((meta.height, meta.width, 3), dtype=np.uint8)
                masks = self._session.masks_for_frame(i)
                for oid, m in masks.items():
                    color = np.array(color_for_id(oid), dtype=np.uint8)
                    if m.shape != (meta.height, meta.width):
                        m = cv2.resize(m.astype(np.uint8),
                                       (meta.width, meta.height),
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
                    canvas[m] = color
                writer.write(canvas)
                if progress:
                    progress(i + 1, total)
        return out_path


# ----------------------------------------------------------------------
# per-frame PNG masks
# ----------------------------------------------------------------------
class PerFrameMaskExporter:
    """Write one PNG per (frame, object). Also writes an index.json."""

    def __init__(self, session: TrackingSession) -> None:
        self._session = session

    def export(
        self,
        out_dir: str | Path,
        *,
        progress: ProgressCb = None,
        cancel: CancelCb = None,
    ) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        labels = self._session.labels_map()
        total = self._session.num_frames
        index: list[dict] = []

        for i in range(total):
            if cancel and cancel():
                break
            masks = self._session.masks_for_frame(i)
            for oid, m in masks.items():
                png_path = out_dir / f"frame_{i:05d}_obj_{oid:03d}.png"
                cv2.imwrite(str(png_path), (m.astype(np.uint8) * 255))
                index.append(
                    {
                        "frame": i,
                        "obj_id": oid,
                        "label": labels.get(oid, ""),
                        "file": png_path.name,
                    }
                )
            if progress:
                progress(i + 1, total)

        (out_dir / "index.json").write_text(json.dumps(index, indent=2))
        return out_dir


# ----------------------------------------------------------------------
# COCO-format JSON
# ----------------------------------------------------------------------
class CocoJsonExporter:
    """Emit a COCO-style JSON. Each video frame becomes one 'image'."""

    def __init__(self, session: TrackingSession) -> None:
        self._session = session

    def export(self, out_path: str | Path, *, cancel: CancelCb = None) -> Path:
        meta = self._session.meta
        assert meta is not None
        out_path = Path(out_path)

        labels = self._session.labels_map()
        unique_cats = sorted(set(labels.values()) or {"object"})
        cat_id_for = {name: i + 1 for i, name in enumerate(unique_cats)}

        coco = {
            "info": {"description": "SAM2 tracker export", "video": meta.path.name},
            "categories": [{"id": i, "name": n} for n, i in cat_id_for.items()],
            "images": [],
            "annotations": [],
        }

        ann_id = 1
        for f in range(meta.num_frames):
            if cancel and cancel():
                break
            coco["images"].append(
                {
                    "id": f,
                    "width": meta.width,
                    "height": meta.height,
                    "file_name": f"frame_{f:05d}.jpg",
                }
            )
            masks = self._session.masks_for_frame(f)
            for oid, m in masks.items():
                bbox = mask_to_bbox(m)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = bbox
                w = x2 - x1
                h = y2 - y1
                label = labels.get(oid, "object")
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": f,
                        "category_id": cat_id_for[label],
                        "bbox": [x1, y1, w, h],
                        "area": int(m.sum()),
                        "iscrowd": 0,
                        "track_id": oid,
                    }
                )
                ann_id += 1

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(coco, indent=2))
        return out_path


# ----------------------------------------------------------------------
# flat CSV of boxes
# ----------------------------------------------------------------------
class BoxCsvExporter:
    def __init__(self, session: TrackingSession) -> None:
        self._session = session

    def export(self, out_path: str | Path, *, cancel: CancelCb = None) -> Path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        labels = self._session.labels_map()

        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "obj_id", "label", "x1", "y1", "x2", "y2"])
            for frame_idx in range(self._session.num_frames):
                if cancel and cancel():
                    break
                masks = self._session.masks_for_frame(frame_idx)
                for oid, m in masks.items():
                    bbox = mask_to_bbox(m)
                    if bbox is None:
                        continue
                    writer.writerow([frame_idx, oid, labels.get(oid, ""), *bbox])
        return out_path
