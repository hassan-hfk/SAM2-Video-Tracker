"""High-level tracking orchestrator.

Session: in-memory record of everything the user has set up for one video:
    - the loaded video meta
    - per-object label (name)
    - cached masks per frame (filled in as propagation runs)
    - prompts list (for the history panel / undo)

The UI talks to TrackingSession; TrackingSession talks to the SAM2 + GDINO
wrappers. This keeps the UI free of model imports.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from core.gdino_backend import GDinoConfig, GroundingDinoDetector
from core.sam2_backend import Sam2Config, Sam2VideoTracker
from utils.video_io import VideoMeta, VideoReader

logger = logging.getLogger(__name__)


@dataclass
class Prompt:
    frame_idx: int
    obj_id: int
    kind: str                       # "box" | "points" | "text"
    data: dict                      # kind-specific payload


@dataclass
class TrackedObject:
    obj_id: int
    label: str


class TrackingSession:
    """One video + its tracker state + export hooks."""

    def __init__(self, sam2_cfg: Sam2Config, gdino_cfg: Optional[GDinoConfig] = None) -> None:
        self._sam2 = Sam2VideoTracker(sam2_cfg)
        self._gdino = GroundingDinoDetector(gdino_cfg) if gdino_cfg else None

        self._reader: Optional[VideoReader] = None
        self._meta: Optional[VideoMeta] = None
        self._objects: Dict[int, TrackedObject] = {}
        self._next_obj_id: int = 1
        self._prompts: List[Prompt] = []
        # masks[frame_idx][obj_id] = bool ndarray
        self._masks: Dict[int, Dict[int, np.ndarray]] = {}

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def load_models(self, load_gdino: bool = False) -> None:
        self._sam2.load()
        if load_gdino and self._gdino is not None:
            self._gdino.load()

    def close(self) -> None:
        self._sam2.unload()
        if self._gdino is not None:
            self._gdino.unload()
        if self._reader is not None:
            self._reader.close()

    # ------------------------------------------------------------------
    # video
    # ------------------------------------------------------------------
    def open_video(
        self,
        path: str | Path,
        ingest_progress: Optional[Callable[[int, int], None]] = None,
    ) -> VideoMeta:
        if self._reader is not None:
            self._reader.close()
        self._reader = VideoReader(path)
        self._meta = self._reader.meta
        # Fresh inference state for a fresh video.
        self._sam2.ingest_video(self._reader, progress_cb=ingest_progress)
        self._objects.clear()
        self._prompts.clear()
        self._masks.clear()
        self._next_obj_id = 1
        return self._meta

    @property
    def meta(self) -> Optional[VideoMeta]:
        return self._meta

    @property
    def reader(self) -> Optional[VideoReader]:
        return self._reader

    def frame(self, idx: int) -> np.ndarray:
        if self._reader is None:
            raise RuntimeError("no video open")
        return self._reader[idx]

    # ------------------------------------------------------------------
    # objects & prompts
    # ------------------------------------------------------------------
    @property
    def objects(self) -> Dict[int, TrackedObject]:
        return dict(self._objects)

    @property
    def prompts(self) -> List[Prompt]:
        return list(self._prompts)

    def _register_object(self, label: str, forced_id: Optional[int] = None) -> int:
        oid = forced_id if forced_id is not None else self._next_obj_id
        if oid >= self._next_obj_id:
            self._next_obj_id = oid + 1
        self._objects[oid] = TrackedObject(obj_id=oid, label=label)
        return oid

    def add_box_prompt(
        self,
        frame_idx: int,
        box_xyxy: tuple[float, float, float, float],
        label: str = "object",
        obj_id: Optional[int] = None,
    ) -> Tuple[int, np.ndarray]:
        oid = self._register_object(label, forced_id=obj_id)
        mask = self._sam2.add_box(frame_idx, oid, box_xyxy)
        self._cache_mask(frame_idx, oid, mask)
        self._prompts.append(
            Prompt(frame_idx=frame_idx, obj_id=oid, kind="box", data={"box": list(box_xyxy)})
        )
        return oid, mask

    def add_point_prompt(
        self,
        frame_idx: int,
        points_xy: np.ndarray,
        labels: np.ndarray,
        obj_id: int,
    ) -> np.ndarray:
        if obj_id not in self._objects:
            raise KeyError(f"unknown obj_id {obj_id}")
        mask = self._sam2.add_points(frame_idx, obj_id, points_xy, labels)
        self._cache_mask(frame_idx, obj_id, mask)
        self._prompts.append(
            Prompt(
                frame_idx=frame_idx,
                obj_id=obj_id,
                kind="points",
                data={"points": points_xy.tolist(), "labels": labels.tolist()},
            )
        )
        return mask

    def add_text_prompt(
        self,
        frame_idx: int,
        classes: List[str],
        *,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
    ) -> List[Tuple[int, tuple[float, float, float, float], float, str]]:
        """Run GroundingDINO on a frame, register each detection as a new tracked object.

        Returns a list of (obj_id, box, score, phrase).
        """
        if self._gdino is None:
            raise RuntimeError("GroundingDINO backend not configured")
        if self._reader is None:
            raise RuntimeError("no video open")

        frame = self._reader[frame_idx]
        caption = self._gdino.format_caption(classes)
        detections = self._gdino.detect(
            frame, caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        out: List[Tuple[int, tuple[float, float, float, float], float, str]] = []
        for box, score, phrase in detections:
            label = phrase if phrase else "object"
            oid, _ = self.add_box_prompt(frame_idx, box, label=label)
            self._prompts[-1] = Prompt(
                frame_idx=frame_idx,
                obj_id=oid,
                kind="text",
                data={"box": list(box), "phrase": phrase, "score": score},
            )
            out.append((oid, box, score, phrase))
        return out

    def remove_object(self, obj_id: int) -> None:
        if obj_id not in self._objects:
            return
        self._sam2.remove_object(obj_id)
        self._objects.pop(obj_id, None)
        self._prompts = [p for p in self._prompts if p.obj_id != obj_id]
        for frame_masks in self._masks.values():
            frame_masks.pop(obj_id, None)

    def reset_all(self) -> None:
        self._sam2.reset_prompts()
        self._objects.clear()
        self._prompts.clear()
        self._masks.clear()
        self._next_obj_id = 1

    # ------------------------------------------------------------------
    # propagation
    # ------------------------------------------------------------------
    def propagate_all(
        self,
        start_frame_idx: int = 0,
        *,
        reverse: bool = False,
        on_frame: Optional[Callable[[int, Dict[int, np.ndarray]], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        for frame_idx, masks in self._sam2.propagate(start_frame_idx, reverse=reverse):
            for oid, m in masks.items():
                self._cache_mask(frame_idx, oid, m)
            if on_frame is not None:
                on_frame(frame_idx, masks)
            if should_cancel is not None and should_cancel():
                logger.info("propagation cancelled at frame %d", frame_idx)
                break

    # ------------------------------------------------------------------
    # mask cache
    # ------------------------------------------------------------------
    def _cache_mask(self, frame_idx: int, obj_id: int, mask: np.ndarray) -> None:
        self._masks.setdefault(frame_idx, {})[obj_id] = mask.astype(bool)

    def masks_for_frame(self, frame_idx: int) -> Dict[int, np.ndarray]:
        return dict(self._masks.get(frame_idx, {}))

    def labels_map(self) -> Dict[int, str]:
        return {oid: obj.label for oid, obj in self._objects.items()}

    @property
    def num_frames(self) -> int:
        return self._meta.num_frames if self._meta else 0

    def iter_cached_frames(self) -> Iterator[Tuple[int, Dict[int, np.ndarray]]]:
        for idx in sorted(self._masks.keys()):
            yield idx, dict(self._masks[idx])
