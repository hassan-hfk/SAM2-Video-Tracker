"""Thin wrapper around Meta's SAM 2 video predictor.

The public surface is deliberately small:
    - load()               -> cache the predictor + inference state
    - add_box(frame, box)  -> register a box prompt on a given frame
    - add_point(...)       -> optional positive/negative clicks
    - propagate()          -> yields (frame_idx, {obj_id: mask}) for the whole video
    - reset()              -> clear inference state, keep the model loaded

Why a wrapper at all?
    SAM 2's video API expects a *directory of JPEG frames*. We hide that detail
    by dumping frames to a tmp dir once and reusing the same dir across prompts.
    That matches what sam2 expects under the hood and keeps this class stable
    even if Meta changes their tempfile behaviour.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Sam2Config:
    checkpoint: str
    model_cfg: str
    device: str = "cuda"
    dtype: str = "float16"


class Sam2VideoTracker:
    """Stateful wrapper around sam2's video predictor."""

    def __init__(self, cfg: Sam2Config) -> None:
        self.cfg = cfg
        self._predictor = None
        self._state = None
        self._frames_dir: Optional[Path] = None
        self._frames_dir_owned = False  # True if we created it (so we clean it up)
        self._num_frames = 0

    # ------------------------------------------------------------------
    # model lifecycle
    # ------------------------------------------------------------------
    def load(self) -> None:
        if self._predictor is not None:
            return

        import torch
        from sam2.build_sam import build_sam2_video_predictor

        if not Path(self.cfg.checkpoint).exists():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found: {self.cfg.checkpoint}"
            )

        device = torch.device(self.cfg.device)
        self._predictor = build_sam2_video_predictor(
            self.cfg.model_cfg,
            self.cfg.checkpoint,
            device=device,
        )
        logger.info("SAM2 loaded on %s", device)

    def unload(self) -> None:
        self._predictor = None
        self._state = None
        self._cleanup_frames_dir()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # frame ingestion
    # ------------------------------------------------------------------
    def set_frames_dir(self, frames_dir: str | Path, num_frames: int) -> None:
        """Use an externally-prepared JPEG frame directory."""
        self._cleanup_frames_dir()
        self._frames_dir = Path(frames_dir)
        self._frames_dir_owned = False
        self._num_frames = int(num_frames)
        self._init_state()

    def ingest_video(self, reader, progress_cb=None) -> None:
        """Dump every frame of `reader` (a VideoReader) to a tmp dir as JPEGs."""
        import cv2

        tmp = Path(tempfile.mkdtemp(prefix="sam2_frames_"))
        try:
            n = len(reader)
            for i in range(n):
                frame_rgb = reader[i]
                # SAM 2 expects files named 00000.jpg, 00001.jpg, ...
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(
                    str(tmp / f"{i:05d}.jpg"),
                    frame_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                if progress_cb is not None:
                    progress_cb(i + 1, n)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

        self._cleanup_frames_dir()
        self._frames_dir = tmp
        self._frames_dir_owned = True
        self._num_frames = n
        self._init_state()

    def _init_state(self) -> None:
        assert self._predictor is not None, "call load() first"
        assert self._frames_dir is not None, "no frames dir"
        self._state = self._predictor.init_state(video_path=str(self._frames_dir))
        self._predictor.reset_state(self._state)

    def _cleanup_frames_dir(self) -> None:
        if self._frames_dir_owned and self._frames_dir and self._frames_dir.exists():
            shutil.rmtree(self._frames_dir, ignore_errors=True)
        self._frames_dir = None
        self._frames_dir_owned = False

    # ------------------------------------------------------------------
    # prompting
    # ------------------------------------------------------------------
    def add_box(
        self,
        frame_idx: int,
        obj_id: int,
        box_xyxy: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Register a box prompt. Returns the mask produced on that frame."""
        self._assert_ready()
        box = np.asarray(box_xyxy, dtype=np.float32)
        _, obj_ids, mask_logits = self._predictor.add_new_points_or_box(
            inference_state=self._state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            box=box,
        )
        return self._extract_mask(obj_ids, mask_logits, obj_id)

    def add_points(
        self,
        frame_idx: int,
        obj_id: int,
        points: np.ndarray,          # (N, 2) float32, xy
        labels: np.ndarray,          # (N,) int: 1 positive, 0 negative
    ) -> np.ndarray:
        self._assert_ready()
        _, obj_ids, mask_logits = self._predictor.add_new_points_or_box(
            inference_state=self._state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=points.astype(np.float32),
            labels=labels.astype(np.int32),
        )
        return self._extract_mask(obj_ids, mask_logits, obj_id)

    def remove_object(self, obj_id: int) -> None:
        self._assert_ready()
        self._predictor.remove_object(self._state, obj_id)

    def reset_prompts(self) -> None:
        self._assert_ready()
        self._predictor.reset_state(self._state)

    # ------------------------------------------------------------------
    # propagation
    # ------------------------------------------------------------------
    def propagate(
        self,
        start_frame_idx: int = 0,
        reverse: bool = False,
    ) -> Iterator[Tuple[int, Dict[int, np.ndarray]]]:
        """Yield (frame_idx, {obj_id: boolean_mask}) for each propagated frame."""
        self._assert_ready()
        for frame_idx, obj_ids, mask_logits in self._predictor.propagate_in_video(
            self._state,
            start_frame_idx=start_frame_idx,
            reverse=reverse,
        ):
            masks: Dict[int, np.ndarray] = {}
            for i, oid in enumerate(obj_ids):
                # logits: (1, H, W) -> boolean
                m = (mask_logits[i] > 0.0).cpu().numpy()
                if m.ndim == 3:
                    m = m[0]
                masks[int(oid)] = m.astype(bool)
            yield int(frame_idx), masks

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _assert_ready(self) -> None:
        if self._predictor is None:
            raise RuntimeError("SAM2 predictor not loaded (call load() first)")
        if self._state is None:
            raise RuntimeError("no video loaded (call ingest_video() first)")

    @staticmethod
    def _extract_mask(obj_ids, mask_logits, target_id: int) -> np.ndarray:
        for i, oid in enumerate(obj_ids):
            if int(oid) == target_id:
                m = (mask_logits[i] > 0.0).cpu().numpy()
                return m[0].astype(bool) if m.ndim == 3 else m.astype(bool)
        # Shouldn't happen, but return an empty mask rather than crashing.
        return np.zeros((1, 1), dtype=bool)

    @property
    def num_frames(self) -> int:
        return self._num_frames

    def __del__(self) -> None:
        self._cleanup_frames_dir()
