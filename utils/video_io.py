"""Video I/O helpers.

Read path uses decord (fast, zero-copy numpy frames).
Write path uses imageio with the ffmpeg plugin — avoids OpenCV's codec lottery.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    path: Path
    width: int
    height: int
    fps: float
    num_frames: int

    @property
    def duration_sec(self) -> float:
        return self.num_frames / self.fps if self.fps > 0 else 0.0


class VideoReader:
    """RGB frame reader. Frames are returned as HxWx3 uint8 numpy arrays."""

    def __init__(self, path: str | Path) -> None:
        # Lazy-import decord so the app can boot even if it's missing at install time.
        import decord

        self._path = Path(path)
        if not self._path.exists():
            raise FileNotFoundError(self._path)

        # decord returns frames in RGB with bridge set appropriately.
        decord.bridge.set_bridge("native")
        self._vr = decord.VideoReader(str(self._path))
        self._fps = float(self._vr.get_avg_fps())

        first = self._vr[0].asnumpy()
        self._h, self._w = first.shape[:2]

    # --- properties ---
    @property
    def meta(self) -> VideoMeta:
        return VideoMeta(
            path=self._path,
            width=self._w,
            height=self._h,
            fps=self._fps,
            num_frames=len(self._vr),
        )

    def __len__(self) -> int:
        return len(self._vr)

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx < 0:
            idx = len(self) + idx
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        return self._vr[idx].asnumpy()

    def iter_frames(self, start: int = 0, stop: Optional[int] = None) -> Iterator[np.ndarray]:
        stop = len(self) if stop is None else min(stop, len(self))
        for i in range(start, stop):
            yield self[i]

    def close(self) -> None:
        # decord has no explicit close, but we drop references so GC can run.
        self._vr = None  # type: ignore[assignment]


class VideoWriter:
    """H.264 MP4 writer via imageio-ffmpeg."""

    def __init__(
        self,
        path: str | Path,
        fps: float,
        size: tuple[int, int],
        quality: int = 8,
        codec: str = "libx264",
    ) -> None:
        import imageio

        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._size = size  # (W, H)
        # macro_block_size=1 avoids silent resizing to multiples of 16.
        self._writer = imageio.get_writer(
            str(self._path),
            fps=fps,
            codec=codec,
            quality=quality,
            macro_block_size=1,
            pixelformat="yuv420p",
        )

    def write(self, frame_rgb: np.ndarray) -> None:
        h, w = frame_rgb.shape[:2]
        if (w, h) != self._size:
            raise ValueError(f"frame size {(w, h)} != expected {self._size}")
        self._writer.append_data(frame_rgb)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._writer.close()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
