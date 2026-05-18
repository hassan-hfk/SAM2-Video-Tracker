"""QObject workers — one per long-running task.

Pattern:
    worker = MyWorker(...)
    thread = QThread()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.finished.connect(thread.quit)
    ...

Workers expose a `cancel()` method; long loops check `self._should_cancel()`.
"""
from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from core.exporter import (
    AnnotatedVideoExporter,
    BoxCsvExporter,
    CocoJsonExporter,
    ExportOptions,
    MaskVideoExporter,
    PerFrameMaskExporter,
)
from core.tracker import TrackingSession

logger = logging.getLogger(__name__)


class _CancellableWorker(QObject):
    progress = pyqtSignal(int, int, str)        # current, total, message
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _should_cancel(self) -> bool:
        return self._cancelled


# ----------------------------------------------------------------------
# open video
# ----------------------------------------------------------------------
class VideoLoadWorker(_CancellableWorker):
    loaded = pyqtSignal(object)                 # emits VideoMeta

    def __init__(self, session: TrackingSession, path: str) -> None:
        super().__init__()
        self._session = session
        self._path = path

    def run(self) -> None:
        try:
            def _progress(cur: int, total: int) -> None:
                self.progress.emit(cur, total, "Indexing frames…")

            meta = self._session.open_video(self._path, ingest_progress=_progress)
            self.loaded.emit(meta)
        except Exception as exc:                # noqa: BLE001
            logger.exception("video load failed")
            self.error.emit(f"Failed to open video:\n{exc}")
        finally:
            self.finished.emit()


# ----------------------------------------------------------------------
# text prompt (GroundingDINO)
# ----------------------------------------------------------------------
class TextPromptWorker(_CancellableWorker):
    detections_ready = pyqtSignal(list)         # List[(oid, box, score, phrase)]

    def __init__(
        self,
        session: TrackingSession,
        frame_idx: int,
        classes: List[str],
        box_threshold: float,
        text_threshold: float,
    ) -> None:
        super().__init__()
        self._session = session
        self._frame_idx = frame_idx
        self._classes = classes
        self._box_t = box_threshold
        self._text_t = text_threshold

    def run(self) -> None:
        try:
            self.progress.emit(0, 1, "Running GroundingDINO…")
            results = self._session.add_text_prompt(
                self._frame_idx,
                self._classes,
                box_threshold=self._box_t,
                text_threshold=self._text_t,
            )
            self.progress.emit(1, 1, "Detection complete")
            self.detections_ready.emit(results)
        except Exception as exc:                # noqa: BLE001
            logger.exception("text prompt failed")
            self.error.emit(f"Text prompt failed:\n{exc}")
        finally:
            self.finished.emit()


# ----------------------------------------------------------------------
# propagation
# ----------------------------------------------------------------------
class PropagationWorker(_CancellableWorker):
    frame_done = pyqtSignal(int, dict)          # frame_idx, {obj_id: mask}

    def __init__(self, session: TrackingSession, start_frame: int = 0, reverse: bool = False) -> None:
        super().__init__()
        self._session = session
        self._start = start_frame
        self._reverse = reverse

    def run(self) -> None:
        total = self._session.num_frames
        try:
            def _on_frame(frame_idx: int, masks: dict) -> None:
                self.frame_done.emit(frame_idx, masks)
                # Progress for forward prop; reverse shows indeterminate from UI side.
                if not self._reverse:
                    self.progress.emit(frame_idx + 1, total, "Tracking…")

            self._session.propagate_all(
                start_frame_idx=self._start,
                reverse=self._reverse,
                on_frame=_on_frame,
                should_cancel=self._should_cancel,
            )
        except Exception as exc:                # noqa: BLE001
            logger.exception("propagation failed")
            self.error.emit(f"Tracking failed:\n{exc}\n\n{traceback.format_exc()}")
        finally:
            self.finished.emit()


# ----------------------------------------------------------------------
# export
# ----------------------------------------------------------------------
class ExportWorker(_CancellableWorker):
    """One worker that can run multiple export formats sequentially."""

    done = pyqtSignal(list)                     # list of output Paths

    def __init__(
        self,
        session: TrackingSession,
        out_dir: str,
        *,
        export_annotated: bool,
        export_mask_video: bool,
        export_masks_dir: bool,
        export_coco: bool,
        export_csv: bool,
        options: ExportOptions,
        base_name: str = "tracked",
    ) -> None:
        super().__init__()
        self._session = session
        self._out_dir = Path(out_dir)
        self._opts = options
        self._base = base_name

        self._export_annotated = export_annotated
        self._export_mask_video = export_mask_video
        self._export_masks_dir = export_masks_dir
        self._export_coco = export_coco
        self._export_csv = export_csv

    def run(self) -> None:
        outputs: list[Path] = []
        try:
            self._out_dir.mkdir(parents=True, exist_ok=True)

            if self._export_annotated:
                self.progress.emit(0, 1, "Exporting annotated video…")
                path = self._out_dir / f"{self._base}_annotated.mp4"
                AnnotatedVideoExporter(self._session, self._opts).export(
                    path,
                    progress=lambda c, t: self.progress.emit(c, t, "Annotated video"),
                    cancel=self._should_cancel,
                )
                outputs.append(path)

            if self._export_mask_video and not self._should_cancel():
                self.progress.emit(0, 1, "Exporting mask video…")
                path = self._out_dir / f"{self._base}_masks.mp4"
                MaskVideoExporter(self._session).export(
                    path,
                    progress=lambda c, t: self.progress.emit(c, t, "Mask video"),
                    cancel=self._should_cancel,
                )
                outputs.append(path)

            if self._export_masks_dir and not self._should_cancel():
                self.progress.emit(0, 1, "Writing per-frame PNG masks…")
                path = self._out_dir / f"{self._base}_masks_png"
                PerFrameMaskExporter(self._session).export(
                    path,
                    progress=lambda c, t: self.progress.emit(c, t, "PNG masks"),
                    cancel=self._should_cancel,
                )
                outputs.append(path)

            if self._export_coco and not self._should_cancel():
                self.progress.emit(0, 1, "Writing COCO JSON…")
                path = self._out_dir / f"{self._base}_coco.json"
                CocoJsonExporter(self._session).export(path, cancel=self._should_cancel)
                outputs.append(path)

            if self._export_csv and not self._should_cancel():
                self.progress.emit(0, 1, "Writing CSV of boxes…")
                path = self._out_dir / f"{self._base}_boxes.csv"
                BoxCsvExporter(self._session).export(path, cancel=self._should_cancel)
                outputs.append(path)

            self.done.emit([str(p) for p in outputs])
        except Exception as exc:                # noqa: BLE001
            logger.exception("export failed")
            self.error.emit(f"Export failed:\n{exc}")
        finally:
            self.finished.emit()
