"""Main application window — the glue layer.

Owns:
    - The single TrackingSession (model backends + video + mask cache).
    - All widgets (video canvas, timeline, panels, dialogs).
    - Worker threads — created per-task, cleaned up on finish.
    - A QTimer driving video playback.

Threading policy:
    Only one long-running worker may exist at a time. When the user triggers
    a new long-running task, we guard with `_is_busy()` and bail out with a
    status-bar message rather than queueing. Workers live on a dedicated
    QThread which is destroyed as soon as the worker's `finished` signal fires.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, QThread, QTimer, Qt, pyqtSlot
from PyQt6.QtGui import QAction, QCloseEvent, QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from app.workers import (
    ExportWorker,
    PropagationWorker,
    TextPromptWorker,
    VideoLoadWorker,
    _CancellableWorker,
)
from core.exporter import ExportOptions
from core.gdino_backend import GDinoConfig
from core.sam2_backend import Sam2Config
from core.tracker import TrackingSession
from ui.export_dialog import ExportDialog
from ui.panels import DisplayOptionsPanel, ObjectListPanel, PromptPanel
from ui.settings_dialog import SettingsDialog
from ui.timeline import Timeline
from ui.video_canvas import DisplayOptions, Mode, VideoCanvas
from utils.config import AppConfig, ConfigStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------
class _ThreadBundle:
    """Pair of (QThread, worker) with tidy shutdown.

    We keep one bundle at a time in MainWindow; replacing it shuts the old
    one down cleanly. The worker is reparented into the thread, and the
    thread is scheduled for deletion once it quits.
    """

    def __init__(self, worker: _CancellableWorker) -> None:
        self.worker = worker
        self.thread = QThread()
        worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run)
        worker.finished.connect(self.thread.quit)
        worker.finished.connect(worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

    def start(self) -> None:
        self.thread.start()

    def request_cancel(self) -> None:
        self.worker.cancel()

    def is_running(self) -> bool:
        return self.thread.isRunning()


# ---------------------------------------------------------------------
# main window
# ---------------------------------------------------------------------
class MainWindow(QMainWindow):
    PLAYBACK_INTERVAL_CAP_MS = 16          # ~60 fps UI cap

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SAM2 Universal Tracker")
        self.resize(1480, 900)

        # --- state ---
        self._config_store = ConfigStore()
        self._config: AppConfig = self._config_store.load()
        self._session: Optional[TrackingSession] = None
        self._bundle: Optional[_ThreadBundle] = None
        self._current_frame: int = 0
        self._selected_obj_id: int = -1

        # playback
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_playback_tick)

        # --- build ui ---
        self._build_central()
        self._build_docks()
        self._build_menus()
        self._build_status_bar()

        self._apply_display_options()
        self._set_video_loaded(False)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def _build_central(self) -> None:
        central = QWidget(objectName="centralWidget")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._canvas = VideoCanvas()
        self._canvas.box_drawn.connect(self._on_box_drawn)

        self._display_opts = DisplayOptionsPanel()
        self._display_opts.changed.connect(self._apply_display_options)

        self._timeline = Timeline()
        self._timeline.frame_changed.connect(self._on_seek)
        self._timeline.play_toggled.connect(self._on_play_toggled)

        lay.addWidget(self._canvas, 1)
        lay.addWidget(self._display_opts)
        lay.addWidget(self._timeline)
        self.setCentralWidget(central)

    def _build_docks(self) -> None:
        # Prompt panel (Box / Text tabs)
        self._prompts = PromptPanel()
        self._prompts.box_panel.draw_mode_toggled.connect(
            lambda on: self._set_canvas_mode(Mode.DRAW_BOX if on else Mode.IDLE)
        )
        self._prompts.box_panel.pos_point_mode_toggled.connect(
            lambda on: self._set_canvas_mode(Mode.ADD_POS_POINT if on else Mode.IDLE)
        )
        self._prompts.box_panel.neg_point_mode_toggled.connect(
            lambda on: self._set_canvas_mode(Mode.ADD_NEG_POINT if on else Mode.IDLE)
        )
        self._prompts.box_panel.confirm_points_requested.connect(self._apply_pending_points)
        self._prompts.text_panel.detect_requested.connect(self._on_text_detect)

        dock_prompts = QDockWidget("Prompts", self)
        dock_prompts.setWidget(self._prompts)
        dock_prompts.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_prompts)

        # Object list
        self._objects = ObjectListPanel()
        self._objects.remove_requested.connect(self._on_remove_object)
        self._objects.selection_changed.connect(self._on_object_selected)
        self._objects.rename_requested.connect(self._on_rename_object)

        dock_objects = QDockWidget("Objects", self)
        dock_objects.setWidget(self._objects)
        dock_objects.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_objects)

        self._dock_prompts = dock_prompts
        self._dock_objects = dock_objects

    def _build_menus(self) -> None:
        mb = self.menuBar()

        # --- File ---
        m_file = mb.addMenu("&File")

        self._act_open = QAction("&Open video…", self)
        self._act_open.setShortcut(QKeySequence.StandardKey.Open)
        self._act_open.triggered.connect(self._on_open_video)
        m_file.addAction(self._act_open)

        self._act_close_video = QAction("&Close video", self)
        self._act_close_video.triggered.connect(self._on_close_video)
        m_file.addAction(self._act_close_video)

        m_file.addSeparator()

        self._act_export = QAction("&Export results…", self)
        self._act_export.setShortcut("Ctrl+E")
        self._act_export.triggered.connect(self._on_export)
        m_file.addAction(self._act_export)

        m_file.addSeparator()

        act_settings = QAction("&Settings…", self)
        act_settings.setShortcut("Ctrl+,")
        act_settings.triggered.connect(self._on_settings)
        m_file.addAction(act_settings)

        m_file.addSeparator()

        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        # --- Edit ---
        m_edit = mb.addMenu("&Edit")

        self._act_reset = QAction("&Reset all prompts", self)
        self._act_reset.setShortcut("Ctrl+Shift+R")
        self._act_reset.triggered.connect(self._on_reset_all)
        m_edit.addAction(self._act_reset)

        # --- Tracking ---
        m_track = mb.addMenu("&Tracking")

        self._act_propagate = QAction("&Track forward", self)
        self._act_propagate.setShortcut("Ctrl+T")
        self._act_propagate.triggered.connect(lambda: self._start_propagation(reverse=False))
        m_track.addAction(self._act_propagate)

        self._act_propagate_rev = QAction("Track &backward", self)
        self._act_propagate_rev.triggered.connect(lambda: self._start_propagation(reverse=True))
        m_track.addAction(self._act_propagate_rev)

        m_track.addSeparator()

        self._act_cancel = QAction("&Cancel current task", self)
        self._act_cancel.setShortcut("Esc")
        self._act_cancel.triggered.connect(self._cancel_current)
        self._act_cancel.setEnabled(False)
        m_track.addAction(self._act_cancel)

        # --- View ---
        m_view = mb.addMenu("&View")
        m_view.addAction(self._dock_prompts.toggleViewAction())
        m_view.addAction(self._dock_objects.toggleViewAction())

        # --- Help ---
        m_help = mb.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self._on_about)
        m_help.addAction(act_about)

    def _build_status_bar(self) -> None:
        sb = self.statusBar()
        self._status_label = QLabel("Ready")
        self._status_label.setMinimumWidth(280)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFixedWidth(220)
        self._progress.setVisible(False)
        sb.addWidget(self._status_label, 1)
        sb.addPermanentWidget(self._progress)

    # ------------------------------------------------------------------
    # session lifecycle
    # ------------------------------------------------------------------
    def _ensure_session(self, *, need_gdino: bool) -> Optional[TrackingSession]:
        """Construct the session if needed; validate config; load models."""
        cfg = self._config
        if not cfg.sam2_checkpoint or not Path(cfg.sam2_checkpoint).exists():
            QMessageBox.warning(
                self,
                "Configure SAM 2",
                "SAM 2 checkpoint is not set (or the file is missing). "
                "Open Settings and point to a valid sam2 .pt file.",
            )
            return None
        if need_gdino and (not cfg.gdino_checkpoint or not Path(cfg.gdino_checkpoint).exists()):
            QMessageBox.warning(
                self,
                "Configure GroundingDINO",
                "Text prompts require a GroundingDINO checkpoint and config. "
                "Open Settings and set them.",
            )
            return None

        if self._session is None:
            sam2_cfg = Sam2Config(
                checkpoint=cfg.sam2_checkpoint,
                model_cfg=cfg.sam2_model_cfg,
                device=cfg.device,
                dtype=cfg.dtype,
            )
            gdino_cfg = None
            if cfg.gdino_checkpoint and cfg.gdino_config:
                gdino_cfg = GDinoConfig(
                    checkpoint=cfg.gdino_checkpoint,
                    config_path=cfg.gdino_config,
                    device=cfg.device,
                    box_threshold=cfg.box_threshold,
                    text_threshold=cfg.text_threshold,
                )
            self._session = TrackingSession(sam2_cfg, gdino_cfg)

        try:
            self._session.load_models(load_gdino=need_gdino)
        except Exception as exc:                     # noqa: BLE001
            logger.exception("model load failed")
            QMessageBox.critical(self, "Model load failed", str(exc))
            return None
        return self._session

    # ------------------------------------------------------------------
    # busy / worker management
    # ------------------------------------------------------------------
    def _is_busy(self) -> bool:
        return self._bundle is not None and self._bundle.is_running()

    def _run_worker(self, worker: _CancellableWorker) -> None:
        """Start a worker on its own thread. Only one worker runs at a time."""
        if self._is_busy():
            self._set_status("Another task is already running — wait or cancel it.")
            return
        worker.progress.connect(self._on_worker_progress)
        worker.error.connect(self._on_worker_error)
        worker.finished.connect(self._on_worker_finished)
        bundle = _ThreadBundle(worker)
        self._bundle = bundle
        self._act_cancel.setEnabled(True)
        self._progress.setVisible(True)
        bundle.start()

    def _cancel_current(self) -> None:
        if self._bundle is not None and self._bundle.is_running():
            self._bundle.request_cancel()
            self._set_status("Cancelling…")

    @pyqtSlot()
    def _on_worker_finished(self) -> None:
        self._bundle = None
        self._act_cancel.setEnabled(False)
        self._progress.setVisible(False)
        self._progress.setValue(0)

    @pyqtSlot(int, int, str)
    def _on_worker_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            pct = int(100 * cur / total)
            self._progress.setRange(0, 100)
            self._progress.setValue(pct)
        else:
            # Indeterminate
            self._progress.setRange(0, 0)
        self._set_status(f"{msg}  ({cur}/{total})" if total > 0 else msg)

    @pyqtSlot(str)
    def _on_worker_error(self, msg: str) -> None:
        logger.error("worker error: %s", msg)
        QMessageBox.critical(self, "Task failed", msg)

    def _set_status(self, msg: str) -> None:
        self._status_label.setText(msg)

    # ------------------------------------------------------------------
    # file / session actions
    # ------------------------------------------------------------------
    def _on_open_video(self) -> None:
        if self._is_busy():
            self._set_status("Busy — wait for the current task to finish.")
            return

        start_dir = self._config.last_video_dir or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open video",
            start_dir,
            "Video files (*.mp4 *.mov *.avi *.mkv *.webm);;All files (*)",
        )
        if not path:
            return

        self._config.last_video_dir = str(Path(path).parent)
        self._config_store.save(self._config)

        session = self._ensure_session(need_gdino=False)
        if session is None:
            return

        self._set_status(f"Opening {Path(path).name}…")
        worker = VideoLoadWorker(session, path)
        worker.loaded.connect(self._on_video_loaded)
        self._run_worker(worker)

    @pyqtSlot(object)
    def _on_video_loaded(self, meta) -> None:
        self._timeline.set_total(meta.num_frames, meta.fps)
        self._current_frame = 0
        self._refresh_canvas()
        self._set_video_loaded(True)
        self._objects.set_objects({})
        self._set_status(
            f"Loaded {meta.path.name}  "
            f"({meta.width}×{meta.height}, {meta.num_frames} frames, {meta.fps:.2f} fps)"
        )

    def _on_close_video(self) -> None:
        if self._is_busy():
            self._set_status("Busy — wait for the current task to finish.")
            return
        if self._session is not None:
            self._session.reset_all()
        self._canvas.set_frame(None)
        self._canvas.set_masks({}, {})
        self._timeline.set_total(0, 0.0)
        self._objects.set_objects({})
        self._set_video_loaded(False)
        self._set_status("Video closed")

    def _set_video_loaded(self, loaded: bool) -> None:
        self._act_close_video.setEnabled(loaded)
        self._act_export.setEnabled(loaded)
        self._act_reset.setEnabled(loaded)
        self._act_propagate.setEnabled(loaded)
        self._act_propagate_rev.setEnabled(loaded)
        self._prompts.setEnabled(loaded)
        self._timeline.setEnabled(loaded)

    # ------------------------------------------------------------------
    # canvas mode helpers
    # ------------------------------------------------------------------
    def _set_canvas_mode(self, mode: str) -> None:
        # Exclusive modes: turning on one should turn off the others.
        # The tool buttons are wired separately, so we just update the canvas.
        self._canvas.set_mode(mode)
        if mode == Mode.IDLE:
            self._set_status("Ready")
        elif mode == Mode.DRAW_BOX:
            self._set_status("Draw mode — drag a box on the video to prompt SAM 2.")
        elif mode == Mode.ADD_POS_POINT:
            self._set_status("Click to add positive points. Then click 'Apply points'.")
        elif mode == Mode.ADD_NEG_POINT:
            self._set_status("Click to add negative points. Then click 'Apply points'.")

    # ------------------------------------------------------------------
    # prompting
    # ------------------------------------------------------------------
    @pyqtSlot(float, float, float, float)
    def _on_box_drawn(self, x1: float, y1: float, x2: float, y2: float) -> None:
        session = self._ensure_session(need_gdino=False)
        if session is None or session.meta is None:
            return
        label = self._prompts.box_panel.label_text()
        try:
            oid, _ = session.add_box_prompt(self._current_frame, (x1, y1, x2, y2), label=label)
        except Exception as exc:                        # noqa: BLE001
            logger.exception("box prompt failed")
            QMessageBox.critical(self, "Prompt failed", str(exc))
            return

        self._objects.set_objects(session.labels_map())
        self._selected_obj_id = oid
        self._refresh_canvas()
        self._set_status(f"Registered '{label}' as object #{oid}. Run Track to propagate.")

    def _apply_pending_points(self) -> None:
        """Take positive/negative clicks from the canvas and commit them to the selected object."""
        session = self._session
        if session is None:
            return
        pts = self._canvas.pending_points()
        if not pts:
            self._set_status("No points to apply.")
            return
        if self._selected_obj_id < 0:
            QMessageBox.information(
                self,
                "Select an object",
                "Select an object in the Objects list before applying points.",
            )
            return
        arr_xy = np.array([[p[0], p[1]] for p in pts], dtype=np.float32)
        arr_lbl = np.array([1 if p[2] else 0 for p in pts], dtype=np.int32)
        try:
            session.add_point_prompt(
                self._current_frame,
                arr_xy,
                arr_lbl,
                obj_id=self._selected_obj_id,
            )
        except Exception as exc:                        # noqa: BLE001
            logger.exception("point prompt failed")
            QMessageBox.critical(self, "Prompt failed", str(exc))
            return
        self._canvas.clear_pending_points()
        self._refresh_canvas()
        self._set_status(f"Applied {len(pts)} point(s) to object #{self._selected_obj_id}.")

    @pyqtSlot(list, float, float)
    def _on_text_detect(self, classes: list, box_t: float, text_t: float) -> None:
        session = self._ensure_session(need_gdino=True)
        if session is None or session.meta is None:
            return
        if self._is_busy():
            self._set_status("Busy — wait or cancel first.")
            return

        self._set_status(f"Running GroundingDINO for {classes!r}…")
        worker = TextPromptWorker(
            session,
            frame_idx=self._current_frame,
            classes=list(classes),
            box_threshold=box_t,
            text_threshold=text_t,
        )
        worker.detections_ready.connect(self._on_detections_ready)
        self._run_worker(worker)

    @pyqtSlot(list)
    def _on_detections_ready(self, results: list) -> None:
        if self._session is None:
            return
        self._objects.set_objects(self._session.labels_map())
        self._refresh_canvas()
        if results:
            self._set_status(
                f"Detected {len(results)} object(s). Run Track to propagate."
            )
        else:
            self._set_status("No detections — try lowering thresholds.")

    # ------------------------------------------------------------------
    # objects panel
    # ------------------------------------------------------------------
    @pyqtSlot(int)
    def _on_object_selected(self, obj_id: int) -> None:
        self._selected_obj_id = obj_id

    @pyqtSlot(int)
    def _on_remove_object(self, obj_id: int) -> None:
        if self._session is None:
            return
        try:
            self._session.remove_object(obj_id)
        except Exception as exc:                        # noqa: BLE001
            logger.exception("remove failed")
            QMessageBox.warning(self, "Remove failed", str(exc))
            return
        if self._selected_obj_id == obj_id:
            self._selected_obj_id = -1
        self._objects.set_objects(self._session.labels_map())
        self._refresh_canvas()
        self._set_status(f"Removed object #{obj_id}.")

    @pyqtSlot(int, str)
    def _on_rename_object(self, obj_id: int, new_name: str) -> None:
        if self._session is None:
            return
        obj = self._session.objects.get(obj_id)
        if obj is None:
            return
        obj.label = new_name
        # Keep the session's internal dict in sync. (objects property returns a copy;
        # we mutate the live entry through the returned reference here.)
        self._session._objects[obj_id].label = new_name  # noqa: SLF001
        self._refresh_canvas()

    def _on_reset_all(self) -> None:
        if self._session is None:
            return
        if self._is_busy():
            self._set_status("Busy — wait for the current task to finish.")
            return
        r = QMessageBox.question(
            self,
            "Reset all prompts",
            "Remove every tracked object and clear all prompts? "
            "The video stays loaded.",
        )
        if r != QMessageBox.StandardButton.Yes:
            return
        self._session.reset_all()
        self._objects.set_objects({})
        self._canvas.clear_pending_points()
        self._refresh_canvas()
        self._selected_obj_id = -1
        self._set_status("All prompts cleared.")

    # ------------------------------------------------------------------
    # playback & seeking
    # ------------------------------------------------------------------
    @pyqtSlot(int)
    def _on_seek(self, frame_idx: int) -> None:
        self._current_frame = int(frame_idx)
        self._refresh_canvas()

    @pyqtSlot(bool)
    def _on_play_toggled(self, playing: bool) -> None:
        if playing:
            if self._session is None or self._session.meta is None:
                self._timeline.set_playing(False)
                return
            fps = self._session.meta.fps or 30.0
            interval = max(self.PLAYBACK_INTERVAL_CAP_MS, int(1000.0 / fps))
            self._play_timer.start(interval)
        else:
            self._play_timer.stop()

    def _on_playback_tick(self) -> None:
        if self._session is None or self._session.meta is None:
            self._play_timer.stop()
            self._timeline.set_playing(False)
            return
        last = self._session.meta.num_frames - 1
        nxt = self._current_frame + 1
        if nxt > last:
            self._play_timer.stop()
            self._timeline.set_playing(False)
            return
        self._timeline.set_frame(nxt)
        self._current_frame = nxt
        self._refresh_canvas()

    # ------------------------------------------------------------------
    # propagation
    # ------------------------------------------------------------------
    def _start_propagation(self, *, reverse: bool) -> None:
        if self._session is None or self._session.meta is None:
            return
        if not self._session.objects:
            QMessageBox.information(
                self,
                "No objects",
                "Add at least one prompt (box or text) before tracking.",
            )
            return
        if self._is_busy():
            self._set_status("Busy — wait or cancel first.")
            return

        self._set_status("Tracking…" + (" (reverse)" if reverse else ""))
        worker = PropagationWorker(
            self._session,
            start_frame=self._current_frame,
            reverse=reverse,
        )
        worker.frame_done.connect(self._on_prop_frame)
        self._run_worker(worker)

    @pyqtSlot(int, dict)
    def _on_prop_frame(self, frame_idx: int, masks: dict) -> None:
        # Only refresh canvas if the user is currently viewing the frame we just got.
        if frame_idx == self._current_frame:
            self._refresh_canvas()

    # ------------------------------------------------------------------
    # export
    # ------------------------------------------------------------------
    def _on_export(self) -> None:
        if self._session is None or self._session.meta is None:
            return
        if self._is_busy():
            self._set_status("Busy — wait or cancel first.")
            return

        base = self._session.meta.path.stem
        default_dir = self._config.last_export_dir or str(self._session.meta.path.parent)
        dlg = ExportDialog(default_dir=default_dir, default_name=base, parent=self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return

        opts = dlg.result_options()
        if not any(
            [
                opts["export_annotated"],
                opts["export_mask_video"],
                opts["export_masks_dir"],
                opts["export_coco"],
                opts["export_csv"],
            ]
        ):
            self._set_status("Pick at least one export format.")
            return

        self._config.last_export_dir = opts["out_dir"]
        self._config_store.save(self._config)

        export_opts = ExportOptions(
            draw_boxes=self._display_opts.show_boxes.isChecked(),
            draw_masks=self._display_opts.show_masks.isChecked(),
            draw_labels=self._display_opts.show_labels.isChecked(),
            mask_alpha=float(opts["mask_alpha"]),
            fps=None if self._config.export_fps == 0 else float(self._config.export_fps),
        )

        worker = ExportWorker(
            self._session,
            out_dir=opts["out_dir"],
            export_annotated=opts["export_annotated"],
            export_mask_video=opts["export_mask_video"],
            export_masks_dir=opts["export_masks_dir"],
            export_coco=opts["export_coco"],
            export_csv=opts["export_csv"],
            options=export_opts,
            base_name=opts["base_name"],
        )
        worker.done.connect(self._on_export_done)
        self._run_worker(worker)

    @pyqtSlot(list)
    def _on_export_done(self, files: list) -> None:
        if not files:
            self._set_status("Export cancelled.")
            return
        QMessageBox.information(
            self,
            "Export complete",
            "Wrote:\n\n" + "\n".join(files),
        )
        self._set_status(f"Exported {len(files)} file(s).")

    # ------------------------------------------------------------------
    # settings / about
    # ------------------------------------------------------------------
    def _on_settings(self) -> None:
        if self._is_busy():
            self._set_status("Wait for the current task to finish before changing settings.")
            return
        dlg = SettingsDialog(self._config, parent=self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        new_cfg = dlg.updated_config()
        # If the user changed model paths or device, drop the session so it rebuilds.
        self._config = new_cfg
        self._config_store.save(self._config)
        if self._session is not None:
            self._session.close()
            self._session = None
            self._canvas.set_frame(None)
            self._canvas.set_masks({}, {})
            self._timeline.set_total(0, 0.0)
            self._objects.set_objects({})
            self._set_video_loaded(False)
            self._set_status("Settings saved. Open a video to reload with new config.")
        else:
            self._set_status("Settings saved.")

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About SAM2 Universal Tracker",
            "<h3>SAM2 Universal Tracker</h3>"
            "<p>A desktop app for prompt-driven video tracking with SAM 2 and GroundingDINO.</p>"
            "<p>Draw a box or type class names — the app handles the rest.</p>"
            "<p style='color:#9aa0ad'>Version 0.1.0</p>",
        )

    # ------------------------------------------------------------------
    # canvas refresh
    # ------------------------------------------------------------------
    def _refresh_canvas(self) -> None:
        if self._session is None or self._session.meta is None:
            self._canvas.set_frame(None)
            self._canvas.set_masks({}, {})
            return
        try:
            frame = self._session.frame(self._current_frame)
        except Exception:                               # noqa: BLE001
            logger.exception("failed to read frame %d", self._current_frame)
            return
        self._canvas.set_frame(frame)
        masks = self._session.masks_for_frame(self._current_frame)
        self._canvas.set_masks(masks, self._session.labels_map())

    def _apply_display_options(self) -> None:
        opts = DisplayOptions(
            draw_boxes=self._display_opts.show_boxes.isChecked(),
            draw_masks=self._display_opts.show_masks.isChecked(),
            draw_labels=self._display_opts.show_labels.isChecked(),
            mask_alpha=float(self._display_opts.alpha.value()),
        )
        self._canvas.set_display_options(opts)

    # ------------------------------------------------------------------
    # shutdown
    # ------------------------------------------------------------------
    def closeEvent(self, ev: QCloseEvent) -> None:
        # Save config and tear down any running worker + the session.
        self._config_store.save(self._config)

        if self._bundle is not None and self._bundle.is_running():
            self._bundle.request_cancel()
            # Wait up to ~3 seconds for the worker to bail out cleanly.
            self._bundle.thread.quit()
            if not self._bundle.thread.wait(3000):
                logger.warning("worker thread did not exit cleanly")

        if self._session is not None:
            try:
                self._session.close()
            except Exception:                           # noqa: BLE001
                logger.exception("session close failed")

        super().closeEvent(ev)
