"""Video display widget.

Responsibilities:
    - Show an RGB numpy frame with overlays
    - Capture mouse for (a) box drag, (b) positive/negative click prompts
    - Scale the frame to fit while preserving aspect ratio
    - Emit high-level signals the MainWindow can connect to

Kept deliberately free of model logic — just pixels and geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from utils.draw import annotate_frame, color_for_id


class Mode:
    IDLE = "idle"
    DRAW_BOX = "draw_box"
    ADD_POS_POINT = "add_pos_point"
    ADD_NEG_POINT = "add_neg_point"


@dataclass
class DisplayOptions:
    draw_boxes: bool = True
    draw_masks: bool = True
    draw_labels: bool = True
    mask_alpha: float = 0.45


class VideoCanvas(QWidget):
    # --- signals ---
    box_drawn = pyqtSignal(float, float, float, float)   # x1, y1, x2, y2 (in frame coords)
    point_added = pyqtSignal(float, float, bool)         # x, y, is_positive

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(False)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)

        self._mode = Mode.IDLE
        self._frame_rgb: Optional[np.ndarray] = None
        self._masks: Dict[int, np.ndarray] = {}
        self._labels: Dict[int, str] = {}
        self._opts = DisplayOptions()

        # interaction state
        self._drag_start: Optional[QPointF] = None     # widget coords
        self._drag_current: Optional[QPointF] = None
        self._pending_points: List[Tuple[float, float, bool]] = []  # frame-coord
        self._cached_pixmap: Optional[QPixmap] = None   # full-resolution composited image

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in {Mode.IDLE, Mode.DRAW_BOX, Mode.ADD_POS_POINT, Mode.ADD_NEG_POINT}:
            raise ValueError(mode)
        self._mode = mode
        cursor_map = {
            Mode.IDLE: Qt.CursorShape.ArrowCursor,
            Mode.DRAW_BOX: Qt.CursorShape.CrossCursor,
            Mode.ADD_POS_POINT: Qt.CursorShape.PointingHandCursor,
            Mode.ADD_NEG_POINT: Qt.CursorShape.ForbiddenCursor,
        }
        self.setCursor(cursor_map[mode])
        self._drag_start = None
        self._drag_current = None
        self.update()

    def mode(self) -> str:
        return self._mode

    def set_frame(self, frame_rgb: Optional[np.ndarray]) -> None:
        self._frame_rgb = frame_rgb
        self._rebuild_pixmap()
        self.update()

    def set_masks(self, masks: Dict[int, np.ndarray], labels: Dict[int, str] | None = None) -> None:
        self._masks = masks
        self._labels = labels or {}
        self._rebuild_pixmap()
        self.update()

    def set_display_options(self, opts: DisplayOptions) -> None:
        self._opts = opts
        self._rebuild_pixmap()
        self.update()

    def clear_pending_points(self) -> None:
        self._pending_points = []
        self.update()

    def pending_points(self) -> List[Tuple[float, float, bool]]:
        return list(self._pending_points)

    # ------------------------------------------------------------------
    # rendering pipeline
    # ------------------------------------------------------------------
    def _rebuild_pixmap(self) -> None:
        if self._frame_rgb is None:
            self._cached_pixmap = None
            return
        annotated = annotate_frame(
            self._frame_rgb,
            self._masks,
            self._labels,
            draw_masks=self._opts.draw_masks,
            draw_boxes=self._opts.draw_boxes,
            draw_labels=self._opts.draw_labels,
            mask_alpha=self._opts.mask_alpha,
        )
        h, w = annotated.shape[:2]
        # Ensure memory is contiguous — QImage assumes C-order.
        buf = np.ascontiguousarray(annotated)
        qimg = QImage(buf.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._cached_pixmap = QPixmap.fromImage(qimg)

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------
    def _frame_rect(self) -> Optional[QRectF]:
        """Return the widget-space rect that the frame is drawn into."""
        if self._frame_rgb is None:
            return None
        fh, fw = self._frame_rgb.shape[:2]
        ww, wh = self.width(), self.height()
        scale = min(ww / fw, wh / fh)
        draw_w, draw_h = fw * scale, fh * scale
        x = (ww - draw_w) / 2
        y = (wh - draw_h) / 2
        return QRectF(x, y, draw_w, draw_h)

    def _widget_to_frame(self, p: QPointF) -> Optional[QPointF]:
        rect = self._frame_rect()
        if rect is None or not rect.contains(p):
            return None
        fh, fw = self._frame_rgb.shape[:2]
        nx = (p.x() - rect.x()) / rect.width()
        ny = (p.y() - rect.y()) / rect.height()
        return QPointF(nx * fw, ny * fh)

    def _frame_to_widget(self, x: float, y: float) -> QPointF:
        rect = self._frame_rect()
        assert rect is not None and self._frame_rgb is not None
        fh, fw = self._frame_rgb.shape[:2]
        return QPointF(rect.x() + x / fw * rect.width(),
                       rect.y() + y / fh * rect.height())

    # ------------------------------------------------------------------
    # Qt events
    # ------------------------------------------------------------------
    def paintEvent(self, ev: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 18, 22))

        if self._cached_pixmap is None:
            p.setPen(QColor(140, 140, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Open a video to begin")
            return

        rect = self._frame_rect()
        if rect is None:
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(rect, self._cached_pixmap, QRectF(self._cached_pixmap.rect()))

        # Live box preview
        if (
            self._mode == Mode.DRAW_BOX
            and self._drag_start is not None
            and self._drag_current is not None
        ):
            pen = QPen(QColor(255, 215, 0))
            pen.setWidth(2)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            r = QRectF(self._drag_start, self._drag_current).normalized()
            p.drawRect(r)

        # Pending points
        for fx, fy, is_pos in self._pending_points:
            wp = self._frame_to_widget(fx, fy)
            color = QColor(50, 220, 90) if is_pos else QColor(230, 60, 60)
            p.setBrush(color)
            p.setPen(QPen(QColor(20, 20, 20), 2))
            p.drawEllipse(wp, 6.0, 6.0)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if self._frame_rgb is None:
            return
        if ev.button() != Qt.MouseButton.LeftButton:
            return

        pos = ev.position()
        if self._mode == Mode.DRAW_BOX:
            if self._frame_rect() is not None and self._frame_rect().contains(pos):
                self._drag_start = pos
                self._drag_current = pos
                self.update()
        elif self._mode in (Mode.ADD_POS_POINT, Mode.ADD_NEG_POINT):
            fp = self._widget_to_frame(pos)
            if fp is not None:
                is_pos = self._mode == Mode.ADD_POS_POINT
                self._pending_points.append((fp.x(), fp.y(), is_pos))
                self.point_added.emit(fp.x(), fp.y(), is_pos)
                self.update()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._mode == Mode.DRAW_BOX and self._drag_start is not None:
            self._drag_current = ev.position()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if self._mode == Mode.DRAW_BOX and self._drag_start is not None:
            start = self._drag_start
            end = ev.position()
            self._drag_start = None
            self._drag_current = None
            self.update()

            fp1 = self._widget_to_frame(start)
            fp2 = self._widget_to_frame(end)
            if fp1 is None or fp2 is None:
                return
            x1, y1 = min(fp1.x(), fp2.x()), min(fp1.y(), fp2.y())
            x2, y2 = max(fp1.x(), fp2.x()), max(fp1.y(), fp2.y())
            if (x2 - x1) < 3 or (y2 - y1) < 3:
                return  # ignore tiny drags (likely a mis-click)
            self.box_drawn.emit(x1, y1, x2, y2)

    def sizeHint(self) -> QSize:
        return QSize(960, 540)

    def resizeEvent(self, ev: QResizeEvent) -> None:
        super().resizeEvent(ev)
        self.update()
