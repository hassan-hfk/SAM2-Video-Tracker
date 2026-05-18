"""Timeline control strip — slider, play/pause, step buttons, frame counter."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
    QSizePolicy,
)


class Timeline(QWidget):
    frame_changed = pyqtSignal(int)     # emitted on slider drag or step
    play_toggled = pyqtSignal(bool)     # True = play

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._total = 0
        self._fps = 0.0
        self._playing = False

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 6)
        lay.setSpacing(6)

        self._btn_prev = QPushButton("◀")
        self._btn_play = QPushButton("▶")
        self._btn_play.setCheckable(True)
        self._btn_next = QPushButton("▶|")
        for b in (self._btn_prev, self._btn_play, self._btn_next):
            b.setFixedWidth(44)

        self._btn_prev.clicked.connect(self._on_prev)
        self._btn_next.clicked.connect(self._on_next)
        self._btn_play.toggled.connect(self._on_play)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._counter = QLabel("– / –")
        self._counter.setMinimumWidth(120)
        self._counter.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        lay.addWidget(self._btn_prev)
        lay.addWidget(self._btn_play)
        lay.addWidget(self._btn_next)
        lay.addWidget(self._slider, 1)
        lay.addWidget(self._counter)

    # --- public API ---
    def set_total(self, total: int, fps: float) -> None:
        self._total = int(max(0, total))
        self._fps = float(fps)
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, self._total - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._update_counter(0)

    def set_frame(self, idx: int) -> None:
        idx = max(0, min(self._total - 1, int(idx)))
        self._slider.blockSignals(True)
        self._slider.setValue(idx)
        self._slider.blockSignals(False)
        self._update_counter(idx)

    def current_frame(self) -> int:
        return int(self._slider.value())

    def set_playing(self, playing: bool) -> None:
        self._btn_play.blockSignals(True)
        self._btn_play.setChecked(playing)
        self._btn_play.setText("⏸" if playing else "▶")
        self._btn_play.blockSignals(False)
        self._playing = playing

    # --- internal ---
    def _on_prev(self) -> None:
        if self._total == 0:
            return
        new = max(0, self._slider.value() - 1)
        self._slider.setValue(new)

    def _on_next(self) -> None:
        if self._total == 0:
            return
        new = min(self._total - 1, self._slider.value() + 1)
        self._slider.setValue(new)

    def _on_slider_changed(self, v: int) -> None:
        self._update_counter(v)
        self.frame_changed.emit(v)

    def _on_play(self, checked: bool) -> None:
        self._playing = checked
        self._btn_play.setText("⏸" if checked else "▶")
        self.play_toggled.emit(checked)

    def _update_counter(self, v: int) -> None:
        if self._total == 0:
            self._counter.setText("– / –")
            return
        t = v / self._fps if self._fps > 0 else 0.0
        total_t = (self._total - 1) / self._fps if self._fps > 0 else 0.0
        self._counter.setText(f"{v} / {self._total - 1}  ({t:0.2f}s / {total_t:0.2f}s)")
