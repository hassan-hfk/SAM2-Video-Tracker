"""Right-hand dockable panels — object list and prompt controls.

These are pure UI; they emit signals that MainWindow interprets.
"""
from __future__ import annotations

from typing import Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from utils.draw import color_for_id


def _color_swatch(rgb: tuple[int, int, int], size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(*rgb))
    p.setPen(QColor(30, 30, 30))
    p.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    p.end()
    return QIcon(pm)


# ------------------------------------------------------------------
# Object list
# ------------------------------------------------------------------
class ObjectListPanel(QWidget):
    remove_requested = pyqtSignal(int)   # obj_id
    selection_changed = pyqtSignal(int)  # obj_id (-1 = none)
    rename_requested = pyqtSignal(int, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        header = QLabel("Tracked objects")
        header.setObjectName("panelHeader")
        lay.addWidget(header)

        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.itemSelectionChanged.connect(self._on_selection)
        self._list.itemChanged.connect(self._on_rename)
        lay.addWidget(self._list, 1)

        row = QHBoxLayout()
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.setEnabled(False)
        self._remove_btn.clicked.connect(self._on_remove)
        row.addWidget(self._remove_btn)
        row.addStretch(1)
        lay.addLayout(row)

    def set_objects(self, objects: Dict[int, str]) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for oid, name in sorted(objects.items()):
            item = QListWidgetItem(f"{name}  #{oid}")
            item.setIcon(_color_swatch(color_for_id(oid)))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            item.setData(Qt.ItemDataRole.UserRole, oid)
            self._list.addItem(item)
        self._list.blockSignals(False)
        self._remove_btn.setEnabled(self._list.count() > 0)

    def selected_id(self) -> int:
        item = self._list.currentItem()
        if item is None:
            return -1
        return int(item.data(Qt.ItemDataRole.UserRole))

    def _on_selection(self) -> None:
        self._remove_btn.setEnabled(self._list.currentItem() is not None)
        self.selection_changed.emit(self.selected_id())

    def _on_remove(self) -> None:
        oid = self.selected_id()
        if oid >= 0:
            self.remove_requested.emit(oid)

    def _on_rename(self, item: QListWidgetItem) -> None:
        oid = int(item.data(Qt.ItemDataRole.UserRole))
        text = item.text()
        # Accept either "name" or "name  #id"; strip the id part.
        name = text.split("#")[0].strip() or f"object"
        self.rename_requested.emit(oid, name)


# ------------------------------------------------------------------
# Box-prompt controls
# ------------------------------------------------------------------
class BoxPromptPanel(QWidget):
    draw_mode_toggled = pyqtSignal(bool)
    pos_point_mode_toggled = pyqtSignal(bool)
    neg_point_mode_toggled = pyqtSignal(bool)
    confirm_points_requested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)

        help_txt = QLabel(
            "<b>Box mode.</b> Toggle <i>Draw box</i>, then drag on the video to prompt "
            "SAM 2. Use positive/negative point tools to refine the active object."
        )
        help_txt.setWordWrap(True)
        lay.addWidget(help_txt)

        lbl = QLabel("Object label for next box:")
        self._label_edit = QLineEdit("object")
        lay.addWidget(lbl)
        lay.addWidget(self._label_edit)

        self._draw_btn = QToolButton()
        self._draw_btn.setText("Draw box")
        self._draw_btn.setCheckable(True)
        self._draw_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._draw_btn.toggled.connect(self.draw_mode_toggled.emit)

        self._pos_btn = QToolButton()
        self._pos_btn.setText("+ Positive")
        self._pos_btn.setCheckable(True)
        self._pos_btn.toggled.connect(self.pos_point_mode_toggled.emit)

        self._neg_btn = QToolButton()
        self._neg_btn.setText("− Negative")
        self._neg_btn.setCheckable(True)
        self._neg_btn.toggled.connect(self.neg_point_mode_toggled.emit)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._draw_btn)
        btn_row.addWidget(self._pos_btn)
        btn_row.addWidget(self._neg_btn)
        lay.addLayout(btn_row)

        self._confirm_btn = QPushButton("Apply points to selected object")
        self._confirm_btn.clicked.connect(self.confirm_points_requested.emit)
        lay.addWidget(self._confirm_btn)

        lay.addStretch(1)

    def label_text(self) -> str:
        return self._label_edit.text().strip() or "object"

    def reset_modes(self) -> None:
        for b in (self._draw_btn, self._pos_btn, self._neg_btn):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)


# ------------------------------------------------------------------
# Text-prompt controls (GroundingDINO)
# ------------------------------------------------------------------
class TextPromptPanel(QWidget):
    detect_requested = pyqtSignal(list, float, float)   # classes, box_t, text_t

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)

        help_txt = QLabel(
            "<b>Text mode.</b> Type classes separated by commas. "
            "GroundingDINO detects boxes on the current frame, then SAM 2 tracks them."
        )
        help_txt.setWordWrap(True)
        lay.addWidget(help_txt)

        self._classes_edit = QLineEdit()
        self._classes_edit.setPlaceholderText("helmet, vest, goggles, boots")
        lay.addWidget(self._classes_edit)

        form = QFormLayout()
        self._box_t = QDoubleSpinBox()
        self._box_t.setRange(0.0, 1.0)
        self._box_t.setSingleStep(0.05)
        self._box_t.setValue(0.30)
        self._text_t = QDoubleSpinBox()
        self._text_t.setRange(0.0, 1.0)
        self._text_t.setSingleStep(0.05)
        self._text_t.setValue(0.25)
        form.addRow("Box threshold", self._box_t)
        form.addRow("Text threshold", self._text_t)
        lay.addLayout(form)

        self._run_btn = QPushButton("Detect on current frame")
        self._run_btn.clicked.connect(self._emit_detect)
        lay.addWidget(self._run_btn)

        lay.addStretch(1)

    def _emit_detect(self) -> None:
        raw = self._classes_edit.text()
        classes = [c.strip() for c in raw.split(",") if c.strip()]
        if not classes:
            return
        self.detect_requested.emit(classes, float(self._box_t.value()), float(self._text_t.value()))


# ------------------------------------------------------------------
# Display options (checkbox strip)
# ------------------------------------------------------------------
class DisplayOptionsPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)

        self.show_masks = QCheckBox("Masks")
        self.show_masks.setChecked(True)
        self.show_boxes = QCheckBox("Boxes")
        self.show_boxes.setChecked(True)
        self.show_labels = QCheckBox("Labels")
        self.show_labels.setChecked(True)

        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0.0, 1.0)
        self.alpha.setSingleStep(0.05)
        self.alpha.setValue(0.45)
        self.alpha.setPrefix("α ")

        for w in (self.show_masks, self.show_boxes, self.show_labels):
            w.toggled.connect(self.changed.emit)
        self.alpha.valueChanged.connect(lambda _: self.changed.emit())

        lay.addWidget(self.show_masks)
        lay.addWidget(self.show_boxes)
        lay.addWidget(self.show_labels)
        lay.addWidget(self.alpha)
        lay.addStretch(1)


# ------------------------------------------------------------------
# Prompt tabs container (box mode / text mode)
# ------------------------------------------------------------------
class PromptPanel(QTabWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.box_panel = BoxPromptPanel()
        self.text_panel = TextPromptPanel()
        self.addTab(self.box_panel, "Box")
        self.addTab(self.text_panel, "Text")
