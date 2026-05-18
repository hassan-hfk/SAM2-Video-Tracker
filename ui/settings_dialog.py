"""Settings dialog — SAM2 / GDINO paths, device, defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from utils.config import AppConfig


def _path_row(parent: QWidget, field: QLineEdit, filter_str: str, is_dir: bool = False) -> QWidget:
    w = QWidget(parent)
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(field, 1)
    btn = QPushButton("Browse…")
    def _pick() -> None:
        if is_dir:
            p = QFileDialog.getExistingDirectory(parent, "Choose directory", field.text() or "")
        else:
            p, _ = QFileDialog.getOpenFileName(parent, "Choose file", field.text() or "", filter_str)
        if p:
            field.setText(p)
    btn.clicked.connect(_pick)
    lay.addWidget(btn)
    return w


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(620, 480)
        self._cfg = config

        tabs = QTabWidget(self)

        # --- Models tab ---
        models = QWidget()
        form = QFormLayout(models)

        self.sam2_ckpt = QLineEdit(config.sam2_checkpoint)
        self.sam2_cfg = QLineEdit(config.sam2_model_cfg)
        self.gdino_ckpt = QLineEdit(config.gdino_checkpoint)
        self.gdino_cfg = QLineEdit(config.gdino_config)

        form.addRow("SAM2 checkpoint (.pt)", _path_row(self, self.sam2_ckpt, "Checkpoint (*.pt *.pth)"))
        form.addRow("SAM2 model config", _path_row(self, self.sam2_cfg, "YAML (*.yaml)"))
        form.addRow("GDINO checkpoint (.pth)", _path_row(self, self.gdino_ckpt, "Checkpoint (*.pt *.pth)"))
        form.addRow("GDINO config (.py)", _path_row(self, self.gdino_cfg, "Python (*.py)"))

        # --- Runtime tab ---
        runtime = QWidget()
        rform = QFormLayout(runtime)
        self.device = QComboBox()
        self.device.addItems(["cuda", "cpu", "mps"])
        self.device.setCurrentText(config.device)
        self.dtype = QComboBox()
        self.dtype.addItems(["float16", "bfloat16", "float32"])
        self.dtype.setCurrentText(config.dtype)

        rform.addRow("Device", self.device)
        rform.addRow("Precision", self.dtype)

        self.box_thr = QDoubleSpinBox()
        self.box_thr.setRange(0.0, 1.0)
        self.box_thr.setSingleStep(0.05)
        self.box_thr.setValue(config.box_threshold)
        self.text_thr = QDoubleSpinBox()
        self.text_thr.setRange(0.0, 1.0)
        self.text_thr.setSingleStep(0.05)
        self.text_thr.setValue(config.text_threshold)
        rform.addRow("Default box threshold", self.box_thr)
        rform.addRow("Default text threshold", self.text_thr)

        # --- Export tab ---
        exp = QWidget()
        eform = QFormLayout(exp)
        self.fps = QSpinBox()
        self.fps.setRange(0, 240)
        self.fps.setValue(config.export_fps)
        self.fps.setSpecialValueText("inherit from source")
        eform.addRow("Export FPS", self.fps)

        tabs.addTab(models, "Models")
        tabs.addTab(runtime, "Runtime")
        tabs.addTab(exp, "Export")

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(tabs, 1)
        root.addWidget(btn_box)

    def updated_config(self) -> AppConfig:
        self._cfg.sam2_checkpoint = self.sam2_ckpt.text()
        self._cfg.sam2_model_cfg = self.sam2_cfg.text()
        self._cfg.gdino_checkpoint = self.gdino_ckpt.text()
        self._cfg.gdino_config = self.gdino_cfg.text()
        self._cfg.device = self.device.currentText()
        self._cfg.dtype = self.dtype.currentText()
        self._cfg.box_threshold = float(self.box_thr.value())
        self._cfg.text_threshold = float(self.text_thr.value())
        self._cfg.export_fps = int(self.fps.value())
        return self._cfg
