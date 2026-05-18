"""Export dialog — user picks which formats to generate."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ExportDialog(QDialog):
    def __init__(
        self,
        default_dir: str,
        default_name: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export results")
        self.resize(520, 360)

        self.dir_edit = QLineEdit(default_dir)
        self.name_edit = QLineEdit(default_name)

        dir_row = QWidget()
        dlay = QHBoxLayout(dir_row)
        dlay.setContentsMargins(0, 0, 0, 0)
        dlay.addWidget(self.dir_edit, 1)
        btn = QPushButton("Browse…")
        def _pick() -> None:
            p = QFileDialog.getExistingDirectory(self, "Output directory", self.dir_edit.text())
            if p:
                self.dir_edit.setText(p)
        btn.clicked.connect(_pick)
        dlay.addWidget(btn)

        self.chk_annotated = QCheckBox("Annotated video (MP4) — frames with boxes/masks burned in")
        self.chk_annotated.setChecked(True)
        self.chk_mask_video = QCheckBox("Mask-only video (MP4)")
        self.chk_masks_dir = QCheckBox("Per-frame PNG masks (directory + index.json)")
        self.chk_coco = QCheckBox("COCO JSON (detections + track ids)")
        self.chk_csv = QCheckBox("CSV of bounding boxes per frame")

        self.mask_alpha = QDoubleSpinBox()
        self.mask_alpha.setRange(0.0, 1.0)
        self.mask_alpha.setSingleStep(0.05)
        self.mask_alpha.setValue(0.45)

        form = QFormLayout()
        form.addRow("Output folder", dir_row)
        form.addRow("Base name", self.name_edit)
        form.addRow("Mask alpha (for annotated)", self.mask_alpha)

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addLayout(form)
        root.addWidget(QLabel("<b>Formats</b>"))
        root.addWidget(self.chk_annotated)
        root.addWidget(self.chk_mask_video)
        root.addWidget(self.chk_masks_dir)
        root.addWidget(self.chk_coco)
        root.addWidget(self.chk_csv)
        root.addStretch(1)
        root.addWidget(btn_box)

    def result_options(self) -> dict:
        return dict(
            out_dir=self.dir_edit.text(),
            base_name=self.name_edit.text() or "tracked",
            export_annotated=self.chk_annotated.isChecked(),
            export_mask_video=self.chk_mask_video.isChecked(),
            export_masks_dir=self.chk_masks_dir.isChecked(),
            export_coco=self.chk_coco.isChecked(),
            export_csv=self.chk_csv.isChecked(),
            mask_alpha=float(self.mask_alpha.value()),
        )
