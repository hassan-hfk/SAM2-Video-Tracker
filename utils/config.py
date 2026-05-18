"""Persistent application settings.

Uses QSettings so paths, device choice, and model checkpoints survive restarts.
All keys are namespaced under the application org/name registered in main.py.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QSettings


@dataclass
class AppConfig:
    """Runtime configuration. Only serialisable primitives here."""

    # --- Model checkpoints ---
    sam2_checkpoint: str = ""
    sam2_model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml"
    gdino_checkpoint: str = ""
    gdino_config: str = ""            # groundingdino config .py path

    # --- Runtime ---
    device: str = "cuda"              # "cuda" | "cpu" | "mps"
    dtype: str = "float16"            # "float16" | "bfloat16" | "float32"

    # --- Detection / tracking defaults ---
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    reprompt_every_n: int = 0          # 0 = disabled; N = re-run GDINO every N frames

    # --- Export ---
    last_video_dir: str = ""
    last_export_dir: str = ""
    export_fps: int = 0                # 0 = inherit source
    export_codec: str = "mp4v"

    # --- UI ---
    theme: str = "dark"
    mask_alpha: float = 0.45
    draw_boxes: bool = True
    draw_masks: bool = True
    draw_labels: bool = True


class ConfigStore:
    """Thin wrapper over QSettings for AppConfig (de)serialisation."""

    GROUP = "app"

    def __init__(self) -> None:
        self._qs = QSettings()

    def load(self) -> AppConfig:
        cfg = AppConfig()
        self._qs.beginGroup(self.GROUP)
        try:
            for key, default in asdict(cfg).items():
                val = self._qs.value(key, default)
                # QSettings returns strings for many types; coerce back.
                if isinstance(default, bool):
                    val = str(val).lower() in {"1", "true", "yes"}
                elif isinstance(default, int):
                    try:
                        val = int(val)
                    except (TypeError, ValueError):
                        val = default
                elif isinstance(default, float):
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        val = default
                setattr(cfg, key, val)
        finally:
            self._qs.endGroup()
        return cfg

    def save(self, cfg: AppConfig) -> None:
        self._qs.beginGroup(self.GROUP)
        try:
            for key, val in asdict(cfg).items():
                self._qs.setValue(key, val)
        finally:
            self._qs.endGroup()
        self._qs.sync()
