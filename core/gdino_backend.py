"""GroundingDINO wrapper — text prompt → bounding boxes.

The UI passes a free-form caption ("helmet. vest. goggles. boots."); we
return a list of (box_xyxy, score, phrase) tuples.

Notes on the caption format:
    GroundingDINO tokenises the caption once and uses cross-attention to align
    tokens with boxes. It works best when classes are separated by periods,
    lowercase, with no trailing punctuation after the last class (the library
    handles that internally).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GDinoConfig:
    checkpoint: str
    config_path: str
    device: str = "cuda"
    box_threshold: float = 0.30
    text_threshold: float = 0.25


Detection = Tuple[Tuple[float, float, float, float], float, str]
# (box_xyxy_pixels, score, phrase)


class GroundingDinoDetector:
    def __init__(self, cfg: GDinoConfig) -> None:
        self.cfg = cfg
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return

        if not Path(self.cfg.checkpoint).exists():
            raise FileNotFoundError(f"GDINO checkpoint not found: {self.cfg.checkpoint}")
        if not Path(self.cfg.config_path).exists():
            raise FileNotFoundError(f"GDINO config not found: {self.cfg.config_path}")

        from groundingdino.util.inference import load_model

        self._model = load_model(self.cfg.config_path, self.cfg.checkpoint)
        try:
            import torch
            self._model = self._model.to(torch.device(self.cfg.device))
        except Exception:  # pragma: no cover
            logger.exception("could not move GDINO to %s", self.cfg.device)

    def unload(self) -> None:
        self._model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @staticmethod
    def format_caption(classes: list[str]) -> str:
        """Turn ['helmet', 'vest'] into 'helmet. vest.' (the format GDINO wants)."""
        clean = [c.strip().lower().rstrip(".") for c in classes if c.strip()]
        if not clean:
            return ""
        return ". ".join(clean) + "."

    def detect(
        self,
        frame_rgb: np.ndarray,
        caption: str,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
    ) -> List[Detection]:
        if self._model is None:
            raise RuntimeError("GroundingDINO not loaded")

        if not caption:
            return []

        import torch
        from groundingdino.util.inference import predict
        import groundingdino.datasets.transforms as T
        from PIL import Image

        # GDINO's `predict` expects a (C, H, W) float tensor normalised per ImageNet.
        transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        pil_img = Image.fromarray(frame_rgb)
        image_tensor, _ = transform(pil_img, None)

        bt = box_threshold if box_threshold is not None else self.cfg.box_threshold
        tt = text_threshold if text_threshold is not None else self.cfg.text_threshold

        with torch.no_grad():
            boxes, logits, phrases = predict(
                model=self._model,
                image=image_tensor,
                caption=caption,
                box_threshold=bt,
                text_threshold=tt,
                device=self.cfg.device,
            )

        # `boxes` is (N, 4) in cxcywh normalised to [0, 1]. Convert to xyxy pixels.
        h, w = frame_rgb.shape[:2]
        results: List[Detection] = []
        for i, (cx, cy, bw, bh) in enumerate(boxes.tolist()):
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            x1 = float(max(0.0, min(w - 1, x1)))
            y1 = float(max(0.0, min(h - 1, y1)))
            x2 = float(max(0.0, min(w - 1, x2)))
            y2 = float(max(0.0, min(h - 1, y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            score = float(logits[i])
            phrase = str(phrases[i]) if i < len(phrases) else ""
            results.append(((x1, y1, x2, y2), score, phrase))
        return results
