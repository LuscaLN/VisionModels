"""YOLO-World (L/S) e YOLOE (L/S) via `ultralytics` — detecção OV tempo-real.

Pesos `.pt` são direcionados a HF_HOME (via `settings['weights_dir']`) para NÃO
poluir a raiz do projeto (Regra 7 Sauron). YOLO-World pré-codifica o vocabulário
em `set_classes()` (latência de texto fria separável); YOLOE-seg também devolve
máscaras, convertidas para RLE COCO.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction


def _weights_dir() -> str:
    """Diretório de pesos dentro de HF_HOME (sem poluir o cwd)."""
    hf = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    d = Path(hf) / "ultralytics"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


class UltralyticsOVModel(BaseOVModel):
    @property
    def produces_masks(self) -> bool:  # type: ignore[override]
        return "seg" in self.source.lower() or "yoloe" in self.source.lower()

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from ultralytics import YOLO
        from ultralytics import settings as ul_settings

        # redireciona o download de pesos para HF_HOME/ultralytics
        wdir = _weights_dir()
        try:
            ul_settings.update({"weights_dir": wdir})
        except Exception:  # pragma: no cover - versões antigas
            pass
        self._torch = torch
        weight_path = os.path.join(wdir, self.source)
        self.model = YOLO(weight_path if os.path.exists(weight_path) else self.source)
        self.device_id = 0 if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._classes: Optional[List[str]] = None
        self._loaded = True

    def encode_text(self, prompts: Sequence[str]):
        """Pré-codifica o vocabulário (YOLO-World/YOLOE: set_classes)."""
        if not self._loaded:
            self.load()
        classes = list(prompts)
        if hasattr(self.model, "set_classes"):
            self.model.set_classes(classes)
        self._classes = classes
        return classes

    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        classes = list(prompts)
        if self._classes != classes:
            self.encode_text(classes)

        bgr = np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1]  # ultralytics espera BGR
        results = self.model.predict(
            bgr, conf=conf_threshold, device=self.device_id, verbose=False
        )[0]

        boxes_xyxy = results.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        scores = results.boxes.conf.detach().cpu().numpy().astype(np.float32)
        cats = results.boxes.cls.detach().cpu().numpy().astype(np.int64)

        rles = None
        if getattr(results, "masks", None) is not None and self.produces_masks:
            from pycocotools import mask as mask_utils

            h, w = bgr.shape[:2]
            data = results.masks.data.detach().cpu().numpy()  # (N, mh, mw) float
            rles = []
            import cv2

            for m in data:
                mm = (m > 0.5).astype(np.uint8)
                if mm.shape != (h, w):
                    mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                rle = mask_utils.encode(np.asfortranarray(mm))
                rle["counts"] = rle["counts"].decode("ascii")
                rles.append(rle)

        return Prediction(
            boxes_xyxy=boxes_xyxy,
            scores=scores,
            category_ids=cats,
            masks_rle=rles,
        )
