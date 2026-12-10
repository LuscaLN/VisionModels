"""YOLO-World (L/S) e YOLOE (L/S) via `ultralytics` — detecção OV tempo-real.

Regra 7 Sauron — NENHUM peso no cwd do projeto:
  - `YOLO_CONFIG_DIR` -> `$HF_HOME/ultralytics/config` (definido ANTES do 1º import
    de `ultralytics`, que lê a env na importação);
  - `settings['weights_dir']` -> `$HF_HOME/ultralytics`;
  - o `.pt` é sempre pedido por CAMINHO ABSOLUTO em `$HF_HOME/ultralytics/<nome>`
    (`attempt_download_asset` baixa no caminho pedido; com nome nu baixaria no cwd);
  - load/set_classes rodam com cwd temporário = `$HF_HOME/ultralytics`, pois
    YOLOE baixa o encoder de texto (`mobileclip_blt.ts`) por nome relativo;
  - `clip.load` (YOLO-World) recebe `download_root=$HF_HOME/ultralytics/clip`.

YOLO-World pré-codifica o vocabulário em `set_classes()` (latência de texto fria
separável). YOLOE-seg usa `set_classes(names, get_text_pe(names))` e devolve
máscaras, convertidas para RLE COCO.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, mask_to_rle, to_numpy


def _hf_home() -> str:
    return os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def _weights_dir() -> str:
    """Diretório de pesos dentro de HF_HOME (sem poluir o cwd)."""
    d = Path(_hf_home()) / "ultralytics"
    d.mkdir(parents=True, exist_ok=True)
    return str(d.resolve())


def configure_cache() -> str:
    """Aponta config/pesos do ultralytics para HF_HOME. Chamar ANTES de importar ultralytics."""
    wdir = _weights_dir()
    cfg = Path(wdir) / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg))
    return wdir


def weight_path(source: str) -> str:
    """Caminho ABSOLUTO do peso em HF_HOME/ultralytics (download vai direto pra lá)."""
    if os.path.isabs(source):
        return source
    return os.path.join(_weights_dir(), os.path.basename(source))


@contextlib.contextmanager
def _in_dir(path: str):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _patch_clip_download_root(root: str) -> None:
    """Faz `clip.load` (usado pelo YOLO-World) baixar para HF_HOME, não ~/.cache/clip."""
    try:
        import clip  # type: ignore
    except Exception:
        return
    if getattr(clip.load, "_vm_patched", False):
        return
    orig = clip.load

    def load(name, *args, **kwargs):
        kwargs.setdefault("download_root", root)
        return orig(name, *args, **kwargs)

    load._vm_patched = True  # type: ignore[attr-defined]
    clip.load = load


class UltralyticsOVModel(BaseOVModel):
    @property
    def produces_masks(self) -> bool:  # type: ignore[override]
        s = os.path.basename(self.source).lower()
        return "seg" in s or "yoloe" in s

    @property
    def is_yoloe(self) -> bool:
        return "yoloe" in os.path.basename(self.source).lower()

    def load(self) -> None:
        if self._loaded:
            return
        wdir = configure_cache()
        import torch
        from ultralytics import YOLO

        try:
            from ultralytics import settings as ul_settings

            ul_settings.update({"weights_dir": wdir})
        except Exception:  # pragma: no cover - versões antigas
            pass
        _patch_clip_download_root(os.path.join(wdir, "clip"))
        self._torch = torch
        self._wdir = wdir
        self.weight_path = weight_path(self.source)
        with _in_dir(wdir):
            self.model = YOLO(self.weight_path)
        self.device_id = 0 if (str(self.device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self._classes: Optional[List[str]] = None
        self._loaded = True

    def encode_text(self, prompts: Sequence[str]):
        """Pré-codifica o vocabulário (YOLO-World: set_classes; YOLOE: + get_text_pe)."""
        if not self._loaded:
            self.load()
        classes = list(prompts)
        with _in_dir(self._wdir):
            if self.is_yoloe and hasattr(self.model, "get_text_pe"):
                try:
                    self.model.set_classes(classes, self.model.get_text_pe(classes))
                except TypeError:  # versões que aceitam só os nomes
                    self.model.set_classes(classes)
            elif hasattr(self.model, "set_classes"):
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

        bgr = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1])  # BGR
        results = self.model.predict(
            bgr,
            conf=conf_threshold,
            device=self.device_id,
            verbose=False,
            save=False,
            # máscaras na resolução ORIGINAL (sem letterbox/padding do 640x640)
            retina_masks=self.produces_masks,
        )[0]

        boxes_xyxy = to_numpy(results.boxes.xyxy).astype(np.float32)
        scores = to_numpy(results.boxes.conf).astype(np.float32)
        cats = to_numpy(results.boxes.cls).astype(np.int64)

        rles = None
        if self.produces_masks:
            rles = []
            masks = getattr(results, "masks", None)
            if masks is not None and len(scores):
                import cv2

                h, w = bgr.shape[:2]
                for m in to_numpy(masks.data):  # (N, mh, mw) float
                    mm = (m > 0.5).astype(np.uint8)
                    if mm.shape != (h, w):
                        mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                    rles.append(mask_to_rle(mm))
            if len(rles) != len(scores):  # sem máscara p/ alguma caixa: não inventa
                rles = None

        return Prediction(
            boxes_xyxy=boxes_xyxy,
            scores=scores,
            category_ids=cats,
            masks_rle=rles,
        )
