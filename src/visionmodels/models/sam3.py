"""SAM 3 (facebook/sam3) — segmentação por conceito (OVOD+OVIS).

Repo gated: exige `token=` (HF_TOKEN exportado de .env, como no smoke). SAM 3 é
*per-concept*: roda um forward por prompt de texto e produz máscaras + scores. O
wrapper agrega todas as instâncias de todos os conceitos numa única `Prediction`
com `masks_rle` (+ caixa tight derivada via `boxes_from_mask_xyxy`).

A API dedicada (`Sam3Model`/`Sam3Processor`) e o fallback genérico (`AutoModel`/
`AutoProcessor`, `trust_remote_code`) seguem a ordem que passou no smoke.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction


def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or None


def _to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class Sam3Model(BaseOVModel):
    produces_masks = True

    def load(self) -> None:
        if self._loaded:
            return
        import torch

        self._torch = torch
        tok = _hf_token()
        attempts = []
        try:
            from transformers import Sam3Model as _HFSam3
            from transformers import Sam3Processor

            self.processor = Sam3Processor.from_pretrained(self.source, token=tok)
            self.model = _HFSam3.from_pretrained(self.source, token=tok).to(self.device).eval()
            self._loaded = True
            return
        except Exception as e:  # pragma: no cover - depende da versão instalada
            attempts.append(f"Sam3Model/Sam3Processor: {e}")
        try:
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                self.source, token=tok, trust_remote_code=True
            )
            self.model = (
                AutoModel.from_pretrained(self.source, token=tok, trust_remote_code=True)
                .to(self.device)
                .eval()
            )
            self._loaded = True
            return
        except Exception as e:  # pragma: no cover
            attempts.append(f"AutoModel/AutoProcessor: {e}")
        raise RuntimeError("SAM 3 indisponível. Tentativas: " + " | ".join(attempts)[:500])

    def _encode_masks(self, masks: np.ndarray) -> List[dict]:
        from pycocotools import mask as mask_utils

        out = []
        for m in masks:
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            out.append(rle)
        return out

    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        from PIL import Image

        from ..eval.mask_to_bbox import mask_to_bbox
        from .base import xywh_to_xyxy

        torch = self._torch
        img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))

        boxes, scores, cats, rles = [], [], [], []
        for cat_id, concept in enumerate(prompts):
            inputs = self.processor(images=img, text=[concept], return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
            res = self.processor.post_process_instance_segmentation(
                outputs, threshold=conf_threshold, target_sizes=[(img.height, img.width)]
            )[0]
            masks = _to_numpy(res["masks"])  # (K, H, W) bool/uint8
            inst_scores = _to_numpy(res["scores"]).reshape(-1)
            if masks.ndim == 2:
                masks = masks[None]
            for m, s in zip(masks, inst_scores):
                if s < conf_threshold:
                    continue
                m = m.astype(bool)
                bb = mask_to_bbox(m)
                if bb is None:
                    continue
                boxes.append(xywh_to_xyxy(bb))
                scores.append(float(s))
                cats.append(cat_id)
                rles.append(self._encode_masks(m[None])[0])

        if not rles:
            return Prediction(np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int), masks_rle=[])
        return Prediction(
            boxes_xyxy=np.asarray(boxes, np.float32),
            scores=np.asarray(scores, np.float32),
            category_ids=np.asarray(cats, np.int64),
            masks_rle=rles,
        )
