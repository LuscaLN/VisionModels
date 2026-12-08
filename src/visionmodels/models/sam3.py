"""SAM 3 (facebook/sam3) — segmentação por conceito (OVOD+OVIS).

Repo gated: exige `token=` (HF_TOKEN exportado de .env, como no smoke). SAM 3 é
*per-concept*: sem otimização roda um forward por prompt (~milhares por imagem).

Otimizações da Fase 2 (ganho 5–10× na B200):
  - BF16 nativo quando CUDA+bf16 (`resolve_dtype`); float32 em V100 sm_70/CPU.
  - `inference_mode()` + `autocast("cuda", bf16)` no forward (`forward_context`).
  - reuso do vision encoder 1× por imagem (`get_vision_features` + `vision_embeds`
    se a assinatura do forward aceitar) — com fallback para batching de conceitos
    (`concept_batch_size`), e deste para 1-por-1 (API validada no smoke).
"""
from __future__ import annotations

import inspect
import os
from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, forward_context, resolve_dtype, to_numpy


def _hf_token() -> Optional[str]:
    return os.environ.get("HF_TOKEN") or None


def _to_numpy(x):
    """Cast seguro p/ numpy (bf16/fp16 -> fp32; bool/uint8 preservados)."""
    return to_numpy(x)


class Sam3Model(BaseOVModel):
    produces_masks = True
    concept_batch_size = 8

    def load(self) -> None:
        if self._loaded:
            return
        import torch

        self._torch = torch
        self._dtype = resolve_dtype(torch, self.device)
        tok = _hf_token()
        attempts = []
        try:
            from transformers import Sam3Model as _HFSam3
            from transformers import Sam3Processor

            self.processor = Sam3Processor.from_pretrained(self.source, token=tok)
            model = _HFSam3.from_pretrained(self.source, token=tok, dtype=self._dtype)
            self.model = model.to(self.device).eval()
            self._post_load()
            self._loaded = True
            return
        except Exception as e:  # pragma: no cover - depende da versão instalada
            attempts.append(f"Sam3Model/Sam3Processor: {e}")
        try:
            from transformers import AutoModel, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                self.source, token=tok, trust_remote_code=True
            )
            model = AutoModel.from_pretrained(
                self.source, token=tok, trust_remote_code=True, dtype=self._dtype
            )
            self.model = model.to(self.device).eval()
            self._post_load()
            self._loaded = True
            return
        except Exception as e:  # pragma: no cover
            attempts.append(f"AutoModel/AutoProcessor: {e}")
        raise RuntimeError("SAM 3 indisponível. Tentativas: " + " | ".join(attempts)[:500])

    def _post_load(self) -> None:
        """Detecta se dá para reusar o vision encoder entre conceitos."""
        try:
            params = set(inspect.signature(self.model.forward).parameters)
        except (TypeError, ValueError):  # pragma: no cover
            params = set()
        self._can_reuse_vision = hasattr(self.model, "get_vision_features") and "vision_embeds" in params

    # -- caminhos de forward ------------------------------------------------
    def _forward_batch(self, img, concepts: Sequence[str], conf_threshold: float):
        """Um forward para 1..N conceitos; devolve lista de resultados alinhada."""
        torch = self._torch
        if len(concepts) == 1:  # API validada no smoke (imagem única)
            inputs = self.processor(images=img, text=[concepts[0]], return_tensors="pt").to(self.device)
            sizes = [(img.height, img.width)]
        else:
            inputs = self.processor(
                images=[img] * len(concepts), text=list(concepts), return_tensors="pt"
            ).to(self.device)
            sizes = [(img.height, img.width)] * len(concepts)
        with forward_context(torch, self.device, self._dtype):
            outputs = self.model(**inputs)
        return self.processor.post_process_instance_segmentation(
            outputs, threshold=conf_threshold, target_sizes=sizes
        )

    def _run_with_vision_reuse(self, img, concepts: Sequence[str], conf_threshold: float):
        """Codifica a imagem 1× e reusa `vision_embeds` entre lotes de conceitos."""
        torch = self._torch
        img_inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        with forward_context(torch, self.device, self._dtype):
            vision_embeds = self.model.get_vision_features(pixel_values=img_inputs["pixel_values"])
        out = []
        bs = max(1, self.concept_batch_size)
        for i in range(0, len(concepts), bs):
            batch = concepts[i : i + bs]
            txt = self.processor(text=list(batch), return_tensors="pt").to(self.device)
            ve = vision_embeds
            if getattr(ve, "shape", [None])[0] == 1 and len(batch) > 1:
                ve = ve.expand(len(batch), *ve.shape[1:])
            with forward_context(torch, self.device, self._dtype):
                outputs = self.model(vision_embeds=ve, **txt)
            sizes = [(img.height, img.width)] * len(batch)
            out.extend(self.processor.post_process_instance_segmentation(
                outputs, threshold=conf_threshold, target_sizes=sizes))
        return out

    def _run_batched(self, img, concepts: Sequence[str], conf_threshold: float):
        bs = max(1, self.concept_batch_size) if str(self.device).startswith("cuda") else 1
        out = []
        for i in range(0, len(concepts), bs):
            batch = concepts[i : i + bs]
            try:
                out.extend(self._forward_batch(img, batch, conf_threshold))
            except Exception:  # pragma: no cover - fallback seguro 1-por-1
                for c in batch:
                    out.extend(self._forward_batch(img, [c], conf_threshold))
        return out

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

        img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        concepts = list(prompts)

        res_list = None
        if getattr(self, "_can_reuse_vision", False) and str(self.device).startswith("cuda"):
            try:
                res_list = self._run_with_vision_reuse(img, concepts, conf_threshold)
            except Exception:  # pragma: no cover - desativa e cai p/ batching
                self._can_reuse_vision = False
                res_list = None
        if res_list is None:
            res_list = self._run_batched(img, concepts, conf_threshold)

        boxes, scores, cats, rles = [], [], [], []
        for cat_id, res in enumerate(res_list):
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
