"""Grounded-SAM 2 — pipeline detector (MM-G-DINO) -> SAM 2 (prompt de caixa).

Tudo PyTorch puro via `transformers` (sem instalar o repo externo do SAM 2 nem
compilar ops em sm_100):
  1. `MMGroundingDinoModel` gera caixas + scores + category_ids (fallback:
     `GroundingDinoModel` base se o checkpoint MM não carregar);
  2. `Sam2Model`/`Sam2Processor` (`facebook/sam2.1-hiera-large`) recebem as caixas
     como `input_boxes` e devolvem 1 máscara por caixa (`multimask_output=False`).

A `Prediction` resultante carrega as caixas NATIVAS do detector em `boxes_xyxy`
e as máscaras em `masks_rle`; `Prediction.boxes_from_mask_xyxy` deriva a caixa
tight da máscara — permitindo comparar `box_pred` vs `box_from_mask` 1:1.
O score é o do detector (SAM 2 não re-pontua); o IoU previsto pelo SAM 2 vai em
`meta["sam_iou"]` para análise.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, forward_context, mask_to_rle, resolve_dtype, to_numpy
from .mm_grounding_dino import MM_GDINO_LARGE

SAM2_DEFAULT = "facebook/sam2.1-hiera-large"
GDINO_FALLBACK = "IDEA-Research/grounding-dino-base"


class GroundedSam2Model(BaseOVModel):
    produces_masks = True
    source = SAM2_DEFAULT
    #: teto de caixas enviadas ao SAM 2 por imagem (ordenadas por score)
    max_boxes = 300
    #: caixas por forward do decoder do SAM 2 (limita VRAM)
    sam_box_batch = 64

    def __init__(
        self,
        source: Optional[str] = None,
        device: str = "cuda",
        dtype: str = "float16",
        detector_source: str = MM_GDINO_LARGE,
        detector_fallback: Optional[str] = GDINO_FALLBACK,
    ):
        super().__init__(source=source, device=device, dtype=dtype)
        self.detector_source = detector_source
        self.detector_fallback = detector_fallback
        self.detector: Optional[BaseOVModel] = None
        self.detector_used: Optional[str] = None

    # ------------------------------------------------------------------ load
    def _load_detector(self) -> None:
        from .grounding_dino import GroundingDinoModel
        from .mm_grounding_dino import MMGroundingDinoModel

        errors = []
        try:
            det = MMGroundingDinoModel(source=self.detector_source, device=self.device, dtype=self.dtype)
            det.load()
            self.detector, self.detector_used = det, self.detector_source
            return
        except Exception as e:
            errors.append(f"{self.detector_source}: {e}")
        if self.detector_fallback:
            try:
                det = GroundingDinoModel(source=self.detector_fallback, device=self.device, dtype=self.dtype)
                det.load()
                self.detector, self.detector_used = det, self.detector_fallback
                return
            except Exception as e:
                errors.append(f"{self.detector_fallback}: {e}")
        raise RuntimeError("Grounded-SAM2: nenhum detector carregou. " + " | ".join(errors)[:600])

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import Sam2Model, Sam2Processor

        self._torch = torch
        self._dtype = resolve_dtype(torch, self.device)
        if self.detector is None:
            self._load_detector()
        self.sam_processor = Sam2Processor.from_pretrained(self.source)
        self.sam_model = Sam2Model.from_pretrained(self.source).to(self.device).eval()
        self._loaded = True

    # --------------------------------------------------------------- segment
    def _segment(self, img, boxes: np.ndarray):
        """Caixas (N,4) xyxy -> (máscaras bool (N,H,W), iou (N,))."""
        torch = self._torch
        masks_out: List[np.ndarray] = []
        ious_out: List[np.ndarray] = []
        embeds, reuse = None, hasattr(self.sam_model, "get_image_embeddings")  # encoder 1x/imagem
        for i in range(0, len(boxes), self.sam_box_batch):
            chunk = boxes[i : i + self.sam_box_batch]
            inputs = self.sam_processor(
                images=img,
                input_boxes=[[[float(v) for v in b] for b in chunk]],
                return_tensors="pt",
            ).to(self.device)
            with forward_context(torch, self.device, self._dtype):
                if reuse and embeds is None:
                    try:
                        embeds = self.sam_model.get_image_embeddings(inputs["pixel_values"])
                    except Exception:  # pragma: no cover - API divergente: sem reuso
                        reuse = False
                if reuse and embeds is not None:
                    fwd = {k: v for k, v in inputs.items() if k not in ("pixel_values", "original_sizes", "reshaped_input_sizes")}
                    out = self.sam_model(**fwd, image_embeddings=embeds, multimask_output=False)
                else:
                    fwd = {k: v for k, v in inputs.items() if k not in ("original_sizes", "reshaped_input_sizes")}
                    out = self.sam_model(**fwd, multimask_output=False)
            pm = out.pred_masks.detach().float().cpu()
            masks = self.sam_processor.post_process_masks(pm, inputs["original_sizes"].cpu())[0]
            m = to_numpy(masks)
            # (n_boxes, 1, H, W) -> (n_boxes, H, W)
            if m.ndim == 4:
                m = m[:, 0]
            masks_out.append(m.astype(bool))
            iou = getattr(out, "iou_scores", None)
            if iou is not None:
                ious_out.append(to_numpy(iou).reshape(len(chunk), -1)[:, 0])
            else:
                ious_out.append(np.full(len(chunk), np.nan, np.float32))
        return np.concatenate(masks_out, 0), np.concatenate(ious_out, 0).astype(np.float32)

    # --------------------------------------------------------------- predict
    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        from PIL import Image

        det = self.detector.predict(image_rgb, prompts, conf_threshold=conf_threshold)
        meta = {"detector": self.detector_used, "segmenter": self.source}
        if len(det) == 0:
            return Prediction(
                np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int), masks_rle=[], meta=meta
            )
        if len(det) > self.max_boxes:
            det = det.topk(self.max_boxes)
            meta["capped_to"] = self.max_boxes

        img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        masks, ious = self._segment(img, det.boxes_xyxy)
        meta["sam_iou"] = ious.tolist()
        return Prediction(
            boxes_xyxy=det.boxes_xyxy,
            scores=det.scores,
            category_ids=det.category_ids,
            masks_rle=[mask_to_rle(m) for m in masks],
            meta=meta,
        )
