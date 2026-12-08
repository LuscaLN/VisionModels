"""OWLv2 (base/large ensemble) — detector OVOD multi-classe por imagem.

API idêntica à validada no smoke (`Owlv2Processor` + `Owlv2ForObjectDetection`).
O encoder de texto é separável: `encode_text()` codifica o vocabulário uma vez
(latência "fria" de texto) e o resultado é reaproveitado entre imagens.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction


class Owlv2Model(BaseOVModel):
    produces_masks = False

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self._torch = torch
        self.processor = Owlv2Processor.from_pretrained(self.source)
        model = Owlv2ForObjectDetection.from_pretrained(self.source)
        self.model = model.to(self.device).eval()
        self._loaded = True

    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        from PIL import Image

        torch = self._torch
        img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        inputs = self.processor(text=[list(prompts)], images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        target = torch.tensor([[img.height, img.width]], device=self.device)
        post = self.processor.post_process_object_detection(
            outputs, target_sizes=target, threshold=conf_threshold
        )[0]
        boxes = post["boxes"].detach().cpu().numpy()          # xyxy absolutos
        scores = post["scores"].detach().cpu().numpy()
        labels = post["labels"].detach().cpu().numpy()        # índice do prompt
        return Prediction(boxes_xyxy=boxes, scores=scores, category_ids=labels)
