"""OmDet-Turbo (swin-tiny) — transformer OVOD tempo-real, pesos abertos.

Exposto como zero-shot object detection no `transformers`. Recebe a lista de
labels de texto por imagem e devolve caixas com o índice da classe consultada.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import BaseOVModel, Prediction


class OmDetTurboModel(BaseOVModel):
    produces_masks = False

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(self.source)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self.source)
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
        classes = list(prompts)
        img = Image.fromarray(np.asarray(image_rgb, dtype=np.uint8))
        inputs = self.processor(images=img, text=classes, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        target = torch.tensor([[img.height, img.width]], device=self.device)
        post = self.processor.post_process_grounded_object_detection(
            outputs,
            classes=[classes],
            target_sizes=target,
            score_threshold=conf_threshold,
            nms_threshold=0.5,
        )[0]
        boxes = post["boxes"].detach().cpu().numpy()
        scores = post["scores"].detach().cpu().numpy()
        # 'classes'/'labels' vem como texto; mapeia de volta ao índice do prompt
        text_labels = post.get("classes", post.get("text_labels", post.get("labels")))
        index = {c.strip().lower(): i for i, c in enumerate(classes)}
        cats = []
        for t in text_labels:
            if isinstance(t, str):
                cats.append(index.get(t.strip().lower(), -1))
            else:
                cats.append(int(t))
        cats = np.asarray(cats, np.int64)
        keep = cats >= 0
        return Prediction(
            boxes_xyxy=boxes[keep],
            scores=scores[keep],
            category_ids=cats[keep],
        )
