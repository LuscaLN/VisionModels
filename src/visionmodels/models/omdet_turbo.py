"""OmDet-Turbo (swin-tiny) — transformer OVOD tempo-real, pesos abertos.

Exposto como zero-shot object detection no `transformers`. Recebe a lista de
labels de texto por imagem e devolve caixas com o índice da classe consultada.
"""
from __future__ import annotations

import inspect
from typing import List, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, forward_context, resolve_dtype, to_numpy


class OmDetTurboModel(BaseOVModel):
    produces_masks = False

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._torch = torch
        self._dtype = resolve_dtype(torch, self.device)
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
        text_arg = [classes] if classes and isinstance(classes[0], str) else classes
        inputs = self.processor(images=img, text=text_arg, return_tensors="pt").to(self.device)
        with forward_context(torch, self.device, self._dtype):
            outputs = self.model(**inputs)
        target = torch.tensor([[img.height, img.width]], device=self.device)
        post_fn = self.processor.post_process_grounded_object_detection
        sig_params = inspect.signature(post_fn).parameters
        label_kwarg = "text_labels" if "text_labels" in sig_params else "classes"
        threshold_kwarg = "threshold" if "threshold" in sig_params else "score_threshold"
        post = post_fn(
            outputs,
            target_sizes=target,
            nms_threshold=0.5,
            **{label_kwarg: [classes], threshold_kwarg: conf_threshold},
        )[0]
        boxes = to_numpy(post["boxes"])
        scores = to_numpy(post["scores"])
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
