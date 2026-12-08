"""Grounding DINO base — OVOD em PyTorch puro (evita compilar ms_deform_attn em sm_100).

Usa `AutoModelForZeroShotObjectDetection` + `AutoProcessor`, como validado no
smoke. O caption do G-DINO tem limite de ~256 tokens BERT: quando o vocabulário
é grande, os prompts são divididos em *chunks* e os `category_ids` globais são
reconstruídos casando a frase devolvida com o prompt original.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, forward_context, resolve_dtype, to_numpy

# margem conservadora de tokens (BERT=512 no G-DINO base, mas o encoder de texto
# original foi treinado com captions curtos; chunking evita truncamento silencioso).
_MAX_PROMPTS_PER_CHUNK = 40


def _chunks(prompts: Sequence[str], size: int):
    for i in range(0, len(prompts), size):
        yield i, list(prompts[i : i + size])


class GroundingDinoModel(BaseOVModel):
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

    @staticmethod
    def _match_label(phrase: str, prompts: Sequence[str]) -> int:
        """Casa a frase devolvida (pode vir fragmentada) ao índice do prompt."""
        phrase = phrase.strip().lower()
        best, best_len = -1, -1
        for i, p in enumerate(prompts):
            pl = p.strip().lower()
            if (pl in phrase or phrase in pl) and len(pl) > best_len:
                best, best_len = i, len(pl)
        return best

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
        target = torch.tensor([[img.height, img.width]], device=self.device)

        boxes_all, scores_all, cats_all = [], [], []
        for base_idx, chunk in _chunks(prompts, _MAX_PROMPTS_PER_CHUNK):
            text = ". ".join(p.strip().lower() for p in chunk) + " ."
            inputs = self.processor(images=img, text=text, return_tensors="pt").to(self.device)
            with forward_context(torch, self.device, self._dtype):
                outputs = self.model(**inputs)
            post = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=conf_threshold,
                text_threshold=conf_threshold,
                target_sizes=target,
            )[0]
            boxes = to_numpy(post["boxes"])
            scores = to_numpy(post["scores"])
            phrases = post.get("text_labels", post.get("labels", []))
            for b, s, ph in zip(boxes, scores, phrases):
                local = self._match_label(str(ph), chunk)
                if local < 0:
                    continue
                boxes_all.append(b)
                scores_all.append(float(s))
                cats_all.append(base_idx + local)

        if not boxes_all:
            return Prediction(np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int))
        return Prediction(
            boxes_xyxy=np.asarray(boxes_all, np.float32),
            scores=np.asarray(scores_all, np.float32),
            category_ids=np.asarray(cats_all, np.int64),
        )
