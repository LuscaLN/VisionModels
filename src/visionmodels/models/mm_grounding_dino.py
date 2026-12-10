"""MM-Grounding-DINO — port nativo do `transformers` (PyTorch puro, zero mmcv/mmdet).

`openmmlab-community/mm_grounding_dino_{base,large}_all` expõe
`MMGroundingDinoForObjectDetection` via `AutoModelForZeroShotObjectDetection` e o
mesmo `GroundingDinoProcessor`. Logo, herdamos 100% do pipeline validado em
`grounding_dino.py` (commit 98fff48): `text=[labels]` (uma classe por item, API
transformers 5.x), `text_threshold=max(0.25, conf_threshold)`, chunking de
vocabulário e reconstrução dos `category_ids` globais.

Nada de compilação de ops custom em sm_100: o deformable attention do port HF é
PyTorch puro.
"""
from __future__ import annotations

from .grounding_dino import GroundingDinoModel

MM_GDINO_LARGE = "openmmlab-community/mm_grounding_dino_large_all"
MM_GDINO_BASE = "openmmlab-community/mm_grounding_dino_base_all"


class MMGroundingDinoModel(GroundingDinoModel):
    """Mesmo contrato do G-DINO; só muda o checkpoint (default: large_all)."""

    produces_masks = False
    source = MM_GDINO_LARGE
