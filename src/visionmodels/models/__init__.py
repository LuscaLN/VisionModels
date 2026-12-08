"""Adaptadores unificados dos modelos OVOD/OVIS do catálogo (configs/models.yaml).

Cada adaptador expõe uma interface comum: carregar pesos de HF_HOME (sob demanda,
NUNCA na importação), aceitar prompts de texto (e exemplar quando aplicável) e
devolver `Prediction` cru (conf >= 0.01) para cache e recomputo sem GPU.

O `registry` é leve: importar este pacote NÃO importa transformers/torch; os
imports pesados ficam dentro de `BaseOVModel.load()`.
"""
from .base import BaseOVModel, LatencyRecord, Prediction, xywh_to_xyxy, xyxy_to_xywh
from .registry import available, build, get_spec, resolve_class

__all__ = [
    "BaseOVModel",
    "Prediction",
    "LatencyRecord",
    "xywh_to_xyxy",
    "xyxy_to_xywh",
    "available",
    "build",
    "get_spec",
    "resolve_class",
]
