"""Registro de wrappers — resolve chave do catálogo -> classe de wrapper.

`build(key)` instancia o wrapper SEM baixar pesos (chame `.load()` depois). O
import deste módulo não importa transformers/torch/ultralytics: cada wrapper faz
seus imports pesados preguiçosamente dentro de `load()`. Isso permite listar e
instanciar o registro em ambientes sem GPU/pesos (testes unitários).
"""
from __future__ import annotations

import importlib
from typing import Dict, List, Tuple, Type

from .base import BaseOVModel

# chave -> (módulo do wrapper, nome da classe, source default)
# NÃO importamos as classes aqui para manter o módulo leve; resolvidas sob demanda.
_SPECS: Dict[str, Tuple[str, str, str]] = {
    "sam3": ("visionmodels.models.sam3", "Sam3Model", "facebook/sam3"),
    "owlv2_base": ("visionmodels.models.owlv2", "Owlv2Model", "google/owlv2-base-patch16-ensemble"),
    "owlv2_large": ("visionmodels.models.owlv2", "Owlv2Model", "google/owlv2-large-patch14-ensemble"),
    "grounding_dino_base": ("visionmodels.models.grounding_dino", "GroundingDinoModel", "IDEA-Research/grounding-dino-base"),
    "omdet_turbo": ("visionmodels.models.omdet_turbo", "OmDetTurboModel", "omlab/omdet-turbo-swin-tiny-hf"),
    "yolo_world_l": ("visionmodels.models.ultralytics_ov", "UltralyticsOVModel", "yolov8l-worldv2.pt"),
    "yolo_world_s": ("visionmodels.models.ultralytics_ov", "UltralyticsOVModel", "yolov8s-worldv2.pt"),
    "yoloe_l": ("visionmodels.models.ultralytics_ov", "UltralyticsOVModel", "yoloe-11l-seg.pt"),
    "yoloe_s": ("visionmodels.models.ultralytics_ov", "UltralyticsOVModel", "yoloe-11s-seg.pt"),
    "mm_grounding_dino": ("visionmodels.models.mm_grounding_dino", "MMGroundingDinoModel", "openmmlab-community/mm_grounding_dino_large_all"),
    "grounded_sam2": ("visionmodels.models.grounded_sam2", "GroundedSam2Model", "facebook/sam2.1-hiera-large"),
    "ape": ("visionmodels.models.ape", "ApeModel", "shenyunhang/APE"),
}


def available() -> List[str]:
    """Chaves de modelo registradas (ordem estável do catálogo)."""
    return list(_SPECS.keys())


def get_spec(key: str) -> Tuple[str, str, str]:
    if key not in _SPECS:
        raise KeyError(f"modelo desconhecido: {key!r}. Disponíveis: {available()}")
    return _SPECS[key]


def resolve_class(key: str) -> Type[BaseOVModel]:
    """Importa e devolve a classe do wrapper (pode importar transformers)."""
    module_path, class_name, _ = get_spec(key)
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    if not issubclass(cls, BaseOVModel):
        raise TypeError(f"{class_name} não é um BaseOVModel")
    return cls


def build(key: str, device: str = "cuda", dtype: str = "float16", **kwargs) -> BaseOVModel:
    """Instancia o wrapper (NÃO baixa pesos; chame `.load()` em seguida)."""
    cls = resolve_class(key)
    _, _, source = get_spec(key)
    model = cls(source=source, device=device, dtype=dtype, **kwargs)
    model.key = key
    return model
