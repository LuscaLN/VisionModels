"""Loaders de datasets do benchmark (COCO val2017, LVIS minival federado,
Occluded/Separated COCO). Todos compartilham as 5k imagens de val2017.

`ImageSample` é o registro por imagem consumido pelo runner; `load_dataset`
devolve um `DatasetBundle` com amostragem estratificada determinística.
"""
from .datasets import DatasetBundle, ImageSample, load_dataset

__all__ = ["DatasetBundle", "ImageSample", "load_dataset"]
