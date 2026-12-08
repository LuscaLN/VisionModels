"""Loaders unificados dos datasets (todos sobre as 5k imagens de val2017).

`ImageSample` carrega GT em formato pronto para o harness de métricas: caixas
xyxy, máscaras RLE (opcional), category_ids e — para o protocolo federado LVIS —
o conjunto de consultas da imagem (`pos ∪ neg`). A amostragem com `--max-images`
é estratificada e determinística (hash de `image_id`), sem depender de I/O.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from ..utils.seeding import MASTER_SEED, derive_seed

SUPPORTED = ("coco_val2017", "lvis_minival_federated", "occluded_coco", "separated_coco")


@dataclass
class ImageSample:
    image_id: int
    path: str
    width: int
    height: int
    gt_boxes_xyxy: np.ndarray          # (G, 4) float32
    gt_category_ids: np.ndarray        # (G,) int
    gt_masks_rle: Optional[List[dict]]  # len G, RLE COCO (counts str) ou None
    pos_category_ids: Set[int] = field(default_factory=set)
    neg_category_ids: Set[int] = field(default_factory=set)
    id_to_name: Dict[int, str] = field(default_factory=dict)

    @property
    def query_category_ids(self) -> List[int]:
        """Conjunto de consultas da imagem (federado = pos ∪ neg)."""
        q = set(self.pos_category_ids) | set(self.neg_category_ids)
        return sorted(q) if q else sorted(self.id_to_name.keys())


@dataclass
class DatasetBundle:
    name: str
    samples: List[ImageSample]
    id_to_name: Dict[int, str]
    has_masks: bool
    federated: bool = False
    freq_by_cat: Optional[Dict[int, str]] = None  # LVIS: cat -> 'r'|'c'|'f'

    def __len__(self) -> int:
        return len(self.samples)


# --------------------------------------------------------------------------
# Conversões de anotação
# --------------------------------------------------------------------------
def _bbox_xywh_to_xyxy(b: Sequence[float]) -> List[float]:
    x, y, w, h = b
    return [x, y, x + w, y + h]


def _seg_to_rle(seg, h: int, w: int) -> Optional[dict]:
    """Segmentation COCO (poly/rle) -> RLE com counts em str. None se vazio."""
    if seg is None:
        return None
    from pycocotools import mask as mask_utils

    if isinstance(seg, list):  # polígono(s)
        if len(seg) == 0:
            return None
        rles = mask_utils.frPyObjects(seg, h, w)
        rle = mask_utils.merge(rles)
    elif isinstance(seg, dict) and "counts" in seg:
        counts = seg["counts"]
        if isinstance(counts, list):  # RLE descompactado
            rle = mask_utils.frPyObjects(seg, h, w)
        else:
            rle = {"size": seg["size"], "counts": counts}
    else:
        return None
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": list(rle["size"]), "counts": counts}


# --------------------------------------------------------------------------
# COCO-instances (val2017 / occluded / separated)
# --------------------------------------------------------------------------
def _load_coco_instances(
    json_path: Path, images_dir: Path, want_masks: bool, exhaustive: bool
) -> DatasetBundle:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {int(c["id"]): c["name"] for c in data["categories"]}
    all_cats = set(id_to_name.keys())
    img_meta = {int(im["id"]): im for im in data["images"]}

    anns_by_img: Dict[int, list] = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    samples: List[ImageSample] = []
    for iid, meta in img_meta.items():
        anns = anns_by_img.get(iid, [])
        boxes, cats, rles = [], [], []
        h = int(meta.get("height", 0))
        w = int(meta.get("width", 0))
        for a in anns:
            boxes.append(_bbox_xywh_to_xyxy(a["bbox"]))
            cats.append(int(a["category_id"]))
            if want_masks:
                rles.append(_seg_to_rle(a.get("segmentation"), h, w))
        present = set(cats)
        file_name = meta.get("file_name", f"{iid:012d}.jpg")
        samples.append(ImageSample(
            image_id=iid,
            path=str(images_dir / file_name),
            width=w,
            height=h,
            gt_boxes_xyxy=np.asarray(boxes, np.float32).reshape(-1, 4),
            gt_category_ids=np.asarray(cats, np.int64),
            gt_masks_rle=(rles if want_masks else None),
            pos_category_ids=present,
            # COCO é exaustivamente anotado: todas as 80 categorias são avaliadas.
            neg_category_ids=(all_cats - present) if exhaustive else set(),
            id_to_name=id_to_name,
        ))
    return DatasetBundle(json_path.stem, samples, id_to_name, has_masks=want_masks, federated=not exhaustive)


# --------------------------------------------------------------------------
# LVIS federado
# --------------------------------------------------------------------------
def _load_lvis_federated(json_path: Path, images_dir: Path, want_masks: bool) -> DatasetBundle:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    id_to_name = {int(c["id"]): (c.get("name") or str(c["id"])) for c in data["categories"]}
    freq_by_cat = {int(c["id"]): c.get("frequency", "f") for c in data["categories"]}
    img_meta = {int(im["id"]): im for im in data["images"]}

    anns_by_img: Dict[int, list] = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[int(a["image_id"])].append(a)

    samples: List[ImageSample] = []
    for iid, meta in img_meta.items():
        anns = anns_by_img.get(iid, [])
        boxes, cats, rles = [], [], []
        h = int(meta.get("height", 0))
        w = int(meta.get("width", 0))
        for a in anns:
            boxes.append(_bbox_xywh_to_xyxy(a["bbox"]))
            cats.append(int(a["category_id"]))
            if want_masks:
                rles.append(_seg_to_rle(a.get("segmentation"), h, w))
        present = set(cats)
        neg = set(int(c) for c in meta.get("neg_category_ids", []))
        # LVIS: só avalia categorias verificadas (presentes U negativas amostradas).
        file_name = meta.get("coco_url", "").split("/")[-1] or meta.get("file_name", f"{iid:012d}.jpg")
        samples.append(ImageSample(
            image_id=iid,
            path=str(images_dir / file_name),
            width=w,
            height=h,
            gt_boxes_xyxy=np.asarray(boxes, np.float32).reshape(-1, 4),
            gt_category_ids=np.asarray(cats, np.int64),
            gt_masks_rle=(rles if want_masks else None),
            pos_category_ids=present,
            neg_category_ids=neg,
            id_to_name=id_to_name,
        ))
    return DatasetBundle(json_path.stem, samples, id_to_name, has_masks=want_masks,
                         federated=True, freq_by_cat=freq_by_cat)


# --------------------------------------------------------------------------
# Amostragem estratificada determinística
# --------------------------------------------------------------------------
def _stratum(s: ImageSample) -> str:
    """Estrato grosseiro por contagem de objetos (balanceia densidade de cena)."""
    n = len(s.gt_category_ids)
    if n == 0:
        return "empty"
    if n <= 2:
        return "sparse"
    if n <= 6:
        return "medium"
    return "dense"


def _stratified_sample(samples: List[ImageSample], max_images: int, seed: int) -> List[ImageSample]:
    if max_images is None or max_images >= len(samples):
        return sorted(samples, key=lambda s: s.image_id)
    groups: Dict[str, list] = defaultdict(list)
    for s in samples:
        groups[_stratum(s)].append(s)
    # ordena cada estrato por hash determinístico (image_id, seed)
    for g in groups.values():
        g.sort(key=lambda s: derive_seed(s.image_id, "sampling", seed))
    # alocação proporcional + round-robin para completar exatamente max_images
    total = len(samples)
    chosen: List[ImageSample] = []
    order = sorted(groups.keys())
    quota = {k: int(round(max_images * len(groups[k]) / total)) for k in order}
    for k in order:
        chosen.extend(groups[k][: quota[k]])
    # ajusta para o tamanho exato (determinístico)
    pool = []
    for k in order:
        pool.extend(groups[k][quota[k]:])
    pool.sort(key=lambda s: derive_seed(s.image_id, "sampling_fill", seed))
    i = 0
    while len(chosen) < max_images and i < len(pool):
        chosen.append(pool[i]); i += 1
    chosen = chosen[:max_images]
    return sorted(chosen, key=lambda s: s.image_id)


# --------------------------------------------------------------------------
# API pública
# --------------------------------------------------------------------------
def load_dataset(
    name: str,
    data_root: str | Path = "data",
    max_images: Optional[int] = None,
    want_masks: bool = True,
    seed: int = MASTER_SEED,
    json_path: Optional[str | Path] = None,
    images_dir: Optional[str | Path] = None,
) -> DatasetBundle:
    """Carrega um dataset suportado com amostragem estratificada determinística."""
    if name not in SUPPORTED:
        raise ValueError(f"dataset desconhecido: {name!r}. Suportados: {SUPPORTED}")
    root = Path(data_root)
    imgs = Path(images_dir) if images_dir else root / "coco" / "val2017"

    if name == "coco_val2017":
        jp = Path(json_path) if json_path else root / "coco" / "annotations" / "instances_val2017.json"
        bundle = _load_coco_instances(jp, imgs, want_masks, exhaustive=True)
    elif name == "lvis_minival_federated":
        jp = Path(json_path) if json_path else root / "lvis" / "lvis_v1_minival_val2017.json"
        bundle = _load_lvis_federated(jp, imgs, want_masks)
    elif name == "occluded_coco":
        jp = Path(json_path) if json_path else root / "trilayer" / "occluded_coco.json"
        bundle = _load_coco_instances(jp, imgs, want_masks, exhaustive=False)
    else:  # separated_coco
        jp = Path(json_path) if json_path else root / "trilayer" / "separated_coco.json"
        bundle = _load_coco_instances(jp, imgs, want_masks, exhaustive=False)

    bundle.name = name
    bundle.samples = _stratified_sample(bundle.samples, max_images, seed)
    return bundle
