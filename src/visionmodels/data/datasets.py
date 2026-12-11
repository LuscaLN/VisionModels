"""Loaders unificados dos datasets (todos sobre as 5k imagens de val2017).

`ImageSample` carrega GT em formato pronto para o harness de métricas: caixas
xyxy, máscaras RLE (opcional), category_ids e — para o protocolo federado LVIS —
o conjunto de consultas da imagem (`pos ∪ neg`). A amostragem com `--max-images`
é estratificada e determinística (hash de `image_id`), sem depender de I/O.
"""
from __future__ import annotations

import json
import pickle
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
    # "ap" (GT exaustivo/federado) | "trilayer_recall" (GT parcial: só os objetos
    # oclusos/separados listados -> métrica primária = recall@IoU, não AP).
    eval_protocol: str = "ap"
    iou_eval: Optional[float] = None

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
# Tri-Layer (Occluded / Separated COCO, BMVC'22) — arquivos .pkl oficiais
# --------------------------------------------------------------------------
# Esquema real (inspecionado no Sauron em 2026-12-10): `list` de registros
#   [file_name: str, class_name: str, aux: int, bbox: list[4], rle: dict]
#   - file_name : '000000569059.jpg' (imagem de COCO val2017; image_id = int(stem))
#   - class_name: nome COCO ('person', 'car', ...) — NÃO há category_id no .pkl
#   - aux       : inteiro 0..50 sem semântica documentada (mantido só em meta)
#   - bbox      : occluded_coco = xywh ; separated_coco = xyxy (como no
#                 CocoOccludedSeparatedMetric do mmdet; verificado: 0 caixas
#                 xywh estouram a largura no occluded, 1760/3522 estourariam no
#                 separated se lidas como xywh)
#   - rle       : {'size': [h, w], 'counts': bytes} (máscara VISÍVEL da instância)
# occluded_coco: 5550 objetos / 2265 imgs / 79 classes;
# separated_coco: 3522 objetos / 1988 imgs / 77 classes.
TRILAYER_BBOX_FORMAT = {"occluded_coco": "xywh", "separated_coco": "xyxy"}
TRILAYER_IOU_EVAL = 0.75
TRILAYER_SCORE_THR = 0.3

# Tabela padrão das 80 classes COCO (id oficial -> nome), usada se
# instances_val2017.json não estiver disponível.
COCO80: Dict[int, str] = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train",
    8: "truck", 9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign",
    14: "parking meter", 15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe", 27: "backpack",
    28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
    36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass",
    47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza",
    60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote",
    76: "keyboard", 77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}


def coco_categories(coco_json: Optional[Path] = None) -> Dict[int, str]:
    """id->nome das 80 classes COCO: do instances_val2017.json se existir, senão COCO80."""
    if coco_json is not None and Path(coco_json).exists():
        with open(coco_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {int(c["id"]): c["name"] for c in data["categories"]}
    return dict(COCO80)


def _image_id_from_name(file_name: str) -> int:
    return int(Path(file_name).stem)


def _load_trilayer_pkl(
    pkl_path: Path,
    images_dir: Path,
    want_masks: bool,
    bbox_format: str,
    id_to_name: Dict[int, str],
) -> DatasetBundle:
    if bbox_format not in ("xywh", "xyxy"):
        raise ValueError(f"bbox_format inválido: {bbox_format!r}")
    with open(pkl_path, "rb") as f:
        records = pickle.load(f)
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"{pkl_path}: esperado list de registros, veio {type(records).__name__}")
    name_to_id = {n: i for i, n in id_to_name.items()}

    by_img: Dict[str, list] = defaultdict(list)
    for rec in records:
        if len(rec) < 5:
            raise ValueError(f"{pkl_path}: registro com {len(rec)} campos (esperado 5): {rec!r:.200}")
        by_img[str(rec[0])].append(rec)

    samples: List[ImageSample] = []
    for file_name, recs in by_img.items():
        boxes, cats, rles = [], [], []
        h = w = 0
        for rec in recs:
            _fn, cls_name, _aux, bbox, rle = rec[:5]
            if cls_name not in name_to_id:
                raise KeyError(f"{pkl_path}: classe {cls_name!r} fora do vocabulário COCO")
            size = rle.get("size") if isinstance(rle, dict) else None
            if size:
                h, w = int(size[0]), int(size[1])
            b = [float(v) for v in bbox]
            boxes.append(_bbox_xywh_to_xyxy(b) if bbox_format == "xywh" else b)
            cats.append(name_to_id[cls_name])
            if want_masks:
                rles.append(_seg_to_rle(rle, h, w))
        present = set(cats)
        samples.append(ImageSample(
            image_id=_image_id_from_name(file_name),
            path=str(images_dir / file_name),
            width=w,
            height=h,
            gt_boxes_xyxy=np.asarray(boxes, np.float32).reshape(-1, 4),
            gt_category_ids=np.asarray(cats, np.int64),
            gt_masks_rle=(rles if want_masks else None),
            pos_category_ids=present,
            neg_category_ids=set(),
            id_to_name=id_to_name,
        ))
    return DatasetBundle(
        pkl_path.stem, samples, id_to_name, has_masks=want_masks, federated=False,
        eval_protocol="trilayer_recall", iou_eval=TRILAYER_IOU_EVAL,
    )


def _resolve_trilayer(
    name: str,
    root: Path,
    imgs: Path,
    want_masks: bool,
    path: Optional[Path],
) -> DatasetBundle:
    """.pkl oficial (preferido) ou .json COCO-format (fallback)."""
    tri = root / "trilayer"
    if path is None:
        pkl, js = tri / f"{name}.pkl", tri / f"{name}.json"
        path = pkl if pkl.exists() else (js if js.exists() else pkl)
    if path.suffix == ".pkl":
        cats = coco_categories(root / "coco" / "annotations" / "instances_val2017.json")
        return _load_trilayer_pkl(path, imgs, want_masks, TRILAYER_BBOX_FORMAT[name], cats)
    bundle = _load_coco_instances(path, imgs, want_masks, exhaustive=False)
    # GT parcial também no fallback json: vocabulário COCO completo + recall@IoU.
    for s in bundle.samples:
        s.neg_category_ids = set()
    bundle.federated = False
    bundle.eval_protocol = "trilayer_recall"
    bundle.iou_eval = TRILAYER_IOU_EVAL
    return bundle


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
    json_path: Optional[str | Path] = None,  # caminho da anotação (.json ou .pkl p/ Tri-Layer)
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
    else:  # occluded_coco | separated_coco (.pkl oficial; fallback .json)
        bundle = _resolve_trilayer(name, root, imgs, want_masks, Path(json_path) if json_path else None)

    bundle.name = name
    bundle.samples = _stratified_sample(bundle.samples, max_images, seed)
    return bundle
