"""Contrato unificado de predição para todos os modelos OVOD/OVIS.

`Prediction` é o formato cru comum devolvido por todo wrapper: caixas em
`xyxy` (coordenadas absolutas de pixel na grade da imagem de entrada), scores
contínuos e `category_ids` (índice do prompt consultado). Segmentadores anexam
`masks_rle` (RLE COCO); a caixa derivada da máscara (`boxes_from_mask_xyxy`)
permite a comparação 1:1 segmentador↔detector exigida pela decisão v3.

`BaseOVModel` define o ciclo de vida: `load()` (baixa pesos para HF_HOME sob
demanda — NUNCA na importação), `encode_text()` (separável para medir latência
de texto fria vs. quente) e `predict()`. Nenhum peso é tocado ao instanciar,
para que o `registry` carregue em ambientes sem GPU/pesos (testes unitários).
"""
from __future__ import annotations

import contextlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..eval.mask_to_bbox import mask_to_bbox


# --------------------------------------------------------------------------
# Utilidades de precisão/dispositivo compartilhadas pelos wrappers
# (torch é passado como argumento — base.py NUNCA importa torch no topo).
# --------------------------------------------------------------------------
def resolve_dtype(torch, device: str):
    """BF16 nativo em CUDA com suporte (Blackwell/Ampere+); senão float32.

    Preserva 100% de compatibilidade com V100 sm_70 (sem BF16) e CPU.
    """
    if str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


@contextlib.contextmanager
def forward_context(torch, device: str, dtype):
    """`inference_mode()` + `autocast("cuda", dtype)` quando em CUDA."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if str(device).startswith("cuda") and dtype is not None and dtype != torch.float32:
            stack.enter_context(torch.amp.autocast("cuda", dtype=dtype))
        yield


def to_numpy(x):
    """Tensor/qualquer -> np.ndarray, com cast seguro de bf16/fp16 -> fp32.

    numpy NÃO suporta bfloat16: floats são promovidos a float32; bool/uint8
    (máscaras) e inteiros são preservados como estão.
    """
    if hasattr(x, "detach"):
        t = x.detach().cpu()
        if hasattr(t, "is_floating_point") and t.is_floating_point():
            t = t.float()  # bf16/fp16 -> fp32
        return t.numpy()
    return np.asarray(x)


def mask_to_rle(mask) -> dict:
    """Máscara bool/uint8 HxW -> RLE COCO com `counts` str (JSON-serializável)."""
    from pycocotools import mask as mask_utils

    m = np.asfortranarray(np.asarray(mask).astype(np.uint8))
    rle = mask_utils.encode(m)
    if isinstance(rle.get("counts"), bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    rle["size"] = [int(v) for v in rle["size"]]
    return rle


def xywh_to_xyxy(box: Sequence[float]) -> np.ndarray:
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_xywh(box: Sequence[float]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([x0, y0, x1 - x0, y1 - y0], dtype=np.float32)


@dataclass
class Prediction:
    """Saída crua unificada de um modelo para UMA imagem.

    boxes_xyxy   : (N, 4) float32 — caixas absolutas (x0, y0, x1, y1).
    scores       : (N,)   float32 — confiança contínua nativa.
    category_ids : (N,)   int     — índice 0-based do prompt consultado.
    masks_rle    : lista de N RLE COCO (`{"size": [h, w], "counts": str}`) ou None.
    """

    boxes_xyxy: np.ndarray
    scores: np.ndarray
    category_ids: np.ndarray
    masks_rle: Optional[List[dict]] = None
    image_id: Optional[object] = None
    meta: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes_xyxy = np.asarray(self.boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.category_ids = np.asarray(self.category_ids, dtype=np.int64).reshape(-1)
        n = len(self.scores)
        if self.boxes_xyxy.shape[0] != n or self.category_ids.shape[0] != n:
            raise ValueError(
                f"tamanhos inconsistentes: boxes={self.boxes_xyxy.shape[0]} "
                f"scores={n} cats={self.category_ids.shape[0]}"
            )
        if self.masks_rle is not None and len(self.masks_rle) != n:
            raise ValueError(f"masks_rle tem {len(self.masks_rle)} != {n} predições")

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    @property
    def has_masks(self) -> bool:
        return self.masks_rle is not None

    def decoded_masks(self) -> List[np.ndarray]:
        """Decodifica masks_rle -> lista de máscaras bool HxW (lazy pycocotools)."""
        if self.masks_rle is None:
            return []
        from pycocotools import mask as mask_utils

        out = []
        for rle in self.masks_rle:
            r = dict(rle)
            if isinstance(r.get("counts"), str):
                r = {"size": r["size"], "counts": r["counts"].encode("ascii")}
            out.append(mask_utils.decode(r).astype(bool))
        return out

    @property
    def boxes_from_mask_xyxy(self) -> np.ndarray:
        """Caixa mínima (tight) derivada de cada máscara, em xyxy.

        Para predições sem máscara cai de volta na `boxes_xyxy`. Máscara vazia
        vira caixa degenerada (0,0,0,0).
        """
        if self.masks_rle is None:
            return self.boxes_xyxy.copy()
        boxes = []
        for m in self.decoded_masks():
            bb = mask_to_bbox(m)  # (x, y, w, h) COCO ou None
            boxes.append(xywh_to_xyxy(bb) if bb is not None else np.zeros(4, np.float32))
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    def topk(self, k: int, conf_threshold: float = 0.0) -> "Prediction":
        """Filtra por score >= threshold e mantém os k maiores (cache cru)."""
        keep = np.where(self.scores >= conf_threshold)[0]
        if keep.size > k:
            order = np.argsort(-self.scores[keep])[:k]
            keep = keep[order]
        else:
            keep = keep[np.argsort(-self.scores[keep])]
        rle = [self.masks_rle[i] for i in keep] if self.masks_rle is not None else None
        return Prediction(
            boxes_xyxy=self.boxes_xyxy[keep],
            scores=self.scores[keep],
            category_ids=self.category_ids[keep],
            masks_rle=rle,
            image_id=self.image_id,
            meta=dict(self.meta),
        )


@dataclass
class LatencyRecord:
    """Latências separadas para distinguir custo fixo de texto do custo por imagem."""

    text_encode_s: float = 0.0   # codificar o vocabulário (uma vez / "frio")
    cold_s: float = 0.0          # 1ª inferência (inclui alloc/compile)
    warm_s: float = 0.0          # inferência em regime (média)
    n_warm: int = 0


class BaseOVModel(ABC):
    """Interface comum. Pesos só são tocados em `load()` (sob demanda)."""

    #: chave no catálogo configs/models.yaml
    key: str = ""
    #: id do repositório HF (ou nome do peso ultralytics)
    source: str = ""
    #: True se o modelo produz máscaras
    produces_masks: bool = False

    def __init__(self, source: Optional[str] = None, device: str = "cuda", dtype: str = "float16"):
        if source is not None:
            self.source = source
        self.device = device
        self.dtype = dtype
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Carrega processador + pesos (HF_HOME). Idempotente."""

    def encode_text(self, prompts: Sequence[str]):
        """Pré-codifica o vocabulário quando o modelo suporta cache de texto.

        Default: no-op (o modelo recodifica texto a cada forward). Wrappers que
        separam o encoder de texto (OWLv2, YOLO-World) sobrescrevem.
        """
        return None

    @abstractmethod
    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        """Roda inferência em UMA imagem RGB uint8 para a lista `prompts`."""

    # -- utilidades de medição compartilhadas -------------------------------
    def measure_latency(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        warmup: int = 1,
        repeats: int = 3,
    ) -> LatencyRecord:
        """Mede latência de texto (fria) + inferência fria vs. quente."""
        rec = LatencyRecord()
        t0 = time.perf_counter()
        self.encode_text(prompts)
        rec.text_encode_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.predict(image_rgb, prompts)
        rec.cold_s = time.perf_counter() - t0

        for _ in range(max(0, warmup)):
            self.predict(image_rgb, prompts)
        warm = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            self.predict(image_rgb, prompts)
            warm.append(time.perf_counter() - t0)
        rec.warm_s = float(np.mean(warm))
        rec.n_warm = len(warm)
        return rec
