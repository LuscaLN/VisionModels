"""Cache cru de predições: `.jsonl.zst` (streaming) e Parquet (Zstandard).

Formato de linha (uma por imagem×modelo): dict JSON com `image_id`, `model`,
`boxes_xyxy`, `scores`, `category_ids` e `masks_rle` opcional (RLE COCO com
`counts` em str). Só predições `conf >= 0.01` e top-100/img são persistidas
(re-limiarizáveis sem GPU).

A leitura é SEMPRE *streaming* (gerador) — avaliação de máscaras percorre o
arquivo sem materializar tudo em RAM, mantendo o pico de disco/memória baixo no
Sauron (< 100 GB). zstandard é importado preguiçosamente.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

CACHE_CONF_THRESHOLD = 0.01
CACHE_TOPK = 100


def prediction_to_record(
    pred,
    image_id: Optional[object] = None,
    model: str = "",
    conf_threshold: float = CACHE_CONF_THRESHOLD,
    topk: int = CACHE_TOPK,
) -> Dict:
    """`Prediction` -> dict serializável (aplica threshold+topk do cache cru)."""
    p = pred.topk(topk, conf_threshold)
    rec = {
        "image_id": image_id if image_id is not None else p.image_id,
        "model": model,
        "boxes_xyxy": [[round(float(v), 3) for v in b] for b in p.boxes_xyxy.tolist()],
        "scores": [round(float(s), 5) for s in p.scores.tolist()],
        "category_ids": [int(c) for c in p.category_ids.tolist()],
    }
    if p.masks_rle is not None:
        rec["masks_rle"] = [
            {"size": list(r["size"]), "counts": r["counts"]} for r in p.masks_rle
        ]
    return rec


def record_to_prediction(rec: Dict):
    """dict -> `Prediction` (import tardio para evitar ciclo)."""
    from ..models.base import Prediction

    masks = rec.get("masks_rle")
    return Prediction(
        boxes_xyxy=np.asarray(rec["boxes_xyxy"], np.float32).reshape(-1, 4),
        scores=np.asarray(rec["scores"], np.float32),
        category_ids=np.asarray(rec["category_ids"], np.int64),
        masks_rle=masks,
        image_id=rec.get("image_id"),
        meta={"model": rec.get("model", "")},
    )


# --------------------------------------------------------------------------
# JSONL + Zstandard (streaming)
# --------------------------------------------------------------------------
def write_jsonl_zst(path: str | Path, records: Iterable[Dict], level: int = 10) -> int:
    """Escreve registros como JSONL comprimido com zstd. Retorna a contagem."""
    import zstandard as zstd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=level)
    n = 0
    with open(path, "wb") as fh:
        with cctx.stream_writer(fh) as comp:
            buf = io.TextIOWrapper(comp, encoding="utf-8", write_through=True)
            for rec in records:
                buf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
                buf.write("\n")
                n += 1
            buf.flush()
            buf.detach()  # não fechar `comp` duas vezes
    return n


def read_jsonl_zst(path: str | Path) -> Iterator[Dict]:
    """Gerador *streaming* de registros a partir do JSONL.zst."""
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8")
            for line in text:
                line = line.strip()
                if line:
                    yield json.loads(line)


def iter_predictions(path: str | Path) -> Iterator:
    """Gerador de `Prediction` a partir do cache (streaming, sem materializar)."""
    for rec in read_jsonl_zst(path):
        yield record_to_prediction(rec)


# --------------------------------------------------------------------------
# Parquet (Zstandard)
# --------------------------------------------------------------------------
def write_parquet(path: str | Path, records: Iterable[Dict]) -> int:
    """Escreve registros em Parquet comprimido com zstd (colunas = listas)."""
    import pandas as pd

    rows = list(records)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if "masks_rle" in df.columns:
        # serializa RLE como JSON (Parquet lida mal com structs aninhados variáveis)
        df["masks_rle"] = df["masks_rle"].apply(
            lambda v: json.dumps(v) if v is not None else None
        )
    df.to_parquet(path, compression="zstd", index=False)
    return len(rows)


def read_parquet(path: str | Path) -> List[Dict]:
    import pandas as pd

    df = pd.read_parquet(path)
    recs = df.to_dict(orient="records")
    for r in recs:
        if r.get("masks_rle") is not None and isinstance(r["masks_rle"], str):
            r["masks_rle"] = json.loads(r["masks_rle"])
        # pandas devolve np.ndarray p/ colunas de lista: normaliza p/ list
        for k in ("boxes_xyxy", "scores", "category_ids"):
            if isinstance(r.get(k), np.ndarray):
                r[k] = r[k].tolist()
    return recs
