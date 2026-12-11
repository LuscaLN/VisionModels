#!/usr/bin/env python
"""fetch_datasets.py — Fase 2B. Download idempotente dos 4 datasets do estudo.

Insight de disco (teto 100 GB no Sauron): os 4 datasets compartilham as MESMAS
5k imagens de COCO val2017 (~815 MB). Baixamos apenas:
  - val2017.zip (imagens)            http://images.cocodataset.org/zips/val2017.zip
  - annotations_trainval2017.zip     (mantém só instances_val2017.json)
  - lvis_v1_val.json.zip             (filtrado p/ imagens em val2017/ -> minival 5k)
  - Occluded/Separated COCO (Tri-Layer): JSONs oficiais (aviso se indisponível)
Total ~1,2 GB — SEM os 19 GB de train2017.

Idempotente: pula artefatos já presentes; retoma downloads parciais (.part).
O minival LVIS é gerado com manifesto DETERMINÍSTICO de K negativas por imagem
(via derive_seed), para o protocolo federado. As K negativas são amostradas
ESTRITAMENTE dentro das `neg_category_ids` OFICIAIS da imagem (categorias que os
anotadores do LVIS verificaram como AUSENTES), nunca do vocabulário inteiro —
ver `sample_official_negatives` e docs/PREREGISTRATION.md §4.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Set

# permite rodar como script (sem instalar o pacote)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from visionmodels.utils.seeding import MASTER_SEED, derive_seed  # noqa: E402

COCO_VAL_IMAGES = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANNS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
LVIS_VAL = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
# Tri-Layer (BMVC'22) — candidatos; emite aviso se o host mudar.
TRILAYER = {
    "occluded_coco.json": "https://raw.githubusercontent.com/Championchess/Amodal-Instance-Segmentation-through-KINS-dataset/master/occluded_coco.json",
    "separated_coco.json": "https://raw.githubusercontent.com/Championchess/Amodal-Instance-Segmentation-through-KINS-dataset/master/separated_coco.json",
}


def _download(url: str, dst: Path) -> bool:
    if dst.exists():
        print(f"[skip] {dst.name} já existe")
        return True
    part = dst.with_suffix(dst.suffix + ".part")
    print(f"[get ] {url} -> {dst}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        part.rename(dst)
        return True
    except Exception as e:  # pragma: no cover - rede
        print(f"[WARN] falha ao baixar {url}: {e}")
        if part.exists():
            part.unlink()
        return False


def _unzip_member(zip_path: Path, member_suffix: str, dst: Path) -> bool:
    if dst.exists():
        print(f"[skip] {dst.name} já extraído")
        return True
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith(member_suffix):
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(dst, "wb") as out:
                    out.write(src.read())
                print(f"[ok  ] {name} -> {dst}")
                return True
    print(f"[WARN] membro *{member_suffix} não encontrado em {zip_path.name}")
    return False


def fetch_coco(root: Path) -> None:
    coco = root / "coco"
    coco.mkdir(parents=True, exist_ok=True)
    val_zip = coco / "val2017.zip"
    if _download(COCO_VAL_IMAGES, val_zip) and not (coco / "val2017").exists():
        print("[unzip] val2017 images")
        with zipfile.ZipFile(val_zip) as z:
            z.extractall(coco)
    ann_zip = coco / "annotations_trainval2017.zip"
    if _download(COCO_ANNS, ann_zip):
        _unzip_member(ann_zip, "instances_val2017.json", coco / "annotations" / "instances_val2017.json")


def sample_official_negatives(
    image_id: int,
    official_neg_ids: Iterable[int],
    positive_ids: Iterable[int],
    not_exhaustive_ids: Iterable[int] = (),
    k_neg: int = 12,
    seed: int = MASTER_SEED,
) -> List[int]:
    """K negativas determinísticas de uma imagem LVIS, só entre as `neg_category_ids` OFICIAIS.

    Regra (pré-registrada, docs/PREREGISTRATION.md §4):
      1. candidatas = `neg_category_ids` oficiais da imagem (verificadas como ausentes);
      2. exclui SEMPRE qualquer categoria positiva (anotada na imagem) e qualquer
         `not_exhaustive_category_ids` (defesa contra inconsistências do JSON);
      3. se restarem > K candidatas: sorteio sem reposição com RNG semeado por
         blake2b(master | image_id | "lvis_neg" | K) — idêntico entre máquinas/modelos;
      4. se restarem <= K: usa TODAS as candidatas oficiais. NUNCA inventa negativas
         não verificadas (a imagem fica com < K negativas).
    Retorna a lista ordenada de category_ids.
    """
    import numpy as np

    excluded: Set[int] = {int(c) for c in positive_ids} | {int(c) for c in not_exhaustive_ids}
    candidates = sorted({int(c) for c in official_neg_ids} - excluded)
    if len(candidates) <= k_neg:
        return candidates
    rng = np.random.default_rng(derive_seed(int(image_id), "lvis_neg", k_neg, seed))
    chosen = rng.choice(np.asarray(candidates, np.int64), size=k_neg, replace=False)
    return sorted(int(c) for c in chosen)


def apply_official_negatives(data: Dict, k_neg: int = 12, seed: int = MASTER_SEED) -> Dict[str, int]:
    """Reescreve `neg_category_ids` de cada imagem de `data` (LVIS) com `sample_official_negatives`.

    Preserva a lista oficial completa em `neg_category_ids_official` (auditoria).
    Idempotente: se a imagem já tiver `neg_category_ids_official`, parte dela.
    Retorna estatísticas (nº de imagens com < K negativas oficiais etc.).
    """
    pos_by_img: Dict[int, Set[int]] = {}
    for a in data.get("annotations", []):
        pos_by_img.setdefault(int(a["image_id"]), set()).add(int(a["category_id"]))
    stats = {"n_images": 0, "n_lt_k": 0, "n_zero": 0, "n_neg_total": 0}
    for im in data["images"]:
        iid = int(im["id"])
        official = im.get("neg_category_ids_official", im.get("neg_category_ids", []))
        official = sorted(int(c) for c in official)
        neg = sample_official_negatives(
            iid, official, pos_by_img.get(iid, set()),
            im.get("not_exhaustive_category_ids", []), k_neg=k_neg, seed=seed,
        )
        im["neg_category_ids_official"] = official
        im["neg_category_ids"] = neg
        stats["n_images"] += 1
        stats["n_neg_total"] += len(neg)
        stats["n_lt_k"] += int(len(neg) < k_neg)
        stats["n_zero"] += int(len(neg) == 0)
    return stats


def fetch_lvis_minival(root: Path, k_neg: int = 12, seed: int = MASTER_SEED) -> None:
    lvis = root / "lvis"
    lvis.mkdir(parents=True, exist_ok=True)
    val_zip = lvis / "lvis_v1_val.json.zip"
    if not _download(LVIS_VAL, val_zip):
        return
    raw = lvis / "lvis_v1_val.json"
    _unzip_member(val_zip, "lvis_v1_val.json", raw)
    if not raw.exists():
        return

    val_images = root / "coco" / "val2017"
    present = {p.name for p in val_images.glob("*.jpg")} if val_images.exists() else None

    with open(raw, "r", encoding="utf-8") as f:
        data = json.load(f)

    def in_val(im):
        if present is None:
            return True  # sem imagens locais: mantém tudo (filtra depois)
        fn = im.get("coco_url", "").split("/")[-1] or im.get("file_name", "")
        return fn in present

    keep_imgs = [im for im in data["images"] if in_val(im)]
    keep_ids = {int(im["id"]) for im in keep_imgs}
    keep_anns = [a for a in data["annotations"] if int(a["image_id"]) in keep_ids]

    # manifesto determinístico de K negativas por imagem (federação), SÓ dentro das
    # neg_category_ids oficiais (verificadas ausentes); positivas sempre excluídas.
    stats = apply_official_negatives({"images": keep_imgs, "annotations": keep_anns}, k_neg=k_neg, seed=seed)
    print(f"[info] negativas LVIS: {stats['n_neg_total']} no total; "
          f"{stats['n_lt_k']} imgs com < K={k_neg} oficiais ({stats['n_zero']} sem nenhuma)")

    out = {
        "images": keep_imgs,
        "annotations": keep_anns,
        "categories": data["categories"],
        "info": {
            "description": f"LVIS v1 minival (val2017), até K={k_neg} negativas determinísticas "
                           f"amostradas só dentro das neg_category_ids oficiais",
            "neg_sampling": "official_neg_only_v2",
            "k_neg": k_neg,
            "master_seed": seed,
            "neg_stats": stats,
        },
    }
    out_path = lvis / "lvis_v1_minival_val2017.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"[ok  ] minival: {len(keep_imgs)} imgs, {len(keep_anns)} anns -> {out_path}")


def fetch_trilayer(root: Path) -> None:
    tri = root / "trilayer"
    tri.mkdir(parents=True, exist_ok=True)
    for fname, url in TRILAYER.items():
        ok = _download(url, tri / fname)
        if not ok:
            print(f"[WARN] {fname} indisponível — Occluded/Separated COCO ficam pendentes "
                  f"(baixe manualmente do repositório Tri-Layer, BMVC'22).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download idempotente dos datasets (Fase 2B)")
    ap.add_argument("--root", default="data")
    ap.add_argument("--k-neg", type=int, default=12)
    ap.add_argument("--skip-trilayer", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    fetch_coco(root)
    fetch_lvis_minival(root, k_neg=args.k_neg)
    if not args.skip_trilayer:
        fetch_trilayer(root)
    print("[done] fetch_datasets concluído")


if __name__ == "__main__":
    main()
