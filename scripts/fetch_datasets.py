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
(via derive_seed), para o protocolo federado.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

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
    cat_ids = [int(c["id"]) for c in data["categories"]]

    def in_val(im):
        if present is None:
            return True  # sem imagens locais: mantém tudo (filtra depois)
        fn = im.get("coco_url", "").split("/")[-1] or im.get("file_name", "")
        return fn in present

    keep_imgs = [im for im in data["images"] if in_val(im)]
    keep_ids = {int(im["id"]) for im in keep_imgs}

    # manifesto determinístico de K negativas por imagem (federação)
    for im in keep_imgs:
        iid = int(im["id"])
        present_cats = set(im.get("not_exhaustive_category_ids", [])) | set(im.get("neg_category_ids", []))
        rng = __import__("numpy").random.default_rng(derive_seed(iid, "lvis_neg", seed))
        candidates = [c for c in cat_ids if c not in present_cats]
        chosen = rng.choice(candidates, size=min(k_neg, len(candidates)), replace=False)
        im["neg_category_ids"] = sorted(int(c) for c in chosen)

    keep_anns = [a for a in data["annotations"] if int(a["image_id"]) in keep_ids]
    out = {
        "images": keep_imgs,
        "annotations": keep_anns,
        "categories": data["categories"],
        "info": {"description": f"LVIS v1 minival (val2017), K={k_neg} negativas determinísticas"},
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
