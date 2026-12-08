#!/usr/bin/env python
"""aggregate_pilot.py — Fase 2B. Consolida os summaries do piloto em MD + JSON.

Lê results/<in>/<model>/lvis_minival_federated/summary_shard0of1.json dos 4
modelos e produz:
  - pilot_summary.json (consolidado por modelo×condição)
  - pilot_summary.md   (tabela comparativa; destaque p/ mask→tight bbox do SAM 3
    e dissecação da anomalia G4 do G-DINO sob JPEG — medianas de score pos vs. neg).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

PILOT_MODELS = ["sam3", "owlv2_base", "grounding_dino_base", "omdet_turbo"]
DATASET = "lvis_minival_federated"
CONDS = ["clean", "jpeg:2", "jpeg:5", "low_light:3", "defocus_blur:3", "realesrgan:moderate"]


def _load_summaries(in_dir: Path) -> Dict[str, dict]:
    out = {}
    for m in PILOT_MODELS:
        p = in_dir / m / DATASET / "summary_shard0of1.json"
        if p.exists():
            out[m] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _fmt(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def _g(cond: dict, *keys):
    cur = cond
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def build_markdown(summaries: Dict[str, dict]) -> str:
    L: List[str] = ["# Piloto Fase 2 — LVIS minival federado (200 imgs estratificadas)", ""]

    # Tabela principal: mAP por modelo×condição
    L.append("## mAP (bbox) por modelo × condição")
    L.append("")
    L.append("| modelo | " + " | ".join(CONDS) + " |")
    L.append("|" + "---|" * (len(CONDS) + 1))
    for m, s in summaries.items():
        row = [m]
        for c in CONDS:
            row.append(_fmt(_g(s["conditions"].get(c, {}), "bbox", "mAP")))
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    # LVIS federado AP_r/c/f (condição clean)
    L.append("## LVIS federado AP_r/c/f (clean)")
    L.append("")
    L.append("| modelo | AP | AP_r | AP_c | AP_f |")
    L.append("|---|---|---|---|---|")
    for m, s in summaries.items():
        fed = _g(s["conditions"].get("clean", {}), "lvis_federated") or {}
        L.append(f"| {m} | {_fmt(fed.get('AP'))} | {_fmt(fed.get('AP_r'))} | "
                 f"{_fmt(fed.get('AP_c'))} | {_fmt(fed.get('AP_f'))} |")
    L.append("")

    # SAM 3: comparativo mask → tight bbox
    if "sam3" in summaries:
        L.append("## SAM 3 — mask vs. Boundary vs. mask→tight bbox")
        L.append("")
        L.append("| condição | mask_AP | boundary_AP | mask→bbox_AP | bbox nativo mAP |")
        L.append("|---|---|---|---|---|")
        for c in CONDS:
            cond = summaries["sam3"]["conditions"].get(c, {})
            L.append(f"| {c} | {_fmt(_g(cond, 'mask', 'mask_AP'))} | "
                     f"{_fmt(_g(cond, 'mask', 'boundary_AP'))} | "
                     f"{_fmt(_g(cond, 'mask', 'mask2box_AP'))} | "
                     f"{_fmt(_g(cond, 'bbox', 'mAP'))} |")
        L.append("")

    # Anomalia G4: G-DINO sob JPEG — medianas de score pos vs. neg
    if "grounding_dino_base" in summaries:
        L.append("## Anomalia G4 — Grounding DINO × JPEG (mediana de scores)")
        L.append("")
        L.append("| condição | mediana score pos | mediana score neg | mAP | D-ECE |")
        L.append("|---|---|---|---|---|")
        gd = summaries["grounding_dino_base"]["conditions"]
        for c in ["clean", "jpeg:2", "jpeg:5"]:
            cond = gd.get(c, {})
            L.append(f"| {c} | {_fmt(_g(cond, 'score_dist', 'median_pos'))} | "
                     f"{_fmt(_g(cond, 'score_dist', 'median_neg'))} | "
                     f"{_fmt(_g(cond, 'bbox', 'mAP'))} | {_fmt(cond.get('d_ece'))} |")
        L.append("")
        L.append("> G4: se o JPEG eleva a mediana de score das consultas AUSENTES (neg) "
                 "sem ganho de mAP, há inflação de confiança (mis-calibração) — ver D-ECE.")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="results/phase2_pilot")
    ap.add_argument("--out", default="results/phase2_pilot")
    args = ap.parse_args()
    in_dir = Path(args.in_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summaries = _load_summaries(in_dir)
    if not summaries:
        print(f"[WARN] nenhum summary encontrado em {in_dir}")
    (out / "pilot_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "pilot_summary.md").write_text(build_markdown(summaries), encoding="utf-8")
    print(f"[done] {len(summaries)} modelos -> {out}/pilot_summary.(md|json)")


if __name__ == "__main__":
    main()
