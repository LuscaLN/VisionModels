#!/usr/bin/env python
"""eval_phase3_caches.py — métricas finais da Fase 3 a partir dos caches de shards (sem GPU).

Os jobs de produção rodam com `--skip-metrics`: cada shard grava só
`results/phase3/<model>/<dataset>/<cond>/shard{i}of{n}.jsonl.zst` + `.done`. Este script
(offline, CPU, pensado para o `.venv_cpu` do nó de login do Sauron):

  1. descobre as condições em `<phase3_dir>/<model>/<dataset>/`;
  2. por condição, une TODOS os `shard*of*.jsonl.zst`, verifica a completude
     (n/n shards com `.done` e uma predição para cada imagem do dataset);
  3. calcula `run_benchmark.compute_condition_metrics` sobre o dataset INTEIRO
     (decodificação lazy de RLE, c4963b4) e agrega IQA (média ponderada, PSNR=inf fora);
  4. resume por dataset: clean, mPC/rPC por eixo da Trilha A, médias da Trilha B,
     LVIS AP_r/c/f, D-ECE, AUROC de presença e recall Tri-Layer;
  5. grava o JSON atomicamente e imprime tabelas Markdown.

Dependências: numpy, opencv-python-headless, scipy, pycocotools, zstandard, scikit-learn
(nada de torch). PyYAML é opcional (só para cruzar `--bench-config` com o nº de imagens).

Uso (Sauron, nó de login):
  .venv_cpu/bin/python scripts/eval_phase3_caches.py --model grounding_dino_base
  .venv_cpu/bin/python scripts/eval_phase3_caches.py --model sam3 --run-tag abl
  .venv_cpu/bin/python scripts/eval_phase3_caches.py --all-done
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "scripts" / "run_benchmark.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

from visionmodels.eval import metrics_det_seg as M  # noqa: E402

TRACK_A_AXES = ["low_light", "overexposure", "resolution", "defocus_blur", "motion_blur", "jpeg"]
TRACK_B_FAMILIES = ["realesrgan", "bsrgan"]
ABLATION_KINDS = ("occlusion", "resolution_native")
DATASET_ORDER = ["lvis_minival_federated", "coco_val2017", "occluded_coco", "separated_coco"]

_SHARD_RE = re.compile(r"^shard(\d+)of(\d+)\.jsonl\.zst$")


# --------------------------------------------------------------------------
# Descoberta de condições / shards
# --------------------------------------------------------------------------
def dir_to_condition(name: str) -> str:
    """'low_light_3' -> 'low_light:3'; 'resolution_native_2' -> 'resolution_native:2'."""
    if name == "clean":
        return "clean"
    base, param = name.rsplit("_", 1)
    return f"{base}:{param}"


def condition_to_dir(cond: str) -> str:
    return cond.replace(":", "_")


def _summary_conditions(ds_dir: Path, run_tag: str) -> Optional[set]:
    """Condições listadas nos summaries do bloco (`summary_[<tag>_]shard*of*.json`)."""
    pat = re.compile(rf"^summary_{re.escape(run_tag)}_shard\d+of\d+\.json$" if run_tag
                     else r"^summary_shard\d+of\d+\.json$")
    found = None
    for f in sorted(ds_dir.glob("summary_*.json")):
        if not pat.match(f.name):
            continue
        try:
            conds = json.loads(f.read_text(encoding="utf-8")).get("conditions", {})
        except (OSError, ValueError):
            continue
        found = (found or set()) | set(conds)
    return found


def discover_conditions(ds_dir: Path, run_tag: str = "") -> List[str]:
    """Condições com cache em `ds_dir`, restritas ao bloco `run_tag`.

    Preferência: condições listadas nos summaries do bloco. Sem summaries:
    sem tag -> matriz principal (exclui occlusion/resolution_native); com tag -> só essas.
    """
    on_disk = []
    for d in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
        if any(_SHARD_RE.match(f.name) for f in d.iterdir()):
            try:
                cond = dir_to_condition(d.name)
                rb.parse_condition(cond)
            except ValueError:
                continue
            on_disk.append(cond)
    listed = _summary_conditions(ds_dir, run_tag)
    if listed is not None:
        conds = [c for c in on_disk if c in listed]
    else:
        is_abl = lambda c: c.split(":", 1)[0] in ABLATION_KINDS  # noqa: E731
        conds = [c for c in on_disk if is_abl(c) == bool(run_tag)]
    return sort_conditions(conds)


def sort_conditions(conds: Sequence[str]) -> List[str]:
    order = ["clean"] + TRACK_A_AXES + TRACK_B_FAMILIES + list(ABLATION_KINDS)
    tiers = {"light": 0, "mild": 0, "moderate": 1, "severe": 2}

    def key(c):
        name, _, p = c.partition(":")
        pi = int(p) if p.isdigit() else tiers.get(p, 9)
        return (order.index(name) if name in order else 99, name, pi)

    return sorted(conds, key=key)


def collect_shards(cond_dir: Path) -> Dict[int, Dict[int, Dict]]:
    """num_shards -> shard_idx -> {"cache": Path, "done": Path|None}."""
    groups: Dict[int, Dict[int, Dict]] = {}
    for f in cond_dir.iterdir():
        m = _SHARD_RE.match(f.name)
        if not m:
            continue
        i, n = int(m.group(1)), int(m.group(2))
        done = f.with_name(f"shard{i}of{n}.done")
        groups.setdefault(n, {})[i] = {"cache": f, "done": done if done.exists() else None}
    return groups


def select_shard_set(groups: Dict[int, Dict[int, Dict]]) -> Optional[Dict]:
    """Escolhe o conjunto i-of-n: completo (todos com .done) primeiro, depois o de maior cobertura."""
    if not groups:
        return None
    best = None
    for n, shards in groups.items():
        ok = sorted(i for i, s in shards.items() if s["done"] is not None and 0 <= i < n)
        score = (len(ok) == n, len(ok) / n, n)
        if best is None or score > best[0]:
            best = (score, n, shards, ok)
    _, n, shards, ok = best
    return {
        "num_shards_expected": n,
        "shards_found": len(ok),
        "missing_shards": [i for i in range(n) if i not in ok],
        "caches": [shards[i]["cache"] for i in ok],
        "dones": [shards[i]["done"] for i in ok],
        "other_shard_sets": sorted(k for k in groups if k != n),
    }


def _read_done(p: Path) -> Dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------
# IQA / auditoria de oclusão (a partir dos .done)
# --------------------------------------------------------------------------
def merge_iqa(metas: Sequence[Dict]) -> Optional[Dict]:
    """Média ponderada de PSNR/SSIM entre shards (PSNR=inf excluído, como `summarize_iqa`).

    PSNR do shard é a média de (n - psnr_inf_count) valores finitos; SSIM, de n valores.
    """
    parts = [m["iqa"] for m in metas if m.get("iqa")]
    if not parts:
        return None
    n = sum(int(p.get("n", 0)) for p in parts)
    n_inf = sum(int(p.get("psnr_inf_count", 0)) for p in parts)
    pw = [(p["psnr"], int(p.get("n", 0)) - int(p.get("psnr_inf_count", 0)))
          for p in parts if p.get("psnr") is not None]
    sw = [(p["ssim"], int(p.get("n", 0))) for p in parts if p.get("ssim") is not None]
    psum = sum(w for _, w in pw)
    ssum = sum(w for _, w in sw)
    return {
        "psnr": (math.fsum(v * w for v, w in pw) / psum) if psum else None,
        "ssim": (math.fsum(v * w for v, w in sw) / ssum) if ssum else None,
        "n": n,
        "psnr_inf_count": n_inf,
        "n_shards_with_iqa": len(parts),
    }


def merge_visible_ratio(metas: Sequence[Dict]) -> Optional[float]:
    """Média ponderada por nº de imagens de `occlusion_visible_ratio_mean` (auditoria do tier).

    Observação: o runner grava a média das médias por imagem; sem a contagem de imagens
    com oclusor por shard, a ponderação usa `n` (aprox. exata quando a fração é homogênea).
    """
    vals = [(m["occlusion_visible_ratio_mean"], int(m.get("n", 0)))
            for m in metas if m.get("occlusion_visible_ratio_mean") is not None]
    tot = sum(w for _, w in vals)
    return (math.fsum(v * w for v, w in vals) / tot) if tot else None


# --------------------------------------------------------------------------
# Avaliação de uma condição
# --------------------------------------------------------------------------
def evaluate_condition(bundle, prompts_cat_ids: List[int], cond_dir: Path,
                       allow_incomplete: bool = False) -> Dict:
    sel = select_shard_set(collect_shards(cond_dir))
    n_expected = len(bundle.samples)
    if sel is None:
        return {"complete": False, "shards_found": 0, "num_shards_expected": None,
                "n_images_expected": n_expected, "metrics_skipped": "no shards"}
    metas = [_read_done(p) for p in sel["dones"]]
    n_done = sum(int(m.get("n", 0)) for m in metas)
    info = {
        "shards_found": sel["shards_found"],
        "num_shards_expected": sel["num_shards_expected"],
        "missing_shards": sel["missing_shards"],
        "n_images_expected": n_expected,
        "n_preds_done": n_done,
    }
    if sel["other_shard_sets"]:
        info["other_shard_sets"] = sel["other_shard_sets"]
    shards_ok = sel["shards_found"] == sel["num_shards_expected"] and n_done == n_expected
    if not shards_ok and not allow_incomplete:
        info.update(complete=False, metrics_skipped="incomplete shard set")
        return info

    stats: Dict = {}
    all_ids = {s.image_id for s in bundle.samples}
    metrics = rb.compute_condition_metrics(bundle, prompts_cat_ids, sel["caches"], all_ids, stats=stats)
    info["n_preds"] = stats.get("n_records")
    info["n_matched"] = stats.get("n_matched")
    info["n_duplicates"] = stats.get("n_duplicates")
    info["complete"] = bool(shards_ok and stats.get("n_matched") == n_expected
                            and stats.get("n_records") == n_expected and not stats.get("n_duplicates"))
    out = {**info, **metrics}
    iqa = merge_iqa(metas)
    if iqa is not None:
        out["iqa"] = iqa
    vr = merge_visible_ratio(metas)
    if vr is not None:
        out["occlusion_visible_ratio_mean"] = vr
    return out


# --------------------------------------------------------------------------
# Resumo por dataset
# --------------------------------------------------------------------------
def _get(d: Optional[Dict], *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _finite(x) -> Optional[float]:
    return float(x) if x is not None and np.isfinite(x) else None


def _metric_extractors(eval_protocol: str) -> Dict[str, Callable[[Dict], Optional[float]]]:
    ex = {
        "bbox_mAP": lambda m: _get(m, "bbox", "mAP"),
        "mask_AP": lambda m: _get(m, "mask", "mask_AP"),
    }
    if eval_protocol == "trilayer_recall":
        ex = {
            "recall_box": lambda m: _get(m, "trilayer_recall", "recall_box"),
            "recall_mask": lambda m: _get(m, "trilayer_recall", "recall_mask"),
            **ex,
        }
    return ex


def robustness(conds: Dict[str, Dict], extract: Callable[[Dict], Optional[float]]) -> Optional[Dict]:
    """mPC/rPC (Trilha A, por eixo) + médias da Trilha B para uma métrica escalar."""
    clean = conds.get("clean")
    v_clean = _finite(extract(clean)) if clean and "metrics_skipped" not in clean else None
    if v_clean is None:
        return None
    ta: Dict[str, List[float]] = {}
    tb: Dict[str, List[float]] = {}
    for cond, m in conds.items():
        if cond == "clean" or "metrics_skipped" in m:
            continue
        v = _finite(extract(m))
        if v is None:
            continue
        name = cond.split(":", 1)[0]
        if name in TRACK_A_AXES:
            ta.setdefault(name, []).append(v)
        elif name in TRACK_B_FAMILIES:
            tb.setdefault(name, []).append(v)
    out: Dict = {"clean": v_clean}
    if ta:
        r = M.mpc_rpc(v_clean, {ax: ta[ax] for ax in TRACK_A_AXES if ax in ta})
        out["track_a"] = {
            "mPC": r["mPC"], "rPC": r["rPC"],
            "per_axis_mPC": r["per_axis_mPC"],
            "per_axis_rPC": {ax: (v / v_clean if v_clean else None) for ax, v in r["per_axis_mPC"].items()},
            "n_conditions": {ax: len(ta[ax]) for ax in r["per_axis_mPC"]},
        }
    if tb:
        fam = {f: float(np.mean(tb[f])) for f in TRACK_B_FAMILIES if f in tb}
        allv = [v for f in fam for v in tb[f]]
        mean_b = float(np.mean(allv))
        out["track_b"] = {
            "mean": mean_b, "rel": mean_b / v_clean if v_clean else None,
            "per_family_mean": fam,
            "per_family_rel": {f: (v / v_clean if v_clean else None) for f, v in fam.items()},
        }
    return out


def summarize_dataset(conds: Dict[str, Dict], eval_protocol: str = "ap") -> Dict:
    clean = conds.get("clean") or {}
    s: Dict = {
        "n_conditions": len(conds),
        "n_complete": sum(1 for m in conds.values() if m.get("complete")),
        "all_complete": all(m.get("complete") for m in conds.values()) if conds else False,
        "clean": {
            "bbox": clean.get("bbox"),
            "mask": clean.get("mask"),
            "lvis_federated": clean.get("lvis_federated"),
            "d_ece": clean.get("d_ece"),
            "query_presence_auroc": _get(clean, "query_presence", "auroc"),
            "query_presence_auprc": _get(clean, "query_presence", "auprc"),
            "trilayer_recall": clean.get("trilayer_recall"),
        },
        "robustness": {},
    }
    for name, fn in _metric_extractors(eval_protocol).items():
        r = robustness(conds, fn)
        if r is not None:
            s["robustness"][name] = r
    abl = {c: m for c, m in conds.items() if c.split(":", 1)[0] in ABLATION_KINDS}
    if abl:
        s["ablation"] = {c: {"bbox_mAP": _get(m, "bbox", "mAP"), "mask_AP": _get(m, "mask", "mask_AP"),
                             "occlusion_visible_ratio_mean": m.get("occlusion_visible_ratio_mean")}
                         for c, m in abl.items()}
    return s


# --------------------------------------------------------------------------
# Modelo inteiro
# --------------------------------------------------------------------------
def _expected_n_from_dones(ds_dir: Path, conds: Sequence[str]) -> Optional[int]:
    """Nº de imagens do run = Σ `n` dos .done de um conjunto de shards completo."""
    for cond in conds:
        sel = select_shard_set(collect_shards(ds_dir / condition_to_dir(cond)))
        if sel and sel["shards_found"] == sel["num_shards_expected"]:
            return sum(int(_read_done(p).get("n", 0)) for p in sel["dones"])
    return None


def _plan_max_images(bench_config: Optional[Path], model: str) -> Optional[Dict[str, Optional[int]]]:
    """dataset -> max_images do gerador de jobs (exige PyYAML; None se indisponível)."""
    if not bench_config or not Path(bench_config).is_file():
        return None
    try:
        import yaml  # noqa: F401
    except ImportError:
        return None
    spec = importlib.util.spec_from_file_location("generate_phase3_jobs", ROOT / "scripts" / "generate_phase3_jobs.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    with open(bench_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return gen.dataset_plan(cfg, model)


def default_bundle_loader(data_dir: Path) -> Callable:
    def _load(name: str, max_images: Optional[int]):
        from visionmodels.data import load_dataset

        return load_dataset(name, data_root=data_dir, max_images=max_images)
    return _load


def evaluate_model(model: str, phase3_dir: Path, bundle_loader: Callable,
                   datasets: Optional[Sequence[str]] = None, run_tag: str = "",
                   bench_config: Optional[Path] = None, allow_incomplete: bool = False,
                   log: Callable = print) -> Dict:
    mdir = Path(phase3_dir) / model
    if not mdir.is_dir():
        raise FileNotFoundError(f"sem resultados para {model!r} em {mdir}")
    ds_names = [d.name for d in mdir.iterdir() if d.is_dir()]
    if datasets:
        ds_names = [d for d in ds_names if d in set(datasets)]
    ds_names.sort(key=lambda d: (DATASET_ORDER.index(d) if d in DATASET_ORDER else 99, d))
    plan = _plan_max_images(bench_config, model)

    result: Dict = {
        "model": model, "run_tag": run_tag, "phase3_dir": str(phase3_dir),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {},
    }
    for ds in ds_names:
        ds_dir = mdir / ds
        conds = discover_conditions(ds_dir, run_tag)
        if not conds:
            continue
        n_run = _expected_n_from_dones(ds_dir, conds)
        max_images = n_run if n_run is not None else (plan or {}).get(ds)
        note = None
        if plan is not None and ds in plan and n_run is not None and plan[ds] is not None and plan[ds] != n_run:
            note = f"bench-config prevê max_images={plan[ds]}, caches têm {n_run} imagens (usando caches)"
            log(f"[aviso] {model}/{ds}: {note}")
        t0 = time.perf_counter()
        bundle = bundle_loader(ds, max_images)
        prompts_cat_ids = sorted(bundle.id_to_name.keys())
        log(f"[{model} | {ds}] {len(bundle.samples)} imagens, {len(conds)} condições "
            f"(load {time.perf_counter() - t0:.1f}s)")
        per_cond: Dict[str, Dict] = {}
        for cond in conds:
            t1 = time.perf_counter()
            per_cond[cond] = evaluate_condition(bundle, prompts_cat_ids, ds_dir / condition_to_dir(cond),
                                                allow_incomplete=allow_incomplete)
            m = per_cond[cond]
            log(f"  {cond:<22} shards {m.get('shards_found')}/{m.get('num_shards_expected')} "
                f"complete={m.get('complete')} mAP={_fmt(_get(m, 'bbox', 'mAP'))} "
                f"({time.perf_counter() - t1:.1f}s)")
            gc.collect()  # libera imagens/predições da condição (nó de login, RAM limitada)
        eval_protocol = getattr(bundle, "eval_protocol", "ap")
        result["datasets"][ds] = {
            "n_images": len(bundle.samples),
            "federated": bool(getattr(bundle, "federated", False)),
            "eval_protocol": eval_protocol,
            "max_images": max_images,
            **({"note": note} if note else {}),
            "summary": summarize_dataset(per_cond, eval_protocol),
            "conditions": per_cond,
        }
        del bundle
        gc.collect()
    result["all_complete"] = bool(result["datasets"]) and all(
        d["summary"]["all_complete"] for d in result["datasets"].values())
    return result


# --------------------------------------------------------------------------
# Saída
# --------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_jsonable(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fmt(x, nd=3) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def render_markdown(res: Dict) -> str:
    tag = f" · run_tag `{res['run_tag']}`" if res.get("run_tag") else ""
    L = [f"## `{res['model']}`{tag}", ""]
    L += ["| dataset | imgs | conds completas | clean mAP | AP50 | AP75 | mask_AP | AP_r | AP_c | AP_f "
          "| D-ECE | AUROC | recall_box | recall_mask | mPC (A) | rPC (A) | média B | rel. B |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, d in res["datasets"].items():
        s = d["summary"]; c = s["clean"]
        prim = "recall_box" if d["eval_protocol"] == "trilayer_recall" else "bbox_mAP"
        rob = s["robustness"].get(prim, {})
        L.append("| " + " | ".join([
            ds, str(d["n_images"]), f"{s['n_complete']}/{s['n_conditions']}",
            _fmt(_get(c, "bbox", "mAP")), _fmt(_get(c, "bbox", "AP50")), _fmt(_get(c, "bbox", "AP75")),
            _fmt(_get(c, "mask", "mask_AP")),
            _fmt(_get(c, "lvis_federated", "AP_r")), _fmt(_get(c, "lvis_federated", "AP_c")),
            _fmt(_get(c, "lvis_federated", "AP_f")),
            _fmt(c.get("d_ece")), _fmt(c.get("query_presence_auroc")),
            _fmt(_get(c, "trilayer_recall", "recall_box")), _fmt(_get(c, "trilayer_recall", "recall_mask")),
            _fmt(_get(rob, "track_a", "mPC")), _fmt(_get(rob, "track_a", "rPC")),
            _fmt(_get(rob, "track_b", "mean")), _fmt(_get(rob, "track_b", "rel")),
        ]) + " |")
    L += ["", "rPC por eixo (métrica primária: bbox mAP; Tri-Layer: recall_box)", "",
          "| dataset | " + " | ".join(TRACK_A_AXES + TRACK_B_FAMILIES) + " |",
          "|---|" + "---|" * (len(TRACK_A_AXES) + len(TRACK_B_FAMILIES))]
    for ds, d in res["datasets"].items():
        prim = "recall_box" if d["eval_protocol"] == "trilayer_recall" else "bbox_mAP"
        rob = d["summary"]["robustness"].get(prim, {})
        cells = [_fmt(_get(rob, "track_a", "per_axis_rPC", ax)) for ax in TRACK_A_AXES]
        cells += [_fmt(_get(rob, "track_b", "per_family_rel", f)) for f in TRACK_B_FAMILIES]
        L.append(f"| {ds} | " + " | ".join(cells) + " |")
    abl = {ds: d["summary"]["ablation"] for ds, d in res["datasets"].items() if d["summary"].get("ablation")}
    if abl:
        L += ["", "| dataset | condição | bbox mAP | mask_AP | razão visível |", "|---|---|---|---|---|"]
        for ds, a in abl.items():
            for cond, v in a.items():
                L.append(f"| {ds} | {cond} | {_fmt(v['bbox_mAP'])} | {_fmt(v['mask_AP'])} | "
                         f"{_fmt(v['occlusion_visible_ratio_mean'])} |")
    incomplete = [f"{ds}/{c}" for ds, d in res["datasets"].items()
                  for c, m in d["conditions"].items() if not m.get("complete")]
    if incomplete:
        L += ["", f"**Condições incompletas ({len(incomplete)}):** " + ", ".join(incomplete)]
    return "\n".join(L) + "\n"


def _model_all_done(mdir: Path, run_tag: str) -> bool:
    any_cond = False
    for ds_dir in (d for d in mdir.iterdir() if d.is_dir()):
        for cond in discover_conditions(ds_dir, run_tag):
            any_cond = True
            sel = select_shard_set(collect_shards(ds_dir / condition_to_dir(cond)))
            if not sel or sel["shards_found"] != sel["num_shards_expected"]:
                return False
    return any_cond


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Métricas da Fase 3 a partir dos caches de shards (CPU)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="model_key (diretório em --phase3-dir)")
    g.add_argument("--all-done", action="store_true",
                   help="todos os modelos com todos os shards concluídos (.done) no bloco --run-tag")
    ap.add_argument("--phase3-dir", default="results/phase3")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--bench-config", default="configs/benchmark.yaml")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--run-tag", default="", help="bloco do runner (ex.: 'abl' = occlusion/resolution_native)")
    ap.add_argument("--output", default=None,
                    help="JSON de saída (padrão: results/phase3_summaries/<model>[_<tag>].json)")
    ap.add_argument("--output-dir", default="results/phase3_summaries")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="calcula métricas mesmo com shards faltando (imagens sem predição = 0 dets)")
    args = ap.parse_args(argv)

    phase3 = Path(args.phase3_dir)
    if args.all_done:
        if args.output:
            ap.error("--output só com --model (use --output-dir com --all-done)")
        models = sorted(d.name for d in phase3.iterdir() if d.is_dir() and _model_all_done(d, args.run_tag))
        print(f"[all-done] {len(models)} modelo(s): {', '.join(models) or '—'}", flush=True)
    else:
        models = [args.model]

    loader = default_bundle_loader(Path(args.data_dir))
    tag = f"_{args.run_tag}" if args.run_tag else ""
    for model in models:
        res = evaluate_model(model, phase3, loader, datasets=args.datasets, run_tag=args.run_tag,
                             bench_config=(Path(args.bench_config) if args.bench_config else None), allow_incomplete=args.allow_incomplete,
                             log=lambda s: print(s, flush=True))
        out = Path(args.output) if args.output else Path(args.output_dir) / f"{model}{tag}.json"
        write_json_atomic(out, res)
        print()
        print(render_markdown(res), flush=True)
        print(f"[ok] {model} -> {out} (all_complete={res['all_complete']})", flush=True)
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
