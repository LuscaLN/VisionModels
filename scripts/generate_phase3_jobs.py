#!/usr/bin/env python
"""generate_phase3_jobs.py — gera o kit de jobs `--ephemeral` da Fase 3.

Lê `configs/models.yaml` (núcleo de modelos) e `configs/benchmark.yaml`
(datasets, Trilha A/B) e escreve em `sauron_jobs/phase3/`, sempre em LF:

  job_<id>.yaml   ephemeral: true, vram: 20, memory: 32g, max_time: 4h,
                  workspace: VisionModels, script: wrap_<id>.sh (relativo à pasta)
  wrap_<id>.sh    wrapper curto (<= 4096 chars, Diretriz §12) -> exec bash run_<id>.sh
  run_<id>.sh     corpo real: .env, WANDB_MODE, YOLO_CONFIG_DIR, PYTHONNOUSERSITE,
                  TORCH_CUDA_ARCH_LIST, .venv e `run_benchmark.py ... --resume --compute-iqa`
  MANIFEST.md     lista de jobs, ordem recomendada e estimativa de GPU-h

Blocos (decisões do Gestor, PREREGISTRATION v2 FROZEN, 2026-12-10):
  - matriz principal: 37 condições em LVIS + COCO; Tri-Layer (Occluded/Separated
    COCO) em `TRILAYER_CONDITIONS` (clean + 6 degradações representativas = 7);
  - bloco de ablação (`--run-tag abl`, jobs `p3_<modelo>_abl*`): oclusão sintética
    (3 tiers) + `resolution_native` (5 severidades) em COCO val2017, particionado
    para caber em ~`--target-hours` por shard.

Agrupamento: 1 job por modelo para os rápidos (YOLO-World/YOLOE/OWLv2-base/
OmDet-Turbo, inteiros); modelos pesados/médios são particionados em shards
(`--shard-idx/--num-shards`) dimensionados para caber em ~`--target-hours`.
O resume é por (modelo, dataset, condição, shard): reenviar o MESMO yaml
continua de onde parou (job efêmero preemptado ou `max_time` estourado).

NÃO submete nada — só gera arquivos. Uso:
    python scripts/generate_phase3_jobs.py            # escreve sauron_jobs/phase3/
    python scripts/generate_phase3_jobs.py --dry-run  # só imprime o plano
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
JOB_SUBDIR = "sauron_jobs/phase3"

# eixos de benchmark.yaml -> nomes aceitos por run_benchmark.parse_condition
AXIS_MAP = {
    "illumination_lowlight": "low_light",
    "illumination_overexposure": "overexposure",
    "resolution": "resolution",
    "defocus_blur": "defocus_blur",
    "motion_blur": "motion_blur",
    "jpeg": "jpeg",
    # "occlusion": eixo REAL via Occluded/Separated COCO (datasets) + sintético no bloco de
    # ablação (ABLATION_CONDITIONS), pois altera o GT (caixa amodal / máscara visível)
}
FAMILY_MAP = {"real_esrgan_2nd_order": "realesrgan", "bsrgan_shuffle": "bsrgan"}

# chaves de benchmark.yaml -> nomes de load_dataset (ordem de execução)
DATASET_MAP = {
    "lvis_minival": "lvis_minival_federated",
    "coco_val2017": "coco_val2017",
    "occluded_coco": "occluded_coco",
    "separated_coco": "separated_coco",
}
# nº REAL de imagens no Sauron (verificado 2026-12-10)
REAL_N_IMAGES = {
    "lvis_minival_federated": 4809,
    "coco_val2017": 5000,
    "occluded_coco": 2265,
    "separated_coco": 1988,
}
TRILAYER = {"occluded_coco", "separated_coco"}

# Decisão do Gestor #3 (2026-12-10): oclusão REAL × degradação — subconjunto enxuto e
# balanceado: 4 eixos de captura adversa na severidade média + 2 famílias compostas (moderate).
TRILAYER_CONDITIONS = [
    "clean", "low_light:3", "defocus_blur:3", "motion_blur:3", "resolution:3",
    "realesrgan:moderate", "bsrgan:moderate",
]
# Decisão do Gestor #4: oclusão sintética (3 tiers, razão visível >0,75 / 0,50–0,75 / <0,50;
# caixa vs. amodal, máscara vs. M_vis) + ablação de resolução nativa (5 sev., GT reescalado).
ABLATION_CONDITIONS = (
    [f"occlusion:{t}" for t in ("light", "moderate", "severe")]
    + [f"resolution_native:{k}" for k in (1, 2, 3, 4, 5)]
)
# COCO val2017: GT exaustivo + máscaras -> regra amodal/M_vis e GT reescalado bem definidos.
ABLATION_DATASETS = ["coco_val2017"]
ABLATION_TAG = "abl"

# Modelos rápidos: um job inteiro por modelo (sem shard).
FAST_MODELS = {"yolo_world_l", "yolo_world_s", "yoloe_l", "yoloe_s", "owlv2_base", "omdet_turbo"}
# Modelos per-concept: COCO usa o subset estratificado (n_images_perconcept_subset).
PER_CONCEPT = {"sam3", "ape"}

# s/img medidos na B200 MIG 3g.90gb (sm_100, BF16). Fonte: piloto (#5708/#5715,
# LVIS federado ~15 consultas/img) quando disponível; senão smoke (#5557, B1, APE).
S_PER_IMG = {
    "sam3": 1.95,                 # piloto, realesrgan:moderate (LVIS ~15 conceitos)
    "owlv2_base": 0.075,
    "owlv2_large": 0.259,
    "grounding_dino_base": 0.25,  # piloto 0.196-0.355
    "omdet_turbo": 0.109,
    "mm_grounding_dino": 0.321,
    "yolo_world_s": 0.011,
    "yolo_world_l": 0.013,
    "yoloe_s": 0.098,
    "yoloe_l": 0.100,
    "grounded_sam2": 0.692,
    "ape": 0.475,
}
# custo relativo de consultar as 80 classes COCO vs. ~15 do LVIS federado
COCO_PROMPT_FACTOR = {"sam3": 80 / 15, "ape": 1.5, "grounded_sam2": 1.5}
OVERHEAD_S = 0.04  # decode + degradação on-the-fly (CPU), média por imagem
# oclusão sintética: decode/encode RLE + cut-paste por instância (~0,06 s/img medido em CPU)
OVERHEAD_BY_AXIS = {"occlusion": 0.10}


def _overhead(cond: str) -> float:
    return OVERHEAD_BY_AXIS.get(cond.split(":", 1)[0], OVERHEAD_S)


@dataclass
class Job:
    id: str
    model: str
    shard_idx: int
    num_shards: int
    datasets: List[str]
    est_hours: float
    max_images: Dict[str, Optional[int]] = field(default_factory=dict)
    conditions: Dict[str, List[str]] = field(default_factory=dict)
    skip_metrics: bool = False
    out_dir: str = "results/phase3"
    max_time: str = "4h"
    note: str = ""
    run_id: str = ""  # run_<run_id>.sh compartilhado pelos shards do mesmo modelo
    run_tag: str = ""  # --run-tag do runner (summary separado p/ o bloco de ablação)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = self.id


# --------------------------------------------------------------------------
# Leitura das configs
# --------------------------------------------------------------------------
def load_configs(models_yaml: Path, bench_yaml: Path):
    with open(models_yaml, encoding="utf-8") as f:
        models_cfg = yaml.safe_load(f)
    with open(bench_yaml, encoding="utf-8") as f:
        bench_cfg = yaml.safe_load(f)
    return models_cfg, bench_cfg


def build_conditions(bench_cfg: dict) -> List[str]:
    """clean + Trilha A (eixos de pixel x severidades) + Trilha B (famílias x tiers)."""
    conds = ["clean"]
    ta = bench_cfg["track_a"]
    for axis in ta["axes"]:
        if axis in AXIS_MAP:
            conds += [f"{AXIS_MAP[axis]}:{s}" for s in ta["severities"]]
    tb = bench_cfg["track_b"]
    for fam in tb["families"]:
        if fam in FAMILY_MAP:
            conds += [f"{FAMILY_MAP[fam]}:{t}" for t in tb["tiers"]]
    return conds


def dataset_plan(bench_cfg: dict, model: str) -> Dict[str, Optional[int]]:
    """dataset -> max_images (None = todas)."""
    plan: Dict[str, Optional[int]] = {}
    for key, ds in bench_cfg["datasets"].items():
        if key not in DATASET_MAP or ds.get("status") == "optional_gated":
            continue
        name = DATASET_MAP[key]
        n = ds.get("n_images")
        if name == "coco_val2017" and model in PER_CONCEPT and ds.get("n_images_perconcept_subset"):
            n = int(ds["n_images_perconcept_subset"])
        if n is not None and n >= REAL_N_IMAGES.get(name, 10**9):
            n = None  # >= tamanho real -> todas as imagens
        plan[name] = n
    return plan


def estimate_hours(model: str, plan: Dict[str, Optional[int]], conds: Dict[str, List[str]]) -> float:
    total_s = 0.0
    base = S_PER_IMG.get(model, 0.5)
    for ds, n in plan.items():
        n_img = n if n is not None else REAL_N_IMAGES[ds]
        s = base * (COCO_PROMPT_FACTOR.get(model, 1.0) if ds != "lvis_minival_federated" else 1.0)
        total_s += n_img * sum(s + _overhead(c) for c in conds[ds])
    return total_s / 3600.0


def plan_jobs(models_cfg: dict, bench_cfg: dict, target_hours: float, max_shards: int,
              trilayer_conditions: Optional[List[str]] = None,
              only: Optional[List[str]] = None) -> List[Job]:
    """Matriz principal: 37 condições em LVIS/COCO + `trilayer_conditions` no Tri-Layer."""
    if trilayer_conditions is None:
        trilayer_conditions = list(TRILAYER_CONDITIONS)
    all_conds = build_conditions(bench_cfg)
    jobs: List[Job] = []
    for model in models_cfg["models"]:
        if only and model not in only:
            continue
        plan = dataset_plan(bench_cfg, model)
        conds = {ds: (trilayer_conditions if ds in TRILAYER else all_conds) for ds in plan}
        est = estimate_hours(model, plan, conds)
        if model in FAST_MODELS:
            n_shards = 1
        else:
            n_shards = max(1, min(max_shards, math.ceil(est / target_hours)))
        for i in range(n_shards):
            jid = f"p3_{model}" if n_shards == 1 else f"p3_{model}_s{i:02d}of{n_shards:02d}"
            jobs.append(Job(
                id=jid, model=model, shard_idx=i, num_shards=n_shards,
                datasets=list(plan), est_hours=est / n_shards,
                max_images=plan, conditions=conds,
                skip_metrics=True, run_id=f"p3_{model}",
            ))
    return jobs


def plan_ablation_jobs(models_cfg: dict, bench_cfg: dict, target_hours: float,
                       only: Optional[List[str]] = None,
                       conditions: Optional[List[str]] = None) -> List[Job]:
    """Bloco de ablação (oclusão sintética + resolution_native) em COCO, shards de ~target_hours.

    Sem teto de shards (jobs efêmeros não gastam cota): todo shard cabe em `max_time: 4h`.
    """
    conds_l = list(conditions or ABLATION_CONDITIONS)
    jobs: List[Job] = []
    for model in models_cfg["models"]:
        if only and model not in only:
            continue
        full = dataset_plan(bench_cfg, model)
        plan = {d: full[d] for d in ABLATION_DATASETS if d in full}
        conds = {d: conds_l for d in plan}
        est = estimate_hours(model, plan, conds)
        n_shards = max(1, math.ceil(est / target_hours))
        base = f"p3_{model}_{ABLATION_TAG}"
        for i in range(n_shards):
            jid = base if n_shards == 1 else f"{base}_s{i:02d}of{n_shards:02d}"
            jobs.append(Job(
                id=jid, model=model, shard_idx=i, num_shards=n_shards,
                datasets=list(plan), est_hours=est / n_shards,
                max_images=plan, conditions=conds,
                skip_metrics=True, run_id=base, run_tag=ABLATION_TAG,
            ))
    return jobs


SMOKE_CONDITIONS = {
    "lvis_minival_federated": ["clean", "realesrgan:severe"],
    # realesrgan:light valida o alias light->mild da Trilha B; + 1 oclusão sintética
    # e 1 resolution_native (ganchos de GT da ablação)
    "coco_val2017": ["clean", "realesrgan:light", "occlusion:moderate", "resolution_native:3"],
    "occluded_coco": ["clean", "low_light:3"],
    "separated_coco": ["clean", "low_light:3"],
}


def smoke_job(models: List[str]) -> Job:
    """Job curto (Regra 8, `max_time: 30m`): 8 imgs/dataset, antes da matriz.

    Cobre os 4 datasets (LVIS federado, COCO, .pkl Tri-Layer), a Trilha B, uma condição
    de oclusão sintética e uma de `resolution_native`.
    """
    ds = list(DATASET_MAP.values())
    conds = {d: list(SMOKE_CONDITIONS[d]) for d in ds}
    return Job(id="p3_smoke", model=",".join(models), shard_idx=0, num_shards=1, datasets=ds,
               est_hours=0.25, max_images={d: 8 for d in ds}, conditions=conds,
               out_dir="results/phase3_smoke", max_time="30m",
               note="smoke curto (Regra 8): valida loaders .pkl, LVIS/COCO, oclusão sintética, "
                    "resolution_native, runner e escrita antes da matriz")


# --------------------------------------------------------------------------
# Renderização (LF)
# --------------------------------------------------------------------------
def render_yaml(job: Job) -> str:
    return (
        f"# Gerado por scripts/generate_phase3_jobs.py — NÃO editar à mão.\n"
        f"name: vm-{job.id.replace('_', '-')}\n"
        f"image: pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel\n"
        f"gpus: 1\n"
        f"vram: 20\n"
        f"memory: 32g\n"
        f"max_time: {job.max_time}\n"
        f"ephemeral: true   # GPU ociosa, sem gastar cota; preemptável -> --resume obrigatório\n"
        f"workspace: VisionModels\n"
        f"script: wrap_{job.id}.sh   # relativo a {JOB_SUBDIR}/\n"
    )


def render_wrap(job: Job) -> str:
    return (
        "#!/usr/bin/env bash\n"
        f"# Wrapper curto (<=4096 chars) de job_{job.id}.yaml (Diretriz §12/§13.3).\n"
        "set -e\n"
        f"exec bash {JOB_SUBDIR}/run_{job.run_id}.sh {job.shard_idx} {job.num_shards}\n"
    )


def _model_preamble(models: List[str]) -> str:
    out = []
    if any(m.startswith(("yolo_world", "yoloe")) for m in models):
        out.append(
            "# ultralytics: CLIP via tarball HTTP (sem git); pesos/config sob HF_HOME\n"
            'python -c "import clip" 2>/dev/null || python -m pip install --no-input -c constraints.txt '
            "https://github.com/ultralytics/CLIP/archive/refs/heads/main.tar.gz\n"
        )
    if "ape" in models:
        out.append(
            "# APE: detectron2/ape compilados p/ sm_100 no .venv (vm-build-ape); configs fora do projeto\n"
            'python -c "import detectron2, ape" || { echo "ERRO: detectron2/ape ausentes no .venv" >&2; exit 1; }\n'
            'export APE_SRC="$HF_HOME/ape_src/APE-main"\n'
            '[ -d "$APE_SRC/configs" ] || { echo "ERRO: APE_SRC sem configs ($APE_SRC); rode vm-smoke-ape" >&2; exit 1; }\n'
        )
    return "".join(out)


def render_run(job: Job, arch: str) -> str:
    models = job.model.split(",")
    lines = [
        "#!/usr/bin/env bash",
        f"# run_{job.run_id}.sh — Fase 3. Gerado por scripts/generate_phase3_jobs.py (NÃO editar à mão).",
        f"# modelo(s): {job.model} | uso: run_{job.run_id}.sh <shard_idx> <num_shards>",
        "set -euo pipefail",
        'SHARD_IDX="${1:-0}"',
        f'NUM_SHARDS="${{2:-{job.num_shards}}}"',
    ]
    if job.skip_metrics:
        lines += [
            "# produção (pré-registro §7): só inferência na GPU; métricas recomputadas offline,",
            "# sem GPU, a partir dos caches .jsonl.zst (evita minutos de B200 e OOM de RAM, job #5828)",
            'SKIP_METRICS="--skip-metrics"',
        ]
    else:
        lines += [
            "# shards de run particionado: métricas finais offline a partir dos caches unidos",
            'SKIP_METRICS=""',
            '[ "$NUM_SHARDS" -gt 1 ] && SKIP_METRICS="--skip-metrics"',
        ]
    lines += [
        f'echo "=== VisionModels · Fase 3 · {job.run_id} · shard $SHARD_IDX/$NUM_SHARDS · $(date -u +%FT%TZ) ==="',
        "",
        "# .env -> ambiente (HF_TOKEN p/ repos gated, ex.: SAM 3); nunca impresso",
        "set -a",
        "# shellcheck disable=SC1091",
        "[ -f .env ] && . ./.env",
        "set +a",
        "export PYTHONNOUSERSITE=1",
        f"export TORCH_CUDA_ARCH_LIST={arch}",
        "export WANDB_MODE=disabled",
        'export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"   # só fallback: NUNCA trocar (Regra 7)',
        'export YOLO_CONFIG_DIR="${HF_HOME}/ultralytics"',
        'mkdir -p "$YOLO_CONFIG_DIR"',
        "",
        "# shellcheck disable=SC1091",
        ". .venv/bin/activate",
        "",
        "for f in data/coco/val2017 data/coco/annotations/instances_val2017.json \\",
        "         data/lvis/lvis_v1_minival_val2017.json data/trilayer/occluded_coco.pkl data/trilayer/separated_coco.pkl; do",
        '  [ -e "$f" ] || { echo "ERRO: $f ausente (baixe no nó de login antes do submit)" >&2; exit 1; }',
        "done",
        "",
    ]
    pre = _model_preamble(models)
    if pre:
        lines.append(pre.rstrip("\n"))
        lines.append("")
    lines.append(f'OUT="{job.out_dir}"')
    lines.append('mkdir -p "$OUT"')
    # conjuntos de condições distintos -> variáveis
    cond_vars: Dict[str, str] = {}
    for ds in job.datasets:
        key = " ".join(job.conditions[ds])
        if key not in cond_vars:
            var = f"CONDS_{len(cond_vars)}"
            cond_vars[key] = var
            lines.append(f'{var}="{key}"')
    lines.append("")
    for m in models:
        for ds in job.datasets:
            var = cond_vars[" ".join(job.conditions[ds])]
            n = job.max_images.get(ds)
            lines.append(f'echo "## {m} · {ds} · shard $SHARD_IDX/$NUM_SHARDS"')
            lines.append("# shellcheck disable=SC2086")
            cmd = [
                "python -u scripts/run_benchmark.py",
                f"  --model {m}",
                f"  --dataset {ds}",
            ]
            if n is not None:
                cmd.append(f"  --max-images {n}")
            cmd += [
                f"  --conditions ${var}",
                '  --shard-idx "$SHARD_IDX" --num-shards "$NUM_SHARDS"',
                '  --out-dir "$OUT" $SKIP_METRICS',
                "  --resume --compute-iqa" + (f" --run-tag {job.run_tag}" if job.run_tag else ""),
            ]
            lines.append(" \\\n".join(cmd))
            lines.append("")
    lines.append(f'echo "=== {job.run_id} shard $SHARD_IDX/$NUM_SHARDS concluido -> $OUT ==="')
    return "\n".join(lines) + "\n"


def _model_rows(jobs: List[Job]) -> List[str]:
    by_model: Dict[str, List[Job]] = {}
    for j in jobs:
        by_model.setdefault(j.model, []).append(j)
    rows = []
    for m, js in by_model.items():
        est = sum(j.est_hours for j in js)
        per = js[0].est_hours
        resub = max(1, math.ceil(per / 3.5))
        grp = "rápido (inteiro)" if (m in FAST_MODELS and len(js) == 1) else "particionado"
        mi = js[0].max_images
        coco_n = mi.get("coco_val2017") or REAL_N_IMAGES["coco_val2017"]
        rows.append(f"| `{m}` | {grp} | {len(js)} | {per:.1f} | {resub} | {coco_n} | {est:.1f} |")
    return rows


def render_manifest(jobs: List[Job], smoke: Job, conds: List[str], latency_models: List[str],
                    abl_jobs: Optional[List[Job]] = None,
                    trilayer_conditions: Optional[List[str]] = None) -> str:
    abl_jobs = list(abl_jobs or [])
    tri = list(trilayer_conditions or TRILAYER_CONDITIONS)
    main_total = sum(j.est_hours for j in jobs)
    abl_total = sum(j.est_hours for j in abl_jobs)
    total = main_total + abl_total
    n_all = len(jobs) + len(abl_jobs)
    by_model: Dict[str, List[Job]] = {}
    for j in jobs:
        by_model.setdefault(j.model, []).append(j)
    order = list(by_model)
    order.sort(key=lambda m: (m not in FAST_MODELS, sum(j.est_hours for j in by_model[m])))
    abl_conds = sorted({c for j in abl_jobs for cs in j.conditions.values() for c in cs},
                       key=lambda c: ABLATION_CONDITIONS.index(c) if c in ABLATION_CONDITIONS else 99)
    max_shard_h = max([j.est_hours for j in abl_jobs] or [0.0])
    smoke_lines = [f"  - `{d}`: `{' '.join(c)}`" for d, c in smoke.conditions.items()]
    lines = [
        "# Fase 3 — Manifesto do kit de jobs (`--ephemeral`)",
        "",
        "> Gerado por `scripts/generate_phase3_jobs.py`. Pré-registro **`v2 — FROZEN ✅`**",
        "> (aprovado pelo Gestor em 2026-12-10, `docs/PREREGISTRATION.md`). Submeter só após o",
        "> checklist §13.4 (sync + regeneração do minival LVIS no Sauron) e o smoke.",
        "",
        "Todos os jobs: `ephemeral: true` · `vram: 20` (B200 MIG 3g.90gb, sm_100) · `memory: 32g` ·",
        "`max_time: 4h` (smoke: `30m`, Regra 8) · `workspace: VisionModels` · `script: wrap_<id>.sh`.",
        "Resume por (modelo, dataset, condição, shard): reenviar o **mesmo yaml** continua de onde parou",
        "(preempção efêmera ou `max_time`). Saída: `results/phase3/<modelo>/<dataset>/<condição>/`.",
        "",
        "## Condições",
        "",
        f"**Matriz principal — LVIS minival federado + COCO val2017 ({len(conds)}):** `{' '.join(conds)}`",
        "",
        f"**Tri-Layer — Occluded/Separated COCO, oclusão REAL × degradação ({len(tri)}):** "
        f"`{' '.join(tri)}`  ",
        "(clean + 4 eixos de captura adversa na severidade média + 2 famílias compostas em `moderate`;",
        "decisão do Gestor #3). Métrica primária Tri-Layer: recall@IoU 0,75 (score ≥ 0,3), caixa e máscara.",
        "",
        f"**Bloco de ablação — COCO val2017 ({len(abl_conds)}; jobs `p3_<modelo>_{ABLATION_TAG}*`, "
        f"`--run-tag {ABLATION_TAG}`):** `{' '.join(abl_conds)}`  ",
        "- `occlusion:<tier>` — oclusão sintética *cut-paste object-aware* em toda instância com máscara",
        "  ≥ 32×32 px; razão visível alvo `light` > 0,75 · `moderate` 0,50–0,75 · `severe` < 0,50.",
        "  **Caixa** avaliada contra a caixa **amodal** (GT original); **máscara** contra",
        "  `M_vis = M_orig \\ ∪ oclusores` (gravada no cache por imagem, `gt_override`).",
        "- `resolution_native:<1..5>` — imagem reduzida (fator 2/3/4/6/8) entregue ao modelo **sem**",
        "  voltar à grade; GT (caixas × escala, máscaras por área ≥ 0,5) reescalado na avaliação.",
        f"- Shards dimensionados para ≤ ~{max_shard_h:.1f} GPU-h (estimado) cada, dentro de `max_time: 4h`.",
        "",
        "**Smoke (`job_p3_smoke.yaml`, 8 imgs/dataset, `max_time: 30m`):**",
        *smoke_lines,
        "",
        "## Ordem recomendada",
        "",
        "1. Checklist §13.4 no nó de login: `git pull` (auth temporária), **regerar o minival LVIS**",
        "   (`python scripts/fetch_datasets.py --root data` — negativas só oficiais; reusa os downloads),",
        "   `sh sauron_jobs/git_snapshot.sh`, `sauron submit -f <yaml> --dry-run`.",
        f"2. `{JOB_SUBDIR}/job_{smoke.id}.yaml` — {smoke.note}.",
        f"3. `{JOB_SUBDIR}/job_p3_latency.yaml` — RQ5 (latência fria/quente, p50/p95, VRAM pico) na B200.",
        "4. Modelos rápidos (inteiros), do mais barato ao mais caro: "
        + ", ".join(f"`{m}`" for m in order if m in FAST_MODELS) + ".",
        "5. Modelos particionados (shards em paralelo, sem cota): "
        + ", ".join(f"`{m}`" for m in order if m not in FAST_MODELS) + ".",
        f"6. Bloco de ablação (`p3_<modelo>_{ABLATION_TAG}*`), mesma ordem de modelos.",
        "7. Ao fim de cada modelo: métricas finais offline (sem GPU) a partir dos caches unidos dos shards",
        "   (`--skip-metrics` em TODOS os jobs de produção; só o smoke calcula métricas na GPU),",
        "   export HF privado + máquina local, limpeza (`< 100 GB`).",
        "",
        "## Jobs por modelo e estimativa de GPU-h",
        "",
        "### Matriz principal (LVIS + COCO × 37; Tri-Layer × 7)",
        "",
        "| modelo | grupo | jobs | GPU-h/job (est.) | envios esperados/job (4h) | imgs COCO | GPU-h total (est.) |",
        "|---|---|---|---|---|---|---|",
        *_model_rows(jobs),
        f"| **subtotal** | | **{len(jobs)}** | | | | **{main_total:.0f}** |",
        "",
        f"### Bloco de ablação (COCO × {len(abl_conds)}: oclusão sintética + `resolution_native`)",
        "",
        "| modelo | grupo | jobs | GPU-h/job (est.) | envios esperados/job (4h) | imgs COCO | GPU-h total (est.) |",
        "|---|---|---|---|---|---|---|",
        *_model_rows(abl_jobs),
        f"| **subtotal** | | **{len(abl_jobs)}** | | | | **{abl_total:.0f}** |",
        "",
        f"**Total do kit: {n_all} jobs da matriz + ablação (+ smoke + latência = {n_all + 2} yamls) · "
        f"≈ {total:.0f} GPU-h (est.)**",
        "",
        "Estimativa = n_imgs × Σ_condições (s/img medido na B200 + "
        f"{OVERHEAD_S:.2f} s de decode/degradação; {OVERHEAD_BY_AXIS['occlusion']:.2f} s p/ oclusão sintética). "
        "s/img: piloto (#5708/#5715) ou smoke (#5557, B1, APE);",
        "COCO (80 classes) escala o custo de modelos per-concept (SAM 3 ×5,3; APE/Grounded-SAM 2 ×1,5);",
        "`resolution_native` usa o mesmo s/img (conservador). SAM 3 em COCO: 2 000 imgs × 80 classes",
        "(decisão do Gestor #2, opção a — calibrar após o smoke).",
        "**São estimativas grosseiras**; o smoke e os 1ºs shards calibram os números reais.",
        "",
        "## Arquivos",
        "",
        f"- `job_{smoke.id}.yaml` (+ wrap/run) — smoke",
        "- `job_p3_latency.yaml` (+ wrap/run) — latência RQ5 (" + ", ".join(latency_models) + ")",
    ]
    lines += ["", "Cada `job_<id>.yaml` -> `wrap_<id>.sh` (2 linhas) -> `run_p3_<modelo>[_abl].sh <shard> <num_shards>`.", ""]
    lines += [f"- `job_{j.id}.yaml` — `{j.model}`{' (ablação)' if j.run_tag else ''} "
              f"shard {j.shard_idx}/{j.num_shards}, est. {j.est_hours:.1f} GPU-h"
              for j in jobs + abl_jobs]
    return "\n".join(lines) + "\n"


def render_latency_run(models: List[str], arch: str) -> str:
    return "\n".join([
        "#!/usr/bin/env bash",
        "# run_p3_latency.sh — Fase 3 / RQ5. Gerado por scripts/generate_phase3_jobs.py.",
        "set -euo pipefail",
        'echo "=== VisionModels · Fase 3 · latência · $(date -u +%FT%TZ) ==="',
        "set -a",
        "# shellcheck disable=SC1091",
        "[ -f .env ] && . ./.env",
        "set +a",
        "export PYTHONNOUSERSITE=1",
        f"export TORCH_CUDA_ARCH_LIST={arch}",
        "export WANDB_MODE=disabled",
        'export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"',
        'export YOLO_CONFIG_DIR="${HF_HOME}/ultralytics"',
        'mkdir -p "$YOLO_CONFIG_DIR"',
        'export APE_SRC="$HF_HOME/ape_src/APE-main"',
        "# shellcheck disable=SC1091",
        ". .venv/bin/activate",
        "python -u scripts/run_latency_benchmark.py \\",
        f"  --models {' '.join(models)} \\",
        "  --n 200 --warmup 10 --resume \\",
        "  --out results/phase3_latency/latency_b200.json",
        'echo "=== latência concluida -> results/phase3_latency/latency_b200.json ==="',
    ]) + "\n"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_kit(out: Path, jobs: List[Job], smoke: Job, conds: List[str], latency_models: List[str],
              arch: str, clean: bool = True, abl_jobs: Optional[List[Job]] = None,
              trilayer_conditions: Optional[List[str]] = None) -> List[Path]:
    if clean and out.exists():
        for p in out.iterdir():
            if p.is_file() and (p.suffix in (".yaml", ".sh") or p.name == "MANIFEST.md"):
                p.unlink()
    written = []
    runs_done = set()
    for j in [smoke] + jobs + list(abl_jobs or []):
        wrap = render_wrap(j)
        assert len(wrap) <= 4096, "wrapper excede 4096 chars (Diretriz §12)"
        files = [(f"job_{j.id}.yaml", render_yaml(j)), (f"wrap_{j.id}.sh", wrap)]
        if j.run_id not in runs_done:
            files.append((f"run_{j.run_id}.sh", render_run(j, arch)))
            runs_done.add(j.run_id)
        for name, text in files:
            _write(out / name, text); written.append(out / name)
    lat = Job(id="p3_latency", model=",".join(latency_models), shard_idx=0, num_shards=1,
              datasets=[], est_hours=2.0)
    for name, text in (("job_p3_latency.yaml", render_yaml(lat)), ("wrap_p3_latency.sh", render_wrap(lat)),
                       ("run_p3_latency.sh", render_latency_run(latency_models, arch))):
        _write(out / name, text); written.append(out / name)
    _write(out / "MANIFEST.md", render_manifest(jobs, smoke, conds, latency_models,
                                                abl_jobs, trilayer_conditions))
    written.append(out / "MANIFEST.md")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Gera o kit de jobs --ephemeral da Fase 3 (não submete)")
    ap.add_argument("--models-yaml", default=str(ROOT / "configs" / "models.yaml"))
    ap.add_argument("--benchmark-yaml", default=str(ROOT / "configs" / "benchmark.yaml"))
    ap.add_argument("--out", default=str(ROOT / JOB_SUBDIR))
    ap.add_argument("--target-hours", type=float, default=3.0, help="GPU-h alvo por shard (max_time 4h)")
    ap.add_argument("--max-shards", type=int, default=16)
    ap.add_argument("--trilayer-conditions", nargs="+", default=list(TRILAYER_CONDITIONS))
    ap.add_argument("--no-ablation", action="store_true",
                    help="não gera o bloco occlusion:* + resolution_native:* (COCO)")
    ap.add_argument("--only", nargs="+", default=None, help="restringe a estes modelos")
    ap.add_argument("--arch", default="10.0", help="TORCH_CUDA_ARCH_LIST (B200 = 10.0; V100 = 7.0)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    models_cfg, bench_cfg = load_configs(Path(args.models_yaml), Path(args.benchmark_yaml))
    conds = build_conditions(bench_cfg)
    jobs = plan_jobs(models_cfg, bench_cfg, args.target_hours, args.max_shards,
                     args.trilayer_conditions, args.only)
    abl_jobs = [] if args.no_ablation else plan_ablation_jobs(models_cfg, bench_cfg, args.target_hours, args.only)
    smoke = smoke_job(["yolo_world_s", "sam3"])
    latency_models = list(models_cfg["models"])
    tot = sum(j.est_hours for j in jobs + abl_jobs)
    print(f"{len(conds)} condições (+{len(args.trilayer_conditions)} Tri-Layer, +{len(ABLATION_CONDITIONS)} ablação) · "
          f"{len(jobs)} + {len(abl_jobs)} jobs · {tot:.0f} GPU-h (est.)")
    for j in jobs + abl_jobs:
        print(f"  {j.id:40s} {j.est_hours:6.1f} h")
    if args.dry_run:
        return
    written = write_kit(Path(args.out), jobs, smoke, conds, latency_models, args.arch,
                        abl_jobs=abl_jobs, trilayer_conditions=args.trilayer_conditions)
    print(f"[ok] {len(written)} arquivos em {args.out}")


if __name__ == "__main__":
    main()
