# Fase 3 — Manifesto do kit de jobs (`--ephemeral`)

> Gerado por `scripts/generate_phase3_jobs.py`. Pré-registro **`v2 — FROZEN ✅`**
> (aprovado pelo Gestor em 2026-12-10, `docs/PREREGISTRATION.md`). Submeter só após o
> checklist §13.4 (sync + regeneração do minival LVIS no Sauron) e o smoke.

Todos os jobs: `ephemeral: true` · `vram: 20` (B200 MIG 3g.90gb, sm_100) · `memory: 32g` ·
`max_time: 4h` (smoke: `30m`, Regra 8) · `workspace: VisionModels` · `script: wrap_<id>.sh`.
Resume por (modelo, dataset, condição, shard): reenviar o **mesmo yaml** continua de onde parou
(preempção efêmera ou `max_time`). Saída: `results/phase3/<modelo>/<dataset>/<condição>/`.

## Condições

**Matriz principal — LVIS minival federado + COCO val2017 (37):** `clean low_light:1 low_light:2 low_light:3 low_light:4 low_light:5 overexposure:1 overexposure:2 overexposure:3 overexposure:4 overexposure:5 resolution:1 resolution:2 resolution:3 resolution:4 resolution:5 defocus_blur:1 defocus_blur:2 defocus_blur:3 defocus_blur:4 defocus_blur:5 motion_blur:1 motion_blur:2 motion_blur:3 motion_blur:4 motion_blur:5 jpeg:1 jpeg:2 jpeg:3 jpeg:4 jpeg:5 realesrgan:light realesrgan:moderate realesrgan:severe bsrgan:light bsrgan:moderate bsrgan:severe`

**Tri-Layer — Occluded/Separated COCO, oclusão REAL × degradação (7):** `clean low_light:3 defocus_blur:3 motion_blur:3 resolution:3 realesrgan:moderate bsrgan:moderate`  
(clean + 4 eixos de captura adversa na severidade média + 2 famílias compostas em `moderate`;
decisão do Gestor #3). Métrica primária Tri-Layer: recall@IoU 0,75 (score ≥ 0,3), caixa e máscara.

**Bloco de ablação — COCO val2017 (8; jobs `p3_<modelo>_abl*`, `--run-tag abl`):** `occlusion:light occlusion:moderate occlusion:severe resolution_native:1 resolution_native:2 resolution_native:3 resolution_native:4 resolution_native:5`  
- `occlusion:<tier>` — oclusão sintética *cut-paste object-aware* em toda instância com máscara
  ≥ 32×32 px; razão visível alvo `light` > 0,75 · `moderate` 0,50–0,75 · `severe` < 0,50.
  **Caixa** avaliada contra a caixa **amodal** (GT original); **máscara** contra
  `M_vis = M_orig \ ∪ oclusores` (gravada no cache por imagem, `gt_override`).
- `resolution_native:<1..5>` — imagem reduzida (fator 2/3/4/6/8) entregue ao modelo **sem**
  voltar à grade; GT (caixas × escala, máscaras por área ≥ 0,5) reescalado na avaliação.
- Shards dimensionados para ≤ ~2.9 GPU-h (estimado) cada, dentro de `max_time: 4h`.

**Smoke (`job_p3_smoke.yaml`, 8 imgs/dataset, `max_time: 30m`):**
  - `lvis_minival_federated`: `clean realesrgan:severe`
  - `coco_val2017`: `clean realesrgan:light occlusion:moderate resolution_native:3`
  - `occluded_coco`: `clean low_light:3`
  - `separated_coco`: `clean low_light:3`

## Ordem recomendada

1. Checklist §13.4 no nó de login: `git pull` (auth temporária), **regerar o minival LVIS**
   (`python scripts/fetch_datasets.py --root data` — negativas só oficiais; reusa os downloads),
   `sh sauron_jobs/git_snapshot.sh`, `sauron submit -f <yaml> --dry-run`.
2. `sauron_jobs/phase3/job_p3_smoke.yaml` — smoke curto (Regra 8): valida loaders .pkl, LVIS/COCO, oclusão sintética, resolution_native, runner e escrita antes da matriz.
3. `sauron_jobs/phase3/job_p3_latency.yaml` — RQ5 (latência fria/quente, p50/p95, VRAM pico) na B200.
4. Modelos rápidos (inteiros), do mais barato ao mais caro: `yolo_world_s`, `yolo_world_l`, `owlv2_base`, `yoloe_s`, `yoloe_l`, `omdet_turbo`.
5. Modelos particionados (shards em paralelo, sem cota): `grounding_dino_base`, `owlv2_large`, `mm_grounding_dino`, `ape`, `grounded_sam2`, `sam3`.
6. Bloco de ablação (`p3_<modelo>_abl*`), mesma ordem de modelos.
7. Ao fim de cada modelo: métricas finais offline (sem GPU) a partir dos caches unidos dos shards
   (`--skip-metrics` em TODOS os jobs de produção; só o smoke calcula métricas na GPU),
   export HF privado + máquina local, limpeza (`< 100 GB`).

## Jobs por modelo e estimativa de GPU-h

### Matriz principal (LVIS + COCO × 37; Tri-Layer × 7)

| modelo | grupo | jobs | GPU-h/job (est.) | envios esperados/job (4h) | imgs COCO | GPU-h total (est.) |
|---|---|---|---|---|---|---|
| `sam3` | particionado | 16 | 25.0 | 8 | 2000 | 399.3 |
| `owlv2_base` | rápido (inteiro) | 1 | 12.5 | 4 | 5000 | 12.5 |
| `owlv2_large` | particionado | 11 | 3.0 | 1 | 5000 | 32.6 |
| `grounding_dino_base` | particionado | 11 | 2.9 | 1 | 5000 | 31.6 |
| `mm_grounding_dino` | particionado | 14 | 2.8 | 1 | 5000 | 39.4 |
| `omdet_turbo` | rápido (inteiro) | 1 | 16.3 | 5 | 5000 | 16.3 |
| `yolo_world_l` | rápido (inteiro) | 1 | 5.8 | 2 | 5000 | 5.8 |
| `yolo_world_s` | rápido (inteiro) | 1 | 5.6 | 2 | 5000 | 5.6 |
| `yoloe_l` | rápido (inteiro) | 1 | 15.3 | 5 | 5000 | 15.3 |
| `yoloe_s` | rápido (inteiro) | 1 | 15.1 | 5 | 5000 | 15.1 |
| `ape` | particionado | 16 | 2.9 | 1 | 2000 | 47.1 |
| `grounded_sam2` | particionado | 16 | 6.3 | 2 | 5000 | 100.5 |
| **subtotal** | | **90** | | | | **721** |

### Bloco de ablação (COCO × 8: oclusão sintética + `resolution_native`)

| modelo | grupo | jobs | GPU-h/job (est.) | envios esperados/job (4h) | imgs COCO | GPU-h total (est.) |
|---|---|---|---|---|---|---|
| `sam3` | particionado | 16 | 2.9 | 1 | 2000 | 46.5 |
| `owlv2_base` | rápido (inteiro) | 1 | 1.5 | 1 | 5000 | 1.5 |
| `owlv2_large` | particionado | 2 | 1.8 | 1 | 5000 | 3.6 |
| `grounding_dino_base` | particionado | 2 | 1.7 | 1 | 5000 | 3.5 |
| `mm_grounding_dino` | particionado | 2 | 2.1 | 1 | 5000 | 4.3 |
| `omdet_turbo` | rápido (inteiro) | 1 | 1.9 | 1 | 5000 | 1.9 |
| `yolo_world_l` | rápido (inteiro) | 1 | 0.8 | 1 | 5000 | 0.8 |
| `yolo_world_s` | rápido (inteiro) | 1 | 0.8 | 1 | 5000 | 0.8 |
| `yoloe_l` | rápido (inteiro) | 1 | 1.8 | 1 | 5000 | 1.8 |
| `yoloe_s` | rápido (inteiro) | 1 | 1.8 | 1 | 5000 | 1.8 |
| `ape` | particionado | 2 | 1.7 | 1 | 2000 | 3.4 |
| `grounded_sam2` | particionado | 5 | 2.4 | 1 | 5000 | 12.2 |
| **subtotal** | | **35** | | | | **82** |

**Total do kit: 125 jobs da matriz + ablação (+ smoke + latência = 127 yamls) · ≈ 803 GPU-h (est.)**

Estimativa = n_imgs × Σ_condições (s/img medido na B200 + 0.04 s de decode/degradação; 0.10 s p/ oclusão sintética). s/img: piloto (#5708/#5715) ou smoke (#5557, B1, APE);
COCO (80 classes) escala o custo de modelos per-concept (SAM 3 ×5,3; APE/Grounded-SAM 2 ×1,5);
`resolution_native` usa o mesmo s/img (conservador). SAM 3 em COCO: 2 000 imgs × 80 classes
(decisão do Gestor #2, opção a — calibrar após o smoke).
**São estimativas grosseiras**; o smoke e os 1ºs shards calibram os números reais.

## Arquivos

- `job_p3_smoke.yaml` (+ wrap/run) — smoke
- `job_p3_latency.yaml` (+ wrap/run) — latência RQ5 (sam3, owlv2_base, owlv2_large, grounding_dino_base, mm_grounding_dino, omdet_turbo, yolo_world_l, yolo_world_s, yoloe_l, yoloe_s, ape, grounded_sam2)

Cada `job_<id>.yaml` -> `wrap_<id>.sh` (2 linhas) -> `run_p3_<modelo>[_abl].sh <shard> <num_shards>`.

- `job_p3_sam3_s00of16.yaml` — `sam3` shard 0/16, est. 25.0 GPU-h
- `job_p3_sam3_s01of16.yaml` — `sam3` shard 1/16, est. 25.0 GPU-h
- `job_p3_sam3_s02of16.yaml` — `sam3` shard 2/16, est. 25.0 GPU-h
- `job_p3_sam3_s03of16.yaml` — `sam3` shard 3/16, est. 25.0 GPU-h
- `job_p3_sam3_s04of16.yaml` — `sam3` shard 4/16, est. 25.0 GPU-h
- `job_p3_sam3_s05of16.yaml` — `sam3` shard 5/16, est. 25.0 GPU-h
- `job_p3_sam3_s06of16.yaml` — `sam3` shard 6/16, est. 25.0 GPU-h
- `job_p3_sam3_s07of16.yaml` — `sam3` shard 7/16, est. 25.0 GPU-h
- `job_p3_sam3_s08of16.yaml` — `sam3` shard 8/16, est. 25.0 GPU-h
- `job_p3_sam3_s09of16.yaml` — `sam3` shard 9/16, est. 25.0 GPU-h
- `job_p3_sam3_s10of16.yaml` — `sam3` shard 10/16, est. 25.0 GPU-h
- `job_p3_sam3_s11of16.yaml` — `sam3` shard 11/16, est. 25.0 GPU-h
- `job_p3_sam3_s12of16.yaml` — `sam3` shard 12/16, est. 25.0 GPU-h
- `job_p3_sam3_s13of16.yaml` — `sam3` shard 13/16, est. 25.0 GPU-h
- `job_p3_sam3_s14of16.yaml` — `sam3` shard 14/16, est. 25.0 GPU-h
- `job_p3_sam3_s15of16.yaml` — `sam3` shard 15/16, est. 25.0 GPU-h
- `job_p3_owlv2_base.yaml` — `owlv2_base` shard 0/1, est. 12.5 GPU-h
- `job_p3_owlv2_large_s00of11.yaml` — `owlv2_large` shard 0/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s01of11.yaml` — `owlv2_large` shard 1/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s02of11.yaml` — `owlv2_large` shard 2/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s03of11.yaml` — `owlv2_large` shard 3/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s04of11.yaml` — `owlv2_large` shard 4/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s05of11.yaml` — `owlv2_large` shard 5/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s06of11.yaml` — `owlv2_large` shard 6/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s07of11.yaml` — `owlv2_large` shard 7/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s08of11.yaml` — `owlv2_large` shard 8/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s09of11.yaml` — `owlv2_large` shard 9/11, est. 3.0 GPU-h
- `job_p3_owlv2_large_s10of11.yaml` — `owlv2_large` shard 10/11, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s00of11.yaml` — `grounding_dino_base` shard 0/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s01of11.yaml` — `grounding_dino_base` shard 1/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s02of11.yaml` — `grounding_dino_base` shard 2/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s03of11.yaml` — `grounding_dino_base` shard 3/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s04of11.yaml` — `grounding_dino_base` shard 4/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s05of11.yaml` — `grounding_dino_base` shard 5/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s06of11.yaml` — `grounding_dino_base` shard 6/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s07of11.yaml` — `grounding_dino_base` shard 7/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s08of11.yaml` — `grounding_dino_base` shard 8/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s09of11.yaml` — `grounding_dino_base` shard 9/11, est. 2.9 GPU-h
- `job_p3_grounding_dino_base_s10of11.yaml` — `grounding_dino_base` shard 10/11, est. 2.9 GPU-h
- `job_p3_mm_grounding_dino_s00of14.yaml` — `mm_grounding_dino` shard 0/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s01of14.yaml` — `mm_grounding_dino` shard 1/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s02of14.yaml` — `mm_grounding_dino` shard 2/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s03of14.yaml` — `mm_grounding_dino` shard 3/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s04of14.yaml` — `mm_grounding_dino` shard 4/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s05of14.yaml` — `mm_grounding_dino` shard 5/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s06of14.yaml` — `mm_grounding_dino` shard 6/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s07of14.yaml` — `mm_grounding_dino` shard 7/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s08of14.yaml` — `mm_grounding_dino` shard 8/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s09of14.yaml` — `mm_grounding_dino` shard 9/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s10of14.yaml` — `mm_grounding_dino` shard 10/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s11of14.yaml` — `mm_grounding_dino` shard 11/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s12of14.yaml` — `mm_grounding_dino` shard 12/14, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s13of14.yaml` — `mm_grounding_dino` shard 13/14, est. 2.8 GPU-h
- `job_p3_omdet_turbo.yaml` — `omdet_turbo` shard 0/1, est. 16.3 GPU-h
- `job_p3_yolo_world_l.yaml` — `yolo_world_l` shard 0/1, est. 5.8 GPU-h
- `job_p3_yolo_world_s.yaml` — `yolo_world_s` shard 0/1, est. 5.6 GPU-h
- `job_p3_yoloe_l.yaml` — `yoloe_l` shard 0/1, est. 15.3 GPU-h
- `job_p3_yoloe_s.yaml` — `yoloe_s` shard 0/1, est. 15.1 GPU-h
- `job_p3_ape_s00of16.yaml` — `ape` shard 0/16, est. 2.9 GPU-h
- `job_p3_ape_s01of16.yaml` — `ape` shard 1/16, est. 2.9 GPU-h
- `job_p3_ape_s02of16.yaml` — `ape` shard 2/16, est. 2.9 GPU-h
- `job_p3_ape_s03of16.yaml` — `ape` shard 3/16, est. 2.9 GPU-h
- `job_p3_ape_s04of16.yaml` — `ape` shard 4/16, est. 2.9 GPU-h
- `job_p3_ape_s05of16.yaml` — `ape` shard 5/16, est. 2.9 GPU-h
- `job_p3_ape_s06of16.yaml` — `ape` shard 6/16, est. 2.9 GPU-h
- `job_p3_ape_s07of16.yaml` — `ape` shard 7/16, est. 2.9 GPU-h
- `job_p3_ape_s08of16.yaml` — `ape` shard 8/16, est. 2.9 GPU-h
- `job_p3_ape_s09of16.yaml` — `ape` shard 9/16, est. 2.9 GPU-h
- `job_p3_ape_s10of16.yaml` — `ape` shard 10/16, est. 2.9 GPU-h
- `job_p3_ape_s11of16.yaml` — `ape` shard 11/16, est. 2.9 GPU-h
- `job_p3_ape_s12of16.yaml` — `ape` shard 12/16, est. 2.9 GPU-h
- `job_p3_ape_s13of16.yaml` — `ape` shard 13/16, est. 2.9 GPU-h
- `job_p3_ape_s14of16.yaml` — `ape` shard 14/16, est. 2.9 GPU-h
- `job_p3_ape_s15of16.yaml` — `ape` shard 15/16, est. 2.9 GPU-h
- `job_p3_grounded_sam2_s00of16.yaml` — `grounded_sam2` shard 0/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s01of16.yaml` — `grounded_sam2` shard 1/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s02of16.yaml` — `grounded_sam2` shard 2/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s03of16.yaml` — `grounded_sam2` shard 3/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s04of16.yaml` — `grounded_sam2` shard 4/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s05of16.yaml` — `grounded_sam2` shard 5/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s06of16.yaml` — `grounded_sam2` shard 6/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s07of16.yaml` — `grounded_sam2` shard 7/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s08of16.yaml` — `grounded_sam2` shard 8/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s09of16.yaml` — `grounded_sam2` shard 9/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s10of16.yaml` — `grounded_sam2` shard 10/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s11of16.yaml` — `grounded_sam2` shard 11/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s12of16.yaml` — `grounded_sam2` shard 12/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s13of16.yaml` — `grounded_sam2` shard 13/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s14of16.yaml` — `grounded_sam2` shard 14/16, est. 6.3 GPU-h
- `job_p3_grounded_sam2_s15of16.yaml` — `grounded_sam2` shard 15/16, est. 6.3 GPU-h
- `job_p3_sam3_abl_s00of16.yaml` — `sam3` (ablação) shard 0/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s01of16.yaml` — `sam3` (ablação) shard 1/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s02of16.yaml` — `sam3` (ablação) shard 2/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s03of16.yaml` — `sam3` (ablação) shard 3/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s04of16.yaml` — `sam3` (ablação) shard 4/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s05of16.yaml` — `sam3` (ablação) shard 5/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s06of16.yaml` — `sam3` (ablação) shard 6/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s07of16.yaml` — `sam3` (ablação) shard 7/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s08of16.yaml` — `sam3` (ablação) shard 8/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s09of16.yaml` — `sam3` (ablação) shard 9/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s10of16.yaml` — `sam3` (ablação) shard 10/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s11of16.yaml` — `sam3` (ablação) shard 11/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s12of16.yaml` — `sam3` (ablação) shard 12/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s13of16.yaml` — `sam3` (ablação) shard 13/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s14of16.yaml` — `sam3` (ablação) shard 14/16, est. 2.9 GPU-h
- `job_p3_sam3_abl_s15of16.yaml` — `sam3` (ablação) shard 15/16, est. 2.9 GPU-h
- `job_p3_owlv2_base_abl.yaml` — `owlv2_base` (ablação) shard 0/1, est. 1.5 GPU-h
- `job_p3_owlv2_large_abl_s00of02.yaml` — `owlv2_large` (ablação) shard 0/2, est. 1.8 GPU-h
- `job_p3_owlv2_large_abl_s01of02.yaml` — `owlv2_large` (ablação) shard 1/2, est. 1.8 GPU-h
- `job_p3_grounding_dino_base_abl_s00of02.yaml` — `grounding_dino_base` (ablação) shard 0/2, est. 1.7 GPU-h
- `job_p3_grounding_dino_base_abl_s01of02.yaml` — `grounding_dino_base` (ablação) shard 1/2, est. 1.7 GPU-h
- `job_p3_mm_grounding_dino_abl_s00of02.yaml` — `mm_grounding_dino` (ablação) shard 0/2, est. 2.1 GPU-h
- `job_p3_mm_grounding_dino_abl_s01of02.yaml` — `mm_grounding_dino` (ablação) shard 1/2, est. 2.1 GPU-h
- `job_p3_omdet_turbo_abl.yaml` — `omdet_turbo` (ablação) shard 0/1, est. 1.9 GPU-h
- `job_p3_yolo_world_l_abl.yaml` — `yolo_world_l` (ablação) shard 0/1, est. 0.8 GPU-h
- `job_p3_yolo_world_s_abl.yaml` — `yolo_world_s` (ablação) shard 0/1, est. 0.8 GPU-h
- `job_p3_yoloe_l_abl.yaml` — `yoloe_l` (ablação) shard 0/1, est. 1.8 GPU-h
- `job_p3_yoloe_s_abl.yaml` — `yoloe_s` (ablação) shard 0/1, est. 1.8 GPU-h
- `job_p3_ape_abl_s00of02.yaml` — `ape` (ablação) shard 0/2, est. 1.7 GPU-h
- `job_p3_ape_abl_s01of02.yaml` — `ape` (ablação) shard 1/2, est. 1.7 GPU-h
- `job_p3_grounded_sam2_abl_s00of05.yaml` — `grounded_sam2` (ablação) shard 0/5, est. 2.4 GPU-h
- `job_p3_grounded_sam2_abl_s01of05.yaml` — `grounded_sam2` (ablação) shard 1/5, est. 2.4 GPU-h
- `job_p3_grounded_sam2_abl_s02of05.yaml` — `grounded_sam2` (ablação) shard 2/5, est. 2.4 GPU-h
- `job_p3_grounded_sam2_abl_s03of05.yaml` — `grounded_sam2` (ablação) shard 3/5, est. 2.4 GPU-h
- `job_p3_grounded_sam2_abl_s04of05.yaml` — `grounded_sam2` (ablação) shard 4/5, est. 2.4 GPU-h
