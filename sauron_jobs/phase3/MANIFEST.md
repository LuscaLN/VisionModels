# Fase 3 — Manifesto do kit de jobs (`--ephemeral`)

> Gerado por `scripts/generate_phase3_jobs.py`. **NÃO submeter antes do congelamento do
> pré-registro v2 pelo Gestor** (`docs/PREREGISTRATION.md`).

Todos os jobs: `ephemeral: true` · `vram: 20` (B200 MIG 3g.90gb, sm_100) · `memory: 32g` ·
`max_time: 4h` (smoke: `30m`, Regra 8) · `workspace: VisionModels` · `script: wrap_<id>.sh`.
Resume por (modelo, dataset, condição, shard): reenviar o **mesmo yaml** continua de onde parou
(preempção efêmera ou `max_time`). Saída: `results/phase3/<modelo>/<dataset>/<condição>/`.

**Condições (37):** `clean low_light:1 low_light:2 low_light:3 low_light:4 low_light:5 overexposure:1 overexposure:2 overexposure:3 overexposure:4 overexposure:5 resolution:1 resolution:2 resolution:3 resolution:4 resolution:5 defocus_blur:1 defocus_blur:2 defocus_blur:3 defocus_blur:4 defocus_blur:5 motion_blur:1 motion_blur:2 motion_blur:3 motion_blur:4 motion_blur:5 jpeg:1 jpeg:2 jpeg:3 jpeg:4 jpeg:5 realesrgan:light realesrgan:moderate realesrgan:severe bsrgan:light bsrgan:moderate bsrgan:severe`  
Occluded/Separated COCO (eixo de oclusão REAL): só `clean` por padrão (`--trilayer-conditions`).
Métrica primária Tri-Layer: recall@IoU 0,75 (score ≥ 0,3), caixa e máscara.

## Ordem recomendada

1. Checklist §13.4 no nó de login: `git pull` (auth temporária), `sh sauron_jobs/git_snapshot.sh`,
   `sauron submit -f <yaml> --dry-run`.
2. `sauron_jobs/phase3/job_p3_smoke.yaml` — smoke curto (Regra 8): valida loaders .pkl, runner e escrita antes da matriz.
3. `sauron_jobs/phase3/job_p3_latency.yaml` — RQ5 (latência fria/quente, p50/p95, VRAM pico) na B200.
4. Modelos rápidos (inteiros), do mais barato ao mais caro: `yolo_world_s`, `yolo_world_l`, `owlv2_base`, `yoloe_s`, `yoloe_l`, `omdet_turbo`.
5. Modelos particionados (shards em paralelo, sem cota): `grounding_dino_base`, `owlv2_large`, `mm_grounding_dino`, `ape`, `grounded_sam2`, `sam3`.
6. Ao fim de cada modelo: métricas finais offline (sem GPU) a partir dos caches unidos dos shards
   (`--skip-metrics` nos jobs particionados), export HF privado + máquina local, limpeza (`< 100 GB`).

## Jobs por modelo e estimativa de GPU-h

| modelo | grupo | jobs | GPU-h/job (est.) | envios esperados/job (4h) | imgs COCO | GPU-h total (est.) |
|---|---|---|---|---|---|---|
| `sam3` | particionado | 16 | 20.3 | 6 | 2000 | 325.3 |
| `owlv2_base` | rápido (inteiro) | 1 | 11.7 | 4 | 5000 | 11.7 |
| `owlv2_large` | particionado | 11 | 2.8 | 1 | 5000 | 30.5 |
| `grounding_dino_base` | particionado | 10 | 3.0 | 1 | 5000 | 29.6 |
| `mm_grounding_dino` | particionado | 13 | 2.8 | 1 | 5000 | 36.8 |
| `omdet_turbo` | rápido (inteiro) | 1 | 15.2 | 5 | 5000 | 15.2 |
| `yolo_world_l` | rápido (inteiro) | 1 | 5.4 | 2 | 5000 | 5.4 |
| `yolo_world_s` | rápido (inteiro) | 1 | 5.2 | 2 | 5000 | 5.2 |
| `yoloe_l` | rápido (inteiro) | 1 | 14.3 | 5 | 5000 | 14.3 |
| `yoloe_s` | rápido (inteiro) | 1 | 14.1 | 5 | 5000 | 14.1 |
| `ape` | particionado | 14 | 3.0 | 1 | 2000 | 41.8 |
| `grounded_sam2` | particionado | 16 | 5.8 | 2 | 5000 | 92.9 |
| **total** | | **86** | | | | **623** |

Estimativa = n_imgs × n_condições × (s/img medido na B200 + 0.04 s de decode/degradação). s/img: piloto (#5708/#5715) ou smoke (#5557, B1, APE);
COCO (80 classes) escala o custo de modelos per-concept (SAM 3 ×5,3; APE/Grounded-SAM 2 ×1,5).
**São estimativas grosseiras**; o smoke e os 1ºs shards calibram os números reais.

## Arquivos

- `job_p3_smoke.yaml` (+ wrap/run) — smoke
- `job_p3_latency.yaml` (+ wrap/run) — latência RQ5 (sam3, owlv2_base, owlv2_large, grounding_dino_base, mm_grounding_dino, omdet_turbo, yolo_world_l, yolo_world_s, yoloe_l, yoloe_s, ape, grounded_sam2)

Cada `job_<id>.yaml` -> `wrap_<id>.sh` (2 linhas) -> `run_p3_<modelo>.sh <shard> <num_shards>`.

- `job_p3_sam3_s00of16.yaml` — `sam3` shard 0/16, est. 20.3 GPU-h
- `job_p3_sam3_s01of16.yaml` — `sam3` shard 1/16, est. 20.3 GPU-h
- `job_p3_sam3_s02of16.yaml` — `sam3` shard 2/16, est. 20.3 GPU-h
- `job_p3_sam3_s03of16.yaml` — `sam3` shard 3/16, est. 20.3 GPU-h
- `job_p3_sam3_s04of16.yaml` — `sam3` shard 4/16, est. 20.3 GPU-h
- `job_p3_sam3_s05of16.yaml` — `sam3` shard 5/16, est. 20.3 GPU-h
- `job_p3_sam3_s06of16.yaml` — `sam3` shard 6/16, est. 20.3 GPU-h
- `job_p3_sam3_s07of16.yaml` — `sam3` shard 7/16, est. 20.3 GPU-h
- `job_p3_sam3_s08of16.yaml` — `sam3` shard 8/16, est. 20.3 GPU-h
- `job_p3_sam3_s09of16.yaml` — `sam3` shard 9/16, est. 20.3 GPU-h
- `job_p3_sam3_s10of16.yaml` — `sam3` shard 10/16, est. 20.3 GPU-h
- `job_p3_sam3_s11of16.yaml` — `sam3` shard 11/16, est. 20.3 GPU-h
- `job_p3_sam3_s12of16.yaml` — `sam3` shard 12/16, est. 20.3 GPU-h
- `job_p3_sam3_s13of16.yaml` — `sam3` shard 13/16, est. 20.3 GPU-h
- `job_p3_sam3_s14of16.yaml` — `sam3` shard 14/16, est. 20.3 GPU-h
- `job_p3_sam3_s15of16.yaml` — `sam3` shard 15/16, est. 20.3 GPU-h
- `job_p3_owlv2_base.yaml` — `owlv2_base` shard 0/1, est. 11.7 GPU-h
- `job_p3_owlv2_large_s00of11.yaml` — `owlv2_large` shard 0/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s01of11.yaml` — `owlv2_large` shard 1/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s02of11.yaml` — `owlv2_large` shard 2/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s03of11.yaml` — `owlv2_large` shard 3/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s04of11.yaml` — `owlv2_large` shard 4/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s05of11.yaml` — `owlv2_large` shard 5/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s06of11.yaml` — `owlv2_large` shard 6/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s07of11.yaml` — `owlv2_large` shard 7/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s08of11.yaml` — `owlv2_large` shard 8/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s09of11.yaml` — `owlv2_large` shard 9/11, est. 2.8 GPU-h
- `job_p3_owlv2_large_s10of11.yaml` — `owlv2_large` shard 10/11, est. 2.8 GPU-h
- `job_p3_grounding_dino_base_s00of10.yaml` — `grounding_dino_base` shard 0/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s01of10.yaml` — `grounding_dino_base` shard 1/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s02of10.yaml` — `grounding_dino_base` shard 2/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s03of10.yaml` — `grounding_dino_base` shard 3/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s04of10.yaml` — `grounding_dino_base` shard 4/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s05of10.yaml` — `grounding_dino_base` shard 5/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s06of10.yaml` — `grounding_dino_base` shard 6/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s07of10.yaml` — `grounding_dino_base` shard 7/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s08of10.yaml` — `grounding_dino_base` shard 8/10, est. 3.0 GPU-h
- `job_p3_grounding_dino_base_s09of10.yaml` — `grounding_dino_base` shard 9/10, est. 3.0 GPU-h
- `job_p3_mm_grounding_dino_s00of13.yaml` — `mm_grounding_dino` shard 0/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s01of13.yaml` — `mm_grounding_dino` shard 1/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s02of13.yaml` — `mm_grounding_dino` shard 2/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s03of13.yaml` — `mm_grounding_dino` shard 3/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s04of13.yaml` — `mm_grounding_dino` shard 4/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s05of13.yaml` — `mm_grounding_dino` shard 5/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s06of13.yaml` — `mm_grounding_dino` shard 6/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s07of13.yaml` — `mm_grounding_dino` shard 7/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s08of13.yaml` — `mm_grounding_dino` shard 8/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s09of13.yaml` — `mm_grounding_dino` shard 9/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s10of13.yaml` — `mm_grounding_dino` shard 10/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s11of13.yaml` — `mm_grounding_dino` shard 11/13, est. 2.8 GPU-h
- `job_p3_mm_grounding_dino_s12of13.yaml` — `mm_grounding_dino` shard 12/13, est. 2.8 GPU-h
- `job_p3_omdet_turbo.yaml` — `omdet_turbo` shard 0/1, est. 15.2 GPU-h
- `job_p3_yolo_world_l.yaml` — `yolo_world_l` shard 0/1, est. 5.4 GPU-h
- `job_p3_yolo_world_s.yaml` — `yolo_world_s` shard 0/1, est. 5.2 GPU-h
- `job_p3_yoloe_l.yaml` — `yoloe_l` shard 0/1, est. 14.3 GPU-h
- `job_p3_yoloe_s.yaml` — `yoloe_s` shard 0/1, est. 14.1 GPU-h
- `job_p3_ape_s00of14.yaml` — `ape` shard 0/14, est. 3.0 GPU-h
- `job_p3_ape_s01of14.yaml` — `ape` shard 1/14, est. 3.0 GPU-h
- `job_p3_ape_s02of14.yaml` — `ape` shard 2/14, est. 3.0 GPU-h
- `job_p3_ape_s03of14.yaml` — `ape` shard 3/14, est. 3.0 GPU-h
- `job_p3_ape_s04of14.yaml` — `ape` shard 4/14, est. 3.0 GPU-h
- `job_p3_ape_s05of14.yaml` — `ape` shard 5/14, est. 3.0 GPU-h
- `job_p3_ape_s06of14.yaml` — `ape` shard 6/14, est. 3.0 GPU-h
- `job_p3_ape_s07of14.yaml` — `ape` shard 7/14, est. 3.0 GPU-h
- `job_p3_ape_s08of14.yaml` — `ape` shard 8/14, est. 3.0 GPU-h
- `job_p3_ape_s09of14.yaml` — `ape` shard 9/14, est. 3.0 GPU-h
- `job_p3_ape_s10of14.yaml` — `ape` shard 10/14, est. 3.0 GPU-h
- `job_p3_ape_s11of14.yaml` — `ape` shard 11/14, est. 3.0 GPU-h
- `job_p3_ape_s12of14.yaml` — `ape` shard 12/14, est. 3.0 GPU-h
- `job_p3_ape_s13of14.yaml` — `ape` shard 13/14, est. 3.0 GPU-h
- `job_p3_grounded_sam2_s00of16.yaml` — `grounded_sam2` shard 0/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s01of16.yaml` — `grounded_sam2` shard 1/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s02of16.yaml` — `grounded_sam2` shard 2/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s03of16.yaml` — `grounded_sam2` shard 3/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s04of16.yaml` — `grounded_sam2` shard 4/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s05of16.yaml` — `grounded_sam2` shard 5/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s06of16.yaml` — `grounded_sam2` shard 6/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s07of16.yaml` — `grounded_sam2` shard 7/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s08of16.yaml` — `grounded_sam2` shard 8/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s09of16.yaml` — `grounded_sam2` shard 9/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s10of16.yaml` — `grounded_sam2` shard 10/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s11of16.yaml` — `grounded_sam2` shard 11/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s12of16.yaml` — `grounded_sam2` shard 12/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s13of16.yaml` — `grounded_sam2` shard 13/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s14of16.yaml` — `grounded_sam2` shard 14/16, est. 5.8 GPU-h
- `job_p3_grounded_sam2_s15of16.yaml` — `grounded_sam2` shard 15/16, est. 5.8 GPU-h
