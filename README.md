# VisionModels

Benchmark de **robustez e confiabilidade** de modelos de **detecção e segmentação de
vocabulário aberto (OVOD/OVIS)** sob **degradação realista de captura** (mobile/AR/edge).
Estudo de nível A1 (alvo: **ICCV**; fallback: NeurIPS D&B).

- **Plano científico:** [`docs/PLANO_PESQUISA_A1.md`](docs/PLANO_PESQUISA_A1.md) (v3, aprovado pelo Gestor)
- **Pré-registro:** [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) (v1; fechar antes da Fase 3)
- **Orquestração (3 níveis):** [`handoff/PROTOCOL.md`](handoff/PROTOCOL.md)

## Estrutura

```
configs/            models.yaml (9 modelos núcleo) · benchmark.yaml (datasets, Trilhas A/B, seeds)
src/visionmodels/   degradation/ · models/ · eval/ · utils/
sauron_jobs/        kit Fase 0 (diag → venv → smoke) + git_snapshot/shim (Diretrizes Sauron)
scripts/            smoke_models.py
docs/               plano A1 + pré-registro
referencias/        estudo-piloto do colega (pipeline SpotAR)
sauron/             DIRETRIZES_SAURON.md (regras invioláveis do cluster)
```

## Fase 0 — Preparação (em andamento)

Kit pronto para revisão do Supervisor **antes** do primeiro `git clone` + `sauron submit --dry-run`:

1. `sauron_jobs/job_diag.yaml` — diagnóstico (GPU B200 `sm_100`, torch/CUDA, RAM, disco, HF_HOME, `.env`).
2. `sauron_jobs/job_venv.yaml` — `.venv` persistente protegendo o PyTorch Blackwell (`constraints.txt`).
3. `sauron_jobs/job_smoke.yaml` — carga + 1 forward por modelo; mede VRAM/RAM pico e s/img.

Todos os jobs são `--ephemeral` (custo 0 na cota), `script:` ≤ 4096 chars via wrapper, pico de
disco em `~/workspace/VisionModels` **< 100 GB**. Pesos vão para `HF_HOME` (nunca na pasta do projeto).

## Decisão metodológica de custo

Predições cruas (conf ≥ 0,01, top-100) são cacheadas **uma vez** (Parquet+zstd); métricas,
limiares, calibração e estatística são recomputados **sem GPU**. Imagens degradadas são
**geradas on-the-fly por (seed, receita)** — não cacheadas.
