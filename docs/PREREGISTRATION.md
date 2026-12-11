# Pré-registro Científico — VisionModels (v2)

> ## 🔴 Status: `v2 — READY TO FREEZE` — aguarda OK do Gestor para congelar antes do 1º job da Fase 3
>
> | Item | Valor |
> |---|---|
> | Versão | **v2** (2026-12-10) — substitui o `v1 — DRAFT` |
> | Commit de referência do código | `HEAD` de `main` que contém este arquivo (kit Fase 3 + loader Tri-Layer `.pkl`) |
> | Pré-condições verificadas | **12/12** checkpoints = **9/9** famílias validados na B200 `sm_100` (§3.1) · **4/4** datasets no Sauron com contagens reais (§4.1) |
> | Jobs da Fase 3 submetidos | **nenhum** (kit gerado em `sauron_jobs/phase3/`, **não** submetido) |
> | Decisões pendentes do Gestor | §9 (custo SAM 3 em COCO, condições Tri-Layer, negativas LVIS) |
> | Assinatura do Gestor | ☐ `________________________`  Data: `____/____/2026` |
>
> Ao assinar, o status passa a `v2 — FROZEN` e qualquer mudança em §1–§6 vira **emenda datada** (§8).

**Projeto:** VisionModels — Robustez e Confiabilidade de OVOD/OVIS sob Degradação Realista de Captura
**Documento-mãe:** `docs/PLANO_PESQUISA_A1.md` (v3, aprovado pelo Gestor 2026-12-07)
**Objetivo deste documento:** congelar, de forma objetiva e verificável, todas as decisões de desenho experimental **antes** de observar a matriz completa de resultados, de modo que a análise estatística seja **confirmatória** (e não exploratória *a posteriori*). Alterações após o fechamento exigem emenda datada e justificada (§8).

---

## 1. Perguntas de Pesquisa (RQs) — congeladas

- **RQ1 (transferência de ranking):** o ranking em dado limpo prediz o ranking sob degradação?
- **RQ2 (caixa vs. máscara):** a segmentação é mais/menos robusta que a detecção sob a mesma degradação?
- **RQ3 (confiabilidade):** como calibração e abstenção em consultas ausentes interagem com a degradação?
- **RQ4 (composta vs. isolada / IQA):** a degradação composta é super-aditiva, e qual IQA prediz melhor a queda?
- **RQ5 (fronteira de deploy):** qual a fronteira acurácia–robustez–latência por arquitetura e geração de GPU?

## 2. Hipóteses — direção, teste e critério de decisão

| H | Enunciado direcional | Métrica-alvo | Teste (§6) | Critério de suporte |
|---|---|---|---|---|
| **H1** | ViT mais robustos a corrupção fotométrica (iluminação, JPEG); CNN/híbridos perdem menos sob blur/resolução | `rPC` por eixo × família arquitetural | bootstrap BCa 10k em Δ`rPC`; Kendall-τ de ranking | IC95% de Δ exclui 0 **e** τ(limpo,degradado) < 0,8 |
| **H2** | `Boundary-AP` degrada mais rápido que `box-AP`/`mask-AP` de região sob defocus/motion | razão `rPC(Boundary)/rPC(region)` | bootstrap BCa 10k | IC95% da razão < 1 |
| **H3** | Degradação aumenta alucinação (↓`AUROC` presente/ausente); queda maior em modelos mal-calibrados no limpo | `AUROC` por severidade; corr. com `D-ECE` limpo | bootstrap BCa 10k em ΔAUROC; Spearman | ΔAUROC(sev5−limpo) IC95% < 0 **e** ρ(ΔAUROC, ECE_limpo) significativo |
| **H4** | Queda **super-aditiva** na trilha composta; **LPIPS** prediz ΔAP melhor que PSNR/SSIM | ΔmAP composta vs. soma isoladas; corr. IQA→ΔmAP | bootstrap BCa; comparação de |ρ| | ΔAP_composta > Σ ΔAP_isoladas (IC95%) **e** |ρ_LPIPS| > |ρ_PSNR|,|ρ_SSIM| |
| **H5** | Na latência fria, vantagem dos YOLOs desaparece; ViT pesados estouram V100/latência | latência fria p50; `mPC` | Wilcoxon + Holm (latência por execução) | latência fria(YOLO) ≥ latência fria(SAM 3) (Holm-sig.) |

**Hipótese nula geral:** ausência de diferença/efeito na direção enunciada. Testes **bilaterais**, α = 0,05 por família após correção (§6).

## 3. Modelos — lista FECHADA (9 no núcleo)

`sam3`, `owlv2` (base/large), `grounding_dino_base`, `mm_grounding_dino`, `omdet_turbo`, `yolo_world` (L/S), `yoloe` (L/S), `ape`, `grounded_sam2`. Especificação completa em `configs/models.yaml`.

- **Critério de inclusão:** pesos abertos (ou licença já obtida — SAM 3) + score de confiança contínuo nativo.
- **Exclusões pré-registradas:** Grounding DINO 1.5 Edge (API-only); Florence-2 e GLEE ficam como **reserva** (ampliação exige aprovação 🔴 do Gestor **após** a 1ª leva). Florence-2 não entra no núcleo por não ter score calibrado nativo (tokens autorregressivos).
- **Gate 0 (Fase 0):** modelos marcados `verify_phase0` em `models.yaml` devem carregar de `HF_HOME` e passar no smoke; falha → aciona plano B documentado, sem troca silenciosa.

### 3.1 Validação na B200 (Gate 0 fechado — 12/12 checkpoints, 9/9 famílias)

Hardware: NVIDIA B200 MIG `3g.90gb` (Blackwell `sm_100`), `torch 2.13.0+cu130`, `transformers 5.27.0`, `ultralytics 8.4.230`, BF16 + `inference_mode`. s/img = 1 imagem COCO (`000000000139.jpg`), batch 1, poucos prompts (smoke); SAM 3 também no piloto (LVIS federado, ~15 conceitos/img).

| Família | Checkpoint (`models.yaml`) | Job | s/img | VRAM pico |
|---|---|---|---|---|
| SAM 3 | `sam3` (`facebook/sam3`) | #5557 / piloto #5708 | 0,337 (smoke) · 1,95 (piloto, ~15 conceitos) | 3,9 GB |
| OWLv2 | `owlv2_base` | #5557 | 0,075 | 0,8 GB |
| OWLv2 | `owlv2_large` | #5557 | 0,259 | 2,0 GB |
| Grounding DINO | `grounding_dino_base` | #5557 / #5715 | 0,250 (piloto 0,20–0,36) | 1,7 GB |
| MM-Grounding-DINO | `mm_grounding_dino` (`..._large_all`) | smoke B1 | 0,321 | 7,0 GB |
| OmDet-Turbo | `omdet_turbo` | #5557 | 0,109 | 0,6 GB |
| YOLO-World v2 | `yolo_world_l` / `yolo_world_s` | smoke B1 | 0,013 / 0,011 | 0,27 / 0,11 GB |
| YOLOE (seg) | `yoloe_l` / `yoloe_s` | smoke B1 | 0,100 / 0,098 | 0,26 / 0,14 GB |
| APE | `ape` (APE-L_D, detectron2 `sm_100`) | smoke APE | 0,475 | 15,1 GB |
| Grounded-SAM 2 | `grounded_sam2` (MM-G-DINO + `sam2.1-hiera-large`) | smoke B1 | 0,692 | 7,9 GB |

**Correções de protocolo já incorporadas (antes de qualquer resultado da Fase 3):**
- **G-DINO (`98fff48`):** em `transformers 5.x` cada classe vai isolada (`text=[[...]]`, fallback para caption `" . "`); `text_threshold = max(0,25, conf)` (padrão oficial) e `threshold` = limiar de cache (0,01); casamento frase→categoria com prioridade para correspondência exata. Valores de `text_threshold` muito baixos fundiam frases e quebravam o casamento com as categorias.
- **Protocolo federado por imagem (`091afaf`):** em LVIS cada imagem é consultada só com `pos ∪ neg` (~15 classes), não com as 1203 — o índice do prompt local é mapeado de volta ao `category_id` real (`cat_id_space = dataset`).
- **Compat. `transformers 5.x`** (`e022316`, `e9b66b9`): `post_process_grounded_object_detection`, `threshold=`, tensores CUDA → NumPy (`to_numpy`).

## 4. Datasets e protocolo de consulta — fechados

4 datasets núcleo: **LVIS v1 minival (federado)**, **COCO val2017**, **Occluded COCO**, **Separated COCO**. COCO-O é **opcional sob gate 🔴**. Detalhes em `configs/benchmark.yaml`.

**Protocolo LVIS federado (crítico):** para cada imagem avalia-se o conjunto **`pos ∪ K neg`** — todas as categorias positivas anotadas na imagem mais **K = 12** categorias negativas amostradas deterministicamente (seed-mestre) do vocabulário (faixa pré-registrada 10–15). Isso evita > 200 M *forward passes* em modelos *per-concept* (SAM 3/APE) e torna a métrica de presença/ausência bem-definida. A amostragem de negativas é **fixada por seed** e idêntica entre modelos.

### 4.1 Contagens reais no Sauron (verificadas em 2026-12-10, `~/workspace/VisionModels/data`)

| Dataset | Arquivo | Imagens | Anotações / objetos | Classes | Métrica primária |
|---|---|---|---|---|---|
| COCO val2017 | `coco/annotations/instances_val2017.json` + `coco/val2017/` | **5 000** | **36 781** | 80 | AP (exaustivo, 80 classes) |
| LVIS v1 minival (federado) | `lvis/lvis_v1_minival_val2017.json` | **4 809** | **50 672** | 1 203 | AP federado (`pos ∪ neg`) + AP_r/c/f |
| Occluded COCO | `trilayer/occluded_coco.pkl` | **2 265** | **5 550** objetos | 79 | recall@IoU 0,75 |
| Separated COCO | `trilayer/separated_coco.pkl` | **1 988** | **3 522** objetos | 77 | recall@IoU 0,75 |

Todas as imagens vêm de COCO val2017 (0 faltantes). Pico de disco do projeto: 2,0 GB de dados.

### 4.2 Protocolo Tri-Layer (Occluded / Separated COCO) — congelado
- **Formato real dos `.pkl`:** `list` de registros `[file_name, class_name, aux_int, bbox, RLE]`; `bbox` é **xywh** no Occluded e **xyxy** no Separated (como no `CocoOccludedSeparatedMetric` do mmdet; verificado nos dados); RLE = máscara visível. `class_name` → `category_id` COCO via `instances_val2017.json` (fallback: tabela COCO-80).
- **GT parcial:** só os objetos oclusos/separados estão listados ⇒ AP **não** é a métrica primária (objetos não listados viram FP). Primária: **recall por objeto** — GT recuperado se há detecção da mesma classe com `score ≥ 0,3` e `IoU ≥ 0,75` (caixa; e máscara, para modelos com máscara). AP é reportado só como diagnóstico.
- **Vocabulário de consulta:** as 80 classes COCO (como um detector fechado do mmdet), nunca só as classes presentes (evita vocabulário-oráculo).
- **Condições:** só `clean` por padrão (é o eixo de oclusão **real**); cruzar com Trilha A/B é decisão do Gestor (§9).

### 4.3 Escala

**Escala:** LVIS minival 5k (preferencial; 4 809 imagens efetivas com GT em val2017). Redução para 2k estratificado é a **única** flexibilização permitida, decidida **após o smoke** por custo de GPU e registrada como emenda (§8) — nunca em função de resultados.

## 5. Protocolo de degradação — especificação exata

Todas as degradações são **determinísticas** por `seed = blake2b(master | image_id | axis | severity)`; imagens **não** são cacheadas. Parâmetros completos em `configs/benchmark.yaml`.

### 5.1 Trilha A (isolada, 5 severidades)
- **Oclusão:** real (Occluded/Separated COCO) + sintética *cut-paste object-aware* em 3 tiers por razão de área visível {>0,75; 0,50–0,75; <0,50}. **Regra de GT (congelada):** detecção avalia contra a **caixa amodal**; segmentação (`mask-AP`/`Boundary-AP`) avalia contra a **máscara visível `M_vis = M_orig \ M_oclusor`**.
- **Iluminação — pouca luz:** modelo **físico em RGB linear** (inversa do gamma → atenuação de exposição α ∈ {0,50; 0,30; 0,15; 0,08; 0,04} → ruído sensor Poisson-Gaussiano → gamma). **Não** usar `brightness` HSV do ImageNet-C.
- **Iluminação — superexposição:** ganho ∈ {1,5; 2,0; 3,0; 4,5; 6,0} + *clipping* + contraste.
- **Resolução:** down→up bicúbico, fator ∈ {2,3,4,6,8} (grade nativa) **+ ablação em resolução nativa** (GT reescalado) para separar interpolação de perda real.
- **Defocus blur:** kernel disco (ImageNet-C), 5 severidades.
- **Motion blur:** kernel linear direcional (ImageNet-C), 5 severidades.
- **JPEG (controle):** q ∈ {70,50,35,25,15}.

### 5.2 Trilha B (composta realista, 3 tiers)
- **Real-ESRGAN 2ª ordem** (2× blur→resize→ruído→JPEG + sinc) e **BSRGAN** (shuffle), com **faixas FIXAS de parâmetros por tier** (light/moderate/severe) — ver `benchmark.yaml`.
- **Proibido:** *rejection sampling* para atingir faixa-alvo de LPIPS (introduz viés de seleção por textura). IQA (PSNR/SSIM/LPIPS/NIQE) é **medida a posteriori** como covariável contínua, nunca como filtro.

## 6. Métricas e famílias estatísticas — congeladas

### 6.1 Métricas
- **Detecção:** `mAP@[.5:.95]`, `AP50`, `AP75`, `AP_S/M/L`, `AR`; LVIS `AP_rare/common/frequent`.
- **Segmentação:** `mask-AP`, `Boundary-AP`/Boundary-IoU; **`mask → tight bbox`** para comparação 1:1 com detectores puros.
- **Robustez:** `mPC`, `rPC`, curvas AP×severidade, Kendall-τ de ranking.
- **Confiabilidade:** `AUROC`/`AUPRC` (presença vs. ausência, score máximo da consulta); `D-ECE` (Küppers et al., CVPRW'20) para detecção/segmentação + `ECE` binário no nível de consulta; `t*` por **k-fold aninhado** com IC bootstrap.
- **Custo:** latência fria (re-encode de texto/consulta) vs. quente, p50/p95; FLOPs/VRAM. Protocolo fixo (`scripts/run_latency_benchmark.py`): vocabulário COCO-80, `n = 200` imagens COCO estratificadas (seed-mestre), batch 1, **warm-up = 10** descartado, *process-cold* (1ª chamada pós-`load`) registrado à parte; **fria** = `encode_text + predict` por execução, **quente** = `predict` com texto em cache, intercaladas; `cuda.synchronize` em cada medida; VRAM pico = `max_memory_allocated`. B200 MIG `3g.90gb` agora; V100 32 GB (`sm_70`, FP16/FP32) com o mesmo script quando disponível.
- **Secundária (apêndice):** top-1 `Acc@0.5/0.75` para continuidade com o piloto.

### 6.2 Famílias de testes (pré-registradas; correção dentro de cada família)
- **Família F1 — métricas de nível de dataset** (`mAP`, `mask-AP`, `Boundary-AP`, `mPC`, `rPC`, `AUROC`, `D-ECE`): **bootstrap pareado estratificado por imagem, BCa, 10 000 reamostragens** → IC95% por métrica e por Δ entre modelos/condições; teste pareado de permutação/bootstrap **bilateral**; correção **Holm-Bonferroni** (FWER) + **FDR-BH** reportado em paralelo. *(`mAP` é estatística agregada da curva PR global — não se aplica Wilcoxon sobre "AP por imagem".)*
- **Família F2 — métricas de nível de imagem/objeto** (F1@`t*`, `Acc` top-1, IoU/Boundary-IoU por objeto, latência por execução): **Wilcoxon signed-rank pareado** + **Holm-Bonferroni** + tamanho de efeito **Cliff's δ** / rank-biserial.
- **Família F3 — correlações IQA→ΔAP** (RQ4): Spearman/Pearson com IC bootstrap; comparação de |ρ| entre IQAs.

Cada hipótese H1–H5 mapeia a uma família e a um conjunto de comparações **enumerado antes da execução** (congelado neste documento + em `configs/benchmark.yaml`).

## 7. Reprodutibilidade
- Seed-mestre `20261207`; derivação determinística por amostra (§5).
- Caches crus (conf ≥ 0,01, top-100) em Parquet+zstd → todas as métricas, limiares, calibração e estatística recomputáveis **sem GPU**.
- Gerador de degradação versionado; manifestos de seed liberados; sem hospedar pixels.
- Código, configs e manifestos no repositório; checkpoints/caches espelhados em HF privado com SHA256.

### 7.1 Execução da Fase 3 (kit `sauron_jobs/phase3/`, gerado por `scripts/generate_phase3_jobs.py`)
- **Matriz:** 37 condições (1 limpa + 6 eixos × 5 severidades + 2 famílias × 3 tiers) em LVIS e COCO; Tri-Layer em `clean`. Modelos per-concept (SAM 3, APE) usam o subset COCO estratificado de **2 000** imagens (`benchmark.yaml`).
- **Jobs:** todos `ephemeral: true` (sem cota, preemptáveis), `vram: 20`, `memory: 32g`, `max_time: 4h`; modelos rápidos (YOLO-World, YOLOE, OWLv2-base, OmDet-Turbo) em 1 job inteiro; demais em shards `--shard-idx/--num-shards` (`--skip-metrics`: métricas finais recomputadas sem GPU dos caches unidos). Resume por (modelo, dataset, condição, shard).
- **Ordem:** smoke curto (30 min, Regra 8) → latência B200 → rápidos → particionados. Estimativa e lista completa em `sauron_jobs/phase3/MANIFEST.md`.

## 8. Controle de emendas
Qualquer alteração a §1–§6 após o fechamento é registrada aqui como **emenda datada** com (a) motivo, (b) se ocorreu antes/depois de ver resultados, (c) impacto nas hipóteses. A redução LVIS 5k→2k (§4) é a única flexibilização pré-autorizada, condicionada a custo (não a resultados).

| Data | Emenda | Antes de ver resultados? | Justificativa |
|---|---|---|---|
| 2026-12-10 | **v1 → v2 (pré-congelamento):** contagens reais dos 4 datasets (Separated COCO = 3 522 objetos, não 3 144); protocolo Tri-Layer por recall@IoU 0,75 (GT parcial) com vocabulário COCO-80; formato real dos `.pkl` (xywh/xyxy); Gate 0 fechado (12/12 checkpoints na B200); fixes G-DINO `98fff48` e federado por imagem `091afaf`; protocolo de latência fixado; plano de execução da Fase 3 | **Sim** — nenhum job da Fase 3 executado; só piloto exploratório (n = 200, Fase 2) | Alinhar o pré-registro aos dados e ao código reais antes do congelamento; nenhuma hipótese (§2) alterada |

## 9. Decisões pendentes do Gestor (🔴, antes do congelamento)

1. **Custo do SAM 3 em COCO (80 conceitos/img).** Estimativa grosseira do kit: ≈ 325 GPU-h só para SAM 3 (≈ 214 h no subset COCO de 2 000 imgs × 37 condições, ≈ 99 h em LVIS), de ≈ 623 GPU-h no total. Opções: (a) manter (jobs efêmeros, sem cota); (b) reduzir o subset COCO per-concept (ex.: 1 000); (c) em COCO, consultar `pos ∪ K neg` também para modelos per-concept (muda a métrica de COCO para federada nesses modelos). Recomendação: decidir após o smoke medir o s/img real com 80 conceitos.
2. **Condições no Tri-Layer:** só `clean` (padrão) vs. `clean` + subconjunto da Trilha A/B (oclusão × degradação).
3. **Negativas LVIS:** `scripts/fetch_datasets.py` substitui as `neg_category_ids` oficiais (verificadas como ausentes) por K = 12 amostradas de categorias não verificadas, e não exclui as positivas do sorteio. Uma categoria sorteada pode estar presente sem anotação (FP espúrio). Opções: (a) manter, documentando como limitação; (b) amostrar as K negativas **dentro** das `neg_category_ids` oficiais (preferível; exige regerar o JSON antes da Fase 3).
