# Pré-registro Científico — VisionModels (v1)

**Projeto:** VisionModels — Robustez e Confiabilidade de OVOD/OVIS sob Degradação Realista de Captura
**Documento-mãe:** `docs/PLANO_PESQUISA_A1.md` (v3, aprovado pelo Gestor 2026-12-07)
**Status:** `v1 — DRAFT` (deve ser fechado e aprovado **antes da Fase 3**; `handoff/PROTOCOL.md` → Regras Específicas).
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

## 4. Datasets e protocolo de consulta — fechados

4 datasets núcleo: **LVIS v1 minival (federado)**, **COCO val2017**, **Occluded COCO**, **Separated COCO**. COCO-O é **opcional sob gate 🔴**. Detalhes em `configs/benchmark.yaml`.

**Protocolo LVIS federado (crítico):** para cada imagem avalia-se o conjunto **`pos ∪ K neg`** — todas as categorias positivas anotadas na imagem mais **K = 12** categorias negativas amostradas deterministicamente (seed-mestre) do vocabulário (faixa pré-registrada 10–15). Isso evita > 200 M *forward passes* em modelos *per-concept* (SAM 3/APE) e torna a métrica de presença/ausência bem-definida. A amostragem de negativas é **fixada por seed** e idêntica entre modelos.

**Escala:** LVIS minival 5k (preferencial). Redução para 2k estratificado é a **única** flexibilização permitida, decidida **após o smoke** por custo de GPU e registrada como emenda (§8) — nunca em função de resultados.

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
- **Custo:** latência fria (re-encode de texto/consulta) vs. quente, p50/p95; FLOPs/VRAM.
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

## 8. Controle de emendas
Qualquer alteração a §1–§6 após o fechamento é registrada aqui como **emenda datada** com (a) motivo, (b) se ocorreu antes/depois de ver resultados, (c) impacto nas hipóteses. A redução LVIS 5k→2k (§4) é a única flexibilização pré-autorizada, condicionada a custo (não a resultados).

| Data | Emenda | Antes de ver resultados? | Justificativa |
|---|---|---|---|
| — | (nenhuma) | — | — |
