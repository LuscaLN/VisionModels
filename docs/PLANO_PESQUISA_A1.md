# Plano de Pesquisa e Plano de Ação — Nível Conferência A1

**Projeto:** VisionModels
**Título de trabalho:** *Robustez e Confiabilidade de Detecção e Segmentação de Vocabulário Aberto sob Degradação Realista de Captura (Mobile/AR/Edge): um Benchmark Unificado Caixa+Máscara com Análise de Calibração*
**Papel do autor deste documento:** Draft v1 elaborado pelo Executor (Claude Opus); **v2 revisada e corrigida criticamente pelo Supervisor (Antigravity)** para rigor de conferência A1.
**Data:** 2026-12-07
**Status:** `v3 — APROVADO PELO GESTOR ✅` (decisões de escopo fechadas em 2026-12-07; pré-registro obrigatório antes da Fase 3).

> **Decisões Oficiais Fechadas pelo Gestor (v3 — 2026-12-07):**
> - **Venue-alvo:** **ICCV** como alvo primário (fechamento em ~12 semanas); **NeurIPS Datasets & Benchmarks** como fallback caso necessário.
> - **Datasets:** **LVIS v1 minival 5k (federado)** + **COCO val2017 (5k)** + **Occluded COCO** + **Separated COCO**. **COCO-O** fica sob avaliação após a 1ª leva de resultados. Imagens degradadas liberadas via **receita determinística + manifestos de seed** (sem hospedar pixels completos; exemplos visuais no paper).
> - **Modelos (9 no núcleo):** SAM 3 (**licença já obtida pelo Gestor**), OWLv2, Grounding DINO base, MM-Grounding-DINO, OmDet-Turbo, YOLO-World L/S, YOLOE L/S, APE e Grounded-SAM 2. Ampliação (GLEE/Florence-2) avaliada apenas após a 1ª leva de resultados.
> - **Comparativo direto `mask → tight bbox`:** modelos de segmentação serão avaliados tanto em `mask-AP`/`Boundary-AP` quanto com **bounding boxes derivadas diretamente das máscaras (`mask → bbox`)**, garantindo comparação 1:1 com detectores puros.
> - **Hardware:** **Sauron** (B200 MIG 89 GB `--ephemeral`, disco `< 100 GB`) + **V100 32 GB** (compartilhada nas próximas ~2 semanas; disponível em uso constante após ~2 semanas — comporta todos os 9 modelos em FP16/FP32).
> - **Pré-registro obrigatório:** formalizar `docs/PREREGISTRATION.md` antes da Fase 3 para evitar qualquer *drift* experimental.

> **Resumo das 7 Correções Críticas Aplicadas pelo Supervisor (v1 → v2):**
> 1. **Explosão computacional no LVIS (1.203 classes):** corrigido o protocolo de inferência para **avaliação federada (`pos ∪ K neg` por imagem)** + COCO 80 classes, evitando >200M forward passes em modelos *per-concept* (SAM 3 / Florence-2).
> 2. **Seleção realista de modelos e kernels:** removido **Grounding DINO 1.5 Edge** (API-only, sem pesos abertos) em favor de **OmDet-Turbo**; documentada a ausência de score calibrado nativo no **Florence-2**; priorizado `transformers` puro (PyTorch) para G-DINO/OWLv2 em Blackwell `sm_100` (evitando compilação desnecessária de CUDA C++).
> 3. **Orçamento de disco no Sauron:** reduzido pico de disco de `~1,2 TB` (arriscado no NFS compartilhado 89% cheio) para **`< 100 GB`** via avaliação em *streaming* por shard + compressão `zstd` + exportação contínua por modelo.
> 4. **Rigor no protocolo de degradação:** (a) *tiers* da Trilha B (Real-ESRGAN/BSRGAN) definidos por **faixas fixas de parâmetros** (eliminando viés de seleção por rejeição em LPIPS); (b) **máscara visível (`M_orig \ M_oclusor`) vs. caixa amodal** na oclusão sintética; (c) modelo físico de **pouca luz em RGB linear** (não brilho HSV); (d) ablação de resolução nativa vs. *down→up*.
> 5. **Estatística válida para `mAP`:** corrigido "Wilcoxon sobre AP por imagem" → **bootstrap pareado estratificado (BCa, 10k)** para métricas de dataset (`mAP`, `mask-AP`, `AUROC`) e **Wilcoxon + Holm + Cliff's δ** apenas para métricas por imagem/objeto (F1, IoU, latência).
> 6. **Calibração própria de detecção:** substituído `ECE` de classificação por **`D-ECE`** (Küppers et al., CVPRW'20) para detecção/segmentação + `ECE`/`AUROC`/`AUPRC` no nível de consulta (presença vs. ausência).
> 7. **Enquadramento honesto de hardware:** B200 e V100 reposicionados como **latência de servidor de *offloading* mobile/AR (datacenter moderno vs. legado)** + FLOPs/VRAM como proxy de *edge*, evitando a crítica de chamar B200/V100 de hardware *edge*.

---

## 0. Resumo Executivo

Este plano transforma o estudo-piloto do colega (pipeline *SpotAR*, pasta `referencias/`) em um estudo de nível A1 (CVPR/ICCV/ECCV/NeurIPS D&B). O piloto tomou **boas decisões operacionais** (protocolo positivo/negativo para alucinação, latência fria vs. quente orientada ao app, re-filtragem de cache para otimizar limiar a custo zero de GPU), mas **não é publicável como está** por cinco limitações estruturais: (1) métrica *top-1* em vez de `mAP` padrão COCO/LVIS; (2) ausência total do eixo de **segmentação (máscara)**; (3) apenas **3 degradações isoladas** (JPEG, pouca luz, blur) × 3 intensidades, longe do protocolo canônico ImageNet-C/COCO-C e sem as 6 condições exigidas pelo Gestor; (4) **anomalia não explicada** do Grounding DINO sob JPEG (`rPC = 0,955`), que o próprio relatório atribui a artefato de base fraca + top-1; (5) **rigor estatístico e de calibração incompleto** (sem Wilcoxon/Holm na matriz, sem `AUROC/AUPRC`/`ECE` contínuos, sem *k-fold* no `t*`).

**Diferencial publicável proposto (4 contribuições):**

1. **Primeiro benchmark unificado caixa+máscara** de modelos OVOD/OVIS SOTA sob as 6 condições adversas de captura, com `mask-AP` e `Boundary-AP` — o eixo de segmentação sob corrupção é inédito nesta família de modelos.
2. **Calibração/alucinação como eixo de 1ª classe sob degradação**: formalizamos o protocolo positivo/negativo do piloto em `AUROC/AUPRC` (independente de limiar) + `ECE`/diagramas de confiabilidade, e medimos como a degradação **amplifica a alucinação** — interação calibração×robustez ainda não caracterizada para vocabulário aberto.
3. **Duas trilhas de degradação cientificamente ancoradas**: (A) isolada e calibrada no estilo COCO-C (5 severidades, `mPC`/`rPC` comparáveis à literatura) e (B) **composta realista** (Real-ESRGAN 2ª ordem + BSRGAN, *seeds* fixas, *tiers* de severidade), unidas por métricas de qualidade de imagem (PSNR/SSIM/LPIPS/NIQE) em **curvas qualidade×desempenho** — testando super-aditividade da degradação composta.
4. **Fronteira acurácia–robustez–latência para *offloading* mobile/AR:** modelo de custo fria vs. quente (re-codificação de texto por consulta) em **duas gerações de GPU de servidor** (B200 Blackwell `sm_100` moderna vs. V100 `sm_70` legada/orçamento reduzido) + FLOPs/VRAM como proxies de viabilidade *edge*.

**Venue-alvo definida (✅ Gestor):** **ICCV** como alvo primário (enquadramento *empirical study + benchmark unificado* com foco em robustez e calibração sob captura realista), com **NeurIPS Datasets & Benchmarks** como fallback natural caso o cronograma aperte.

**Decisão metodológica-chave de custo:** as predições cruas (caixas/máscaras/scores a conf ≥ 0,01) são **cacheadas uma única vez**; todas as métricas, limiares, calibração e testes estatísticos são recomputados **sem GPU** — exatamente a alavanca que o colega usou no relatório de limiares (custo "0 GPU"). As imagens degradadas são **geradas on-the-fly de forma determinística (seed+receita)**, não cacheadas, para economizar o disco compartilhado e escasso do Sauron.

**Orçamento estimado:** ~**180–260 GPU-h** em jobs **`--ephemeral`** (sem custo de cota) na classe 89 GB (B200 MIG `3g.90gb`) usando avaliação federada no LVIS; pico de disco em `~/workspace` **`< 100 GB`** com avaliação *streaming* + compressão `zstd` + exportação por modelo (ver §7.3). Cronograma em 5 fases, ~**10–12 semanas** com a equipe enxuta.

**Pontos em aberto para o Supervisor/Gestor (🔴):** (a) venue primária; (b) lista final de modelos (9 modelos com pesos abertos confirmados/verificáveis, substituindo G-DINO 1.5 API-only por OmDet-Turbo); (c) escala do LVIS (minival 5k federado vs. subconjunto estratificado 2k); (d) incluir ou não COCO-O (shift natural) como 7º eixo; (e) confirmar acesso/variante da V100 (16 vs. 32 GB).

---

## 1. Revisão Crítica do Estudo Inicial (`referencias/`) e Gaps para A1

### 1.1 O que o piloto fez (números validados nos relatórios)

**Avaliação 1 — Localizadores** (`relatorio_avaliacoes.html`, 8–12 nov 2026): 7 localizadores de vocabulário aberto (**SAM 3**, **OWLv2 base**, **YOLOE L/S**, **YOLO-World L/S**, **G-DINO base**) em **1.000 imagens do LVIS minival** (consultas top-1 positivas e negativas) + **Occluded COCO** (5.550 objetos, protocolo Tri-Layer, IoU > 0,75). Degradações: **JPEG, pouca luz, blur × 3 intensidades** (9 condições). Métricas: `Acc@0.5/0.75` (top-1), `mPC`, `rPC`, `FP@0.3`, latência fria vs. quente p50. Decisão: SAM 3 e OWLv2 avançam.

Tabela consolidada (reproduzida dos relatórios para rastreabilidade):

| Localizador | Acc@0.5 | Acc@0.75 | mPC | rPC | Oclusão (recall) | FP@0.3 | Lat. fria p50 | Lat. quente p50 |
|---|---|---|---|---|---|---|---|---|
| SAM 3 | **0,900** | **0,817** | **0,810** | **0,900** | **0,713** | 0,015 | **306 ms** | 306 ms |
| OWLv2 base | 0,877 | 0,750 | 0,731 | 0,834 | 0,263 | **0,005** | 315 ms | 315 ms |
| YOLOE L | 0,775 | 0,644 | 0,596 | 0,769 | 0,570 | 0,006 | 505 ms | **15 ms** |
| YOLOE S | 0,708 | 0,556 | 0,506 | 0,715 | 0,483 | 0,009 | 465 ms | 8 ms |
| YOLO-World L | 0,655 | 0,564 | 0,483 | 0,738 | 0,542 | 0,007 | 1.696 ms | 13 ms |
| YOLO-World S | 0,626 | 0,509 | 0,430 | 0,687 | 0,462 | 0,009 | 1.595 ms | 8 ms |
| G-DINO base | 0,557 | 0,489 | 0,533 | 0,955† | 0,559 | 0,676 | 384 ms‡ | 380 ms |

† `rPC` inflado por base fraca (sob JPEG supera o próprio limpo — anomalia). ‡ kernel em *fallback*.

**Revisão de limiar** (`relatorio_limiares.html`, 22 nov 2026): varredura de 14 limiares (0,05–0,70) por modelo, `t*` escolhido em **metade de calibração (split por hash 50/50)** e reportado na outra metade, acurácia **balanceada** (positivas × negativas). Achados: G-DINO ganha +10,4 pts com `t*` mas continua último (balanceada 0,536 em `t*`=0,65); OWLv2 recupera oclusão de **0,263 → 0,386** no `t*`=0,20. Diagnóstico central e correto: **o problema do G-DINO é de calibração de score (não separa presente de ausente), não de escolha de limiar** — nas negativas a mediana do score top-1 é 0,372. Esse relatório também já traz **IC 95%** por bootstrap na tabela de oclusão.

### 1.2 O que APROVEITAR (ativos reais do piloto)

- **Protocolo positivo/negativo** (consulta de objeto presente vs. ausente) → é a base conceitual correta para medir alucinação em vocabulário aberto. **Promoveremos** a métricas independentes de limiar (`AUROC/AUPRC`) e de calibração (`ECE`).
- **Latência fria vs. quente** (re-codificação do *text encoder* a cada consulta nova): achado genuíno e contraintuitivo (os YOLOs pagam 0,5–1,7 s de encoder de texto por consulta; SAM 3 "grande" vira o mais rápido no caso do app). Alinha-se perfeitamente à narrativa mobile/AR — **mantido e padronizado** em B200+V100.
- **Re-filtragem de caches crus** (a revisão de limiar custou "0 GPU"): elevamos isso a **princípio arquitetural** de todo o estudo (§6, §7).
- **Protocolo Tri-Layer / Occluded COCO** para oclusão real (IoU > 0,75, 5.550 objetos) — mantido e **estendido** com Separated COCO e estratificação por nível.
- **Decisão SAM 3 + OWLv2 como fortes**, G-DINO como "detector de produção com calibração ruim" — mantemos como **hipótese a reconfirmar** sob `mAP` apropriado (ver 1.3-G4).

### 1.3 O que CORRIGIR — Gaps que impedem A1

- **G1 — Métrica top-1 → `mAP` COCO/LVIS.** O piloto avalia **uma categoria por consulta, melhor caixa, IoU≥0,5/0,75**. Isso mede *ranking* top-1, não a curva precisão-recall completa, e **não é comparável** à literatura de OVOD (LVIS `AP`, `AP_r/c/f`). A própria "honestidade" do relatório de limiares admite que o `Acc@0.5=0,557` do G-DINO "já era o teto dele". **Correção:** adotar `AP@[.5:.95]`, `AP50`, `AP75`, `AP_S/M/L`, `AP_rare/common/frequent` via `pycocotools`/`lvis` API, mantendo o protocolo top-1 **apenas** como análise secundária alinhada ao caso de uso do app.
- **G2 — Ausência de máscaras.** SAM 3, YOLOE, Florence-2, APE, GLEE e Grounded-SAM produzem máscaras; o piloto só mediu caixas. **Correção:** `mask-AP` + **`Boundary-AP`/Boundary-IoU** (Cheng et al., CVPR 2021) como eixo central — e hipótese de que fronteira degrada mais rápido que região sob blur/defocus (alta frequência).
- **G3 — Só 3 degradações isoladas × 3 intensidades.** Faltam **5 severidades** padronizadas e, sobretudo, as 6 condições exigidas: oclusão em níveis, iluminação (pouca luz **e** superexposição/contraste), resolução (downsampling), **defocus vs. motion blur separados**, e **degradação composta realista**. **Correção:** protocolo de duas trilhas (§5).
- **G4 — Anomalia JPEG do G-DINO (`rPC=0,955`).** Hipótese diagnóstica: é artefato combinado de (i) base limpa fraca no top-1 (`rPC = mPC/limpo` infla quando o denominador é baixo) e (ii) a métrica top-1 recompensar caixas de baixa confiança que o JPEG por acaso reordena. **Correção:** investigar sob `mAP` apropriado com *curvas de degradação por severidade* e análise de distribuição de score pré/pós-JPEG; esperamos que a anomalia **desapareça** com `mAP` — se persistir, vira um achado de fragilidade específica do backbone Swin a artefatos de blocagem DCT (reportável).
- **G5 — Rigor estatístico e de calibração.** Av.1 não teve testes pareados; a revisão de limiar trouxe IC 95% só na oclusão e **declinou o k-fold no `t*` por custo**. Sem `ECE`/diagramas de confiabilidade, sem `AUROC/AUPRC`. **Correção:** bootstrap pareado (percentil **e** BCa, 10k), **Wilcoxon** pareado + **Holm-Bonferroni** (e FDR-BH) por famílias pré-registradas, tamanhos de efeito (Cliff's δ), **`t*` por k-fold aninhado com IC**, `ECE`+reliability diagrams por severidade.
- **G6 — Escala e diversidade de dados.** 1.000 imagens do LVIS minival é subamostra pequena para `AP` estável. **Correção:** LVIS minival completo (≈5k; decisão de escala em aberto), + COCO val2017 (caixa+máscara), + Occluded/Separated COCO, + conjuntos degradados sintetizados, com estratificação formal (§4).
- **G7 — Latência não padronizada em hardware-alvo.** Medida em GPU não especificada, com G-DINO em *fallback* de kernel. **Correção:** medir em B200 `sm_100` e V100 `sm_70` (com caveat de BF16/kernels), p50/p95, fria/quente, com protocolo de *warm-up* documentado.

---

## 2. Posicionamento Científico, Contribuições e Perguntas de Pesquisa

### 2.1 Lacuna na literatura

A literatura de robustez (ImageNet-C [Hendrycks & Dietterich, ICLR'19]; COCO-C e `mPC/rPC` [Michaelis et al., 2019]; COCO-O [Mao et al., ICCV'23]; 3D Common Corruptions [Kar et al., CVPR'22]) foi construída para classificação e detecção de **vocabulário fechado**. Os modelos de **vocabulário aberto** (OVOD/OVIS) de 2023–2026 (OWLv2, Grounding DINO 1.5, YOLO-World, YOLOE, Florence-2, APE, GLEE, SAM 3) **ainda não têm** um benchmark de robustez unificado que (a) cubra caixa **e** máscara, (b) trate a **alucinação/abstenção** (próprio do paradigma aberto) sob degradação, e (c) use **degradação de captura realista** ancorada em modelos de degradação validados (Real-ESRGAN/BSRGAN) com ligação a qualidade de imagem. Preencher essa lacuna é a contribuição.

### 2.2 Perguntas de Pesquisa (RQs) e Hipóteses (H)

- **RQ1 — Transferência de ranking.** O ranking em dado limpo prediz o ranking sob degradação? *(mPC/rPC, curvas AP×severidade, correlação de rankings Kendall-τ)*
  **H1:** o ranking **reordena** sob severidade alta, sobretudo entre as trilhas isolada e composta; modelos ViT (OWLv2, SAM 3, G-DINO) são relativamente mais robustos a corrupção **fotométrica** (iluminação, JPEG) e os CNN/híbridos (YOLO-World, YOLOE) perdem menos sob **blur/resolução** — perfil de robustez dependente de arquitetura (motivado por Bai et al., NeurIPS'21).
- **RQ2 — Caixa vs. máscara.** A segmentação é mais ou menos robusta que a detecção sob a mesma degradação? *(mask-AP vs box-AP, Boundary-AP)*
  **H2:** `Boundary-AP` degrada **mais rápido** que `box-AP`/`mask-AP` de região sob defocus/motion blur (fronteiras são alta frequência); a região da máscara é relativamente preservada.
- **RQ3 — Confiabilidade sob degradação.** Como a calibração e a capacidade de **abster-se em consultas ausentes** interagem com a degradação? *(AUROC/AUPRC presente×ausente, ECE, reliability diagrams por severidade)*
  **H3:** a degradação **aumenta a alucinação** (queda de `AUROC` presente/ausente), e a queda é **maior** em modelos mal-calibrados no limpo (G-DINO) — robustez de calibração correlaciona com calibração limpa.
- **RQ4 — Composta vs. isolada e IQA.** A degradação composta realista induz queda **super-aditiva** vs. a soma das isoladas, e qual métrica de qualidade de imagem melhor prediz a queda de desempenho? *(composta vs. isolada pareada; correlação IQA→ΔAP)*
  **H4:** queda **super-aditiva** na trilha composta; **LPIPS** (perceptual) prediz ΔAP melhor que PSNR/SSIM; NIQE (sem referência) é um preditor útil mas mais fraco.
- **RQ5 — Fronteira de *offloading* mobile/AR e proxies *edge*.** Qual a fronteira de Pareto acurácia–robustez–latência por arquitetura e geração de GPU de servidor (B200 moderna vs. V100 legada), além de FLOPs/VRAM? *(Pareto fria/quente, p50/p95)*
  **H5:** no caso "consulta nova a cada disparo" (fria), a vantagem de velocidade dos YOLOs **desaparece** (confirma/generaliza o piloto); modelos ViT pesados ultrapassam o orçamento de VRAM/latência em GPUs legadas (V100 16 GB), delimitando o envelope prático de *deploy*.

### 2.3 Mapeamento de venues A1

| Venue | Ajuste | Enquadramento | Prazo típico |
|---|---|---|---|
| **NeurIPS Datasets & Benchmarks** *(recomendada)* | **Alto** | Benchmark + análise + artefato (datasets degradados determinísticos, caches, código) | abr/mai |
| ICCV / ECCV / CVPR (main) | Médio-alto | *Empirical study* de robustez com benchmark liberado; exige narrativa de "insight", não só tabela | nov (CVPR) / mar (ICCV) / mar (ECCV) |
| WACV (Applications) *(porto seguro)* | Médio | Enquadramento mobile/AR/edge explícito | ago |
| AAAI | Médio | Possível, menos "visão pura" | ago |

Diferencial publicável, em uma frase: **"mostramos que, para vocabulário aberto, a confiabilidade (abstenção/calibração) colapsa sob degradação realista de forma desacoplada da acurácia, e que isso — não a acurácia limpa — determina a aptidão para deploy em edge."**

---

## 3. Seleção de Modelos (Estado da Arte + Baselines)

### 3.1 Critérios

(i) pesos **abertos** e licença utilizável; (ii) cobertura dos dois eixos (caixa e/ou máscara); (iii) diversidade arquitetural (ViT vs. CNN/híbrido); (iv) cobre o espectro de custo (edge → servidor); (v) compatível com Blackwell CUDA 13 (`sm_100`) e, quando possível, V100 (`sm_70`, sem BF16). **Mantemos os 7 do piloto** (continuidade e reprodução) e **adicionamos** o eixo de segmentação e baselines canônicos.

### 3.2 Matriz comparativa (proposta revisada: 9 modelos com foco em pesos abertos)

| Modelo | Tarefa | Backbone (tipo) | Pesos abertos | Saída | VRAM infer. (est.) | B200 `sm_100` | V100 `sm_70` | Papel no estudo |
|---|---|---|---|---|---|---|---|---|
| **SAM 3** | OVOD+OVIS (concept) | ViT (Hiera) | **✔ (licença Gestor)**¹ | caixa+**máscara** | ~12–18 GB | ✔ | ✔ (32 GB²) | Finalista do piloto; estado da arte em segmentação por conceito |
| **OWLv2 base/L** | OVOD | ViT | ✔ (HF `transformers`) | caixa | ~6–10 GB | ✔ (PyTorch puro) | ✔ | Finalista; melhor calibração no piloto |
| **Grounding DINO base** | OVOD | Swin (híbrido) | ✔ (HF `transformers`) | caixa | ~6–8 GB | ✔ (PyTorch puro³) | ✔ | "Detector de produção"; alvo da anomalia G4 |
| **MM-Grounding-DINO** | OVOD | Swin | ✔ (OpenMMLab / HF) | caixa | ~6–8 GB | ✔ | ✔ | Reprodução forte/limpa do G-DINO (controle da anomalia) |
| **OmDet-Turbo** *(subst. G-DINO 1.5)* | OVOD | ConvNeXt/Swin (real-time) | ✔ (GitHub/HF) | caixa | ~4–6 GB | ✔ | ✔ | Detector transformer **tempo-real** com pesos abertos (G-DINO 1.5 Edge é API-only) |
| **YOLO-World L/S** | OVOD | CNN (YOLOv8)+CLIP | ✔ | caixa | ~4–8 GB | ✔ | ✔ | Baseline real-time CNN; eixo de latência fria/quente |
| **YOLOE L/S** | OVOD+OVIS | CNN | ✔ | caixa+**máscara** | ~4–8 GB | ✔ | ✔ | Real-time com máscara; candidato *edge* |
| **APE** | OVOD+OVIS | ViT | ✔ | caixa+**máscara** | ~12–20 GB | ✔ | parcial² | Forte em LVIS + segmentação nativa |
| **Grounded-SAM 2 (MM-G-DINO + SAM 2)** | OVIS (pipeline) | Swin + ViT | ✔ | caixa→**máscara** | ~10–16 GB | ✔ | parcial² | **Baseline de pipeline** de-facto para segmentação aberta |

> **Nota sobre Florence-2 (contraste opcional — não núcleo):** o Florence-2 gera caixas/polígonos como tokens autorregressivos **sem score de confiança calibrado nativo** (exigindo *proxy* por *log-prob* de token, o que distorce comparações diretas de `mAP` e `D-ECE`). Por isso foi movido para **contraste opcional de VLM generativo** (junto a **GLEE** como reserva), mantendo o núcleo 100% homogêneo em modelos com scores contínuos nativos.

¹ **SAM 3 confirmado:** o Gestor já possui licença e utilizou o modelo em outro projeto (validar apenas o carregamento via `HF_HOME` no Sauron na Fase 0). **Grounding DINO 1.5 Edge** foi removido por ser proprietário/API-only.
² **V100 32 GB (`sm_70`, sem BF16):** com **32 GB de VRAM**, todos os 9 modelos cabem em FP16/FP32 (sujeito a *fallback* de kernels que exijam FlashAttention moderno). Disponibilidade compartilhada com outro projeto nas próximas ~2 semanas; após ~2 semanas, disponível em uso constante (usada para latência comparativa e paralelização da Fase 3).
³ **PyTorch puro via HuggingFace `transformers`:** tanto OWLv2 quanto Grounding DINO possuem implementação nativa em `transformers` sem necessidade de compilar `ms_deform_attn` em CUDA C++ para Blackwell `sm_100` (evita o *fallback* problemático registrado no piloto; equivalência numérica verificada na Fase 2).

**Candidatos de reserva** (se a lista crescer sem estourar orçamento): **GLEE** (object foundation model, det+seg+track) e **Florence-2 large** (contraste VLM generativo, com protocolo explícito de *log-prob*). Decisão de ampliação é 🔴.

### 3.3 Notas de compatibilidade Sauron (Blackwell)

- Priorizar implementações **PyTorch nativo / `transformers`** para evitar falhas de compilação em CUDA 13.0 / `sm_100`; somente quando estritamente necessário (ex.: ops customizadas do APE/MMCV), compilar com `TORCH_CUDA_ARCH_LIST=10.0` no `.venv` (Diretriz Sauron §13.1).
- Travar `torch/torchvision/torchaudio/triton` da imagem via `constraints.txt` antes de qualquer `pip install` (§13.2) para não sobrescrever o PyTorch Blackwell.
- Pesos de terceiros baixados via `hf_hub_download` **direto para `HF_HOME`** (nunca na pasta do projeto nem na home), espelhados em repo HF privado (§13.6).

---

## 4. Datasets e Materiais

### 4.1 Conjuntos base

| Dataset | Uso | Escopo | Anotação | Observação |
|---|---|---|---|---|
| **LVIS v1 minival (protocolo federado)** | OVOD aberto, `AP_r/c/f` + presença/ausência | ~5k imgs (ou 2k estratificadas 🔴; piloto usou 1k) | caixa+máscara, `pos ∪ K neg` por imagem (K≈10–15) | **Crítico:** usa avaliação federada oficial (`lvis-api`), consultando apenas categorias positivas + negativas anotadas/amostradas por imagem (evita explosão de 1.203 passes em modelos *per-concept* como SAM 3) |
| **COCO val2017** | caixa+máscara padrão | 5k imgs, 80 cat. | caixa+máscara | Base canônica para `mask-AP`/`Boundary-AP` |
| **Occluded COCO** (Tri-Layer, BMVC'22) | oclusão real | 5.550 objetos | caixa (+máscara COCO) | Continuidade direta com o piloto |
| **Separated COCO** (Tri-Layer) | oclusão por separação | 3.144 objetos | caixa+máscara | **Novo** — amplia a análise de oclusão |
| **COCO-O** (ICCV'23) *(opcional, 🔴)* | shift natural de domínio | 6 domínios | caixa | 7º eixo possível; sanity de generalização |

### 4.2 Estratificações formais (para análise de modos de falha)

- **Nível de oclusão:** leve / moderada / severa, definido por **razão de área visível/amodal** quando disponível (Tri-Layer) e por *tiers* de oclusão sintética controlada (§5.1-A1); também usa o recall Tri-Layer (IoU>0,75) do piloto como ponto de comparação.
- **Escala do objeto:** S/M/L pelo critério COCO (área < 32², 32²–96², > 96²) — cruzado com resolução.
- **Tipo de consulta:** **positiva** (objeto presente) vs. **negativa** (ausente) — herdada do piloto, agora com amostragem balanceada e documentada por categoria.
- **Frequência de categoria:** rare/common/frequent (LVIS) — mede se a degradação penaliza mais o cauda-longa (objetos raros), hipótese de interesse para "aberto".

### 4.3 Conjuntos degradados (derivados, **determinísticos, não cacheados como imagens**)

`COCO-val-DegA/DegB` e `LVIS-minival-DegA/DegB`, gerados por *seed+receita* na hora da inferência (§5, §7.4). Liberamos o **gerador determinístico + manifestos de seed**, não os pixels — reprodutível e leve em disco.

---

## 5. Protocolo de Degradação Validado pela Literatura

Desenho em **duas trilhas**, justificado: a Trilha A dá **interpretabilidade por corrupção e comparabilidade** com a literatura (`mPC/rPC` à la COCO-C); a Trilha B dá **validade ecológica** (degradação de captura composta realista) e testa super-aditividade; as métricas de **qualidade de imagem** unem as duas e habilitam análise condicionada em IQA. Todas as degradações **preservam a grade espacial** das anotações (downsampling→upsampling; blur/ruído/foto não movem coordenadas), exceto oclusão sintética, que é tratada à parte (A1).

### 5.1 Trilha A — Degradações isoladas calibradas (5 severidades, estilo COCO-C)

Base: `imagecorruptions` (Michaelis et al.) para kernels canônicos de ImageNet-C, estendida para as 6 condições exigidas. `mPC` = média do `AP` sobre corrupções×severidades; `rPC = mPC/AP_limpo`.

- **A1 — Oclusão (níveis).** *Primário:* oclusão **real** (Occluded/Separated COCO, Tri-Layer). *Complemento controlado:* oclusão **sintética object-aware** (colagem de oclusores naturais de outras instâncias/*cut-paste* guiado por máscara) em 3 tiers por **razão de área visível** ≈ {>0,75 leve · 0,5–0,75 moderada · <0,5 severa}. Justificativa: o real dá validade externa; o sintético dá controle de severidade e pareamento imagem-a-imagem. **Cuidado crítico de GT:** na oclusão sintética, **detecção** avalia contra a **caixa amodal** (objeto inteiro), enquanto **segmentação (`mask-AP`, `Boundary-AP`)** avalia contra a **máscara visível (`M_vis = M_orig \ M_oclusor`)** — evitando penalizar injustamente um segmentador que recorta corretamente apenas a parte não ocluída.
- **A2 — Iluminação.** **Pouca luz física em RGB linear** (inversa do gamma → atenuação de exposição α ∈ {0,5; 0,3; 0,15; 0,08; 0,04} → ruído de sensor Poisson-Gaussiano calibrado → gamma; alinhado a SID/ELD, muito superior ao `brightness` HSV do ImageNet-C) **e** superexposição/contraste extremo (ganho + *clipping* de saturação + contraste). 5 severidades por sub-eixo.
- **A3 — Resolução.** Downsampling bicúbico por fator {2,3,4,6,8} seguido de upsampling à resolução original (mantém a grade das anotações e simula câmera de baixa resolução redimensionada para o input canônico do modelo), acompanhado de uma **ablação em resolução nativa** (redimensionando as coordenadas GT proporcionalmente) para separar efeito de interpolação vs. perda real de pixels em ViTs vs. CNNs.
- **A4 — Defocus blur.** Kernel de disco (ImageNet-C defocus), 5 severidades; *opcional* defocus **depth-aware** (3DCC) para realismo físico.
- **A5 — Motion blur.** Kernel linear direcional (ImageNet-C motion), 5 severidades; *opcional* trajetória de câmera (3DCC) para realismo.
- **A6 — JPEG (controle).** Compressão JPEG q∈{70,50,35,25,15}, para **continuidade com o piloto** e para dissecar a **anomalia G4** do G-DINO com `mAP` e análise de score.

### 5.2 Trilha B — Degradação composta realista (Real-ESRGAN / BSRGAN)

- **Real-ESRGAN (ICCVW'21) — modelo de 2ª ordem:** duas rodadas de (blur → resize → ruído → JPEG) + filtro **sinc** (ringing/overshoot). Usamos o **pipeline de síntese de degradação** (não o restaurador) para gerar degradação composta realista.
- **BSRGAN (ICCV'21) — pipeline de *random shuffle*:** ordem aleatória de blur/down/ruído/JPEG. Complementa o Real-ESRGAN com outra distribuição de degradação validada.
- **Severidade em *tiers* (leve / moderada / severa) por faixas fixas de parâmetros (SEM *rejection sampling* em IQA):** cada *tier* fixa intervalos crescentes e determinísticos dos parâmetros de degradação (σ de blur, fator de escala, σ de ruído, qualidade JPEG). **Por quê?** Selecionar amostras por faixas-alvo de LPIPS introduziria viés de seleção entre texturas (imagens lisas têm LPIPS baixo mesmo com blur forte). Em vez disso, **medimos** PSNR/SSIM/LPIPS/NIQE *a posteriori* como covariáveis contínuas para cruzar com ΔAP.
- **Seeds fixas** por imagem+tier (manifesto liberado) → reprodutibilidade total; aplicação **na grade original** (degrada→volta à resolução nativa) para GT válido.

### 5.3 Métricas de qualidade de imagem (ponte A↔B)

Por imagem degradada: **PSNR**, **SSIM** (full-reference), **LPIPS** (perceptual, Zhang et al. CVPR'18) e **NIQE** (no-reference, Mittal et al.'13). Produzem (i) **curvas qualidade×desempenho** (AP vs. LPIPS/PSNR) e (ii) o teste de **qual IQA prediz melhor ΔAP** (RQ4/H4). NIQE é essencial porque em deploy real não há referência limpa.

### 5.4 Pré-registro do desenho experimental

Fixamos **antes de rodar a matriz completa**: as famílias de comparação (para Holm/FDR), as severidades, os *tiers* de IQA, as *seeds*, e as hipóteses H1–H5 — evitando *p-hacking* e garantindo que a análise estatística seja confirmatória, não exploratória *a posteriori*.

---

## 6. Protocolo de Avaliação, Métricas e Rigor Estatístico

### 6.1 Métricas de detecção e segmentação

- **Detecção:** `AP@[.5:.95]`, `AP50`, `AP75`, `AP_S/M/L`, `AR`; em LVIS, `AP_rare/common/frequent` (via `lvis` API).
- **Segmentação & comparativo `mask → tight bbox`:** `mask-AP` (mesmo detalhamento) + **`Boundary-AP`/Boundary-IoU** (Cheng et al. CVPR'21) — captura a hipótese H2 de degradação de fronteira. Além disso, para todos os modelos com saída de máscara (SAM 3, YOLOE, APE, Grounded-SAM 2), derivamos **caixas mínimas a partir da máscara (`mask → tight bbox`)** para comparação direta 1:1 em `box-AP` com os modelos de detecção pura (e comparação interna `box_pred` vs. `box_from_mask`).
- **Robustez:** `mPC`, `rPC` (Michaelis et al.), **curvas AP×severidade** por eixo, e **Kendall-τ** de estabilidade de ranking (RQ1).
- **Secundária (continuidade com o app/piloto):** protocolo top-1 `Acc@0.5/0.75` — reportado em apêndice para comparabilidade direta com os relatórios do colega, **não** como métrica principal.

### 6.2 Confiabilidade: calibração independente e dependente de limiar

- **Independente de limiar:** `AUROC` e `AUPRC` para a tarefa **presente vs. ausente** (score máximo da consulta como discriminador) — formaliza o `FP@0.3`/protocolo negativo do piloto sem depender de corte. Medido **por severidade** (RQ3/H3).
- **Calibração de confiança:** **`D-ECE` (*Detection Expected Calibration Error*, Küppers et al., CVPRW'20)** para detecção/segmentação (incorporando precisão espacial/IoU e número variável de caixas por imagem) + **`ECE` binário** (Guo et al., ICML'17) e **diagramas de confiabilidade** no nível de consulta (presença vs. ausência) por severidade.
- **Dependente de limiar:** `t*` por **k-fold aninhado** (corrige o G5 do piloto, que declinou o k-fold) com **IC bootstrap no próprio `t*`**; acurácia balanceada positiva/negativa no `t*`, e sensibilidade do `t*` ao domínio/severidade.
- **Latência:** **fria** (re-codificação de texto por consulta, batch 1) vs. **quente** (vocabulário cacheado), p50/p95, com *warm-up* e *n*≥200 execuções documentados, em **B200** (servidor moderno) e **V100** (GPU legada, caveat BF16/kernel) + FLOPs/VRAM.

### 6.3 Rigor estatístico

- **Métricas de nível de dataset (`mAP`, `mask-AP`, `Boundary-AP`, `mPC`, `AUROC`, `D-ECE`):** **bootstrap pareado estratificado por imagem** (BCa, 10.000 reamostragens) → IC 95% de cada métrica e de $\Delta\text{mAP}$ entre pares de modelos/condições, com **teste pareado de permutação/bootstrap bilateral** + correção **Holm-Bonferroni** (FWER) e **FDR-BH** dentro de cada família pré-registrada (§5.4). *(Nota: `mAP` é estatística agregada da curva PR global, não média de APs por imagem — por isso não se aplica Wilcoxon sobre "AP por imagem".)*
- **Métricas de nível de imagem/objeto (F1@t*, Acc top-1, IoU/Boundary-IoU por objeto, latência):** **Wilcoxon signed-rank pareado** + **Holm-Bonferroni** + tamanho de efeito (**Cliff's δ** / rank-biserial).
- **Correlação IQA→ΔAP** (Spearman/Pearson) com IC bootstrap (RQ4).

### 6.4 Ablação e análise de erro

- **Taxonomia de falhas** (à la TIDE): localização vs. classificação vs. **alucinação** vs. *missed* vs. duplicata — por eixo, nível de oclusão, escala, frequência de categoria.
- **Dissecação da anomalia G4** (G-DINO×JPEG): distribuição de score e reordenação top-1 pré/pós-JPEG sob `mAP`.
- **Evidência visual obrigatória** (Diretriz Sauron §13.8): grades PNG de casos (limpo vs. degradado, caixa+máscara), diagramas de confiabilidade, curvas — relatório mestre autossuficiente atualizado a cada run.

---

## 7. Plano de Ação Faseado e Orçamento no Sauron (+ V100)

Todo job segue a **escalada progressiva** (diag → venv → smoke → full) e as **regras invioláveis** do Sauron (§1): nada de GPU no login; tudo em `~/workspace/VisionModels`; `HF_HOME`/`TORCH_HOME` intocáveis; `.env` `chmod 600` com só o `HF_TOKEN`; `script:` ≤ 4096 chars (wrapper `exec bash run_*.sh`); `--dry-run` antes de todo `submit`; **`--ephemeral`** (sem custo de cota) com **checkpoint/resume obrigatório**; `git_snapshot.sh` antes do envio; cópia de artefatos **para fora do cluster** (local + HF privado).

### 7.1 Fases

- **Fase 0 — Infra/Sauron (Semana 1).**
  - Job 1 *diag* (`15m`, `memory:16g`): `nvidia-smi`, versões torch/CUDA, RAM, confirmar B200 MIG `3g.90gb` `sm_100`, checar `HF_HOME`/`.env`.
  - Job 2 *venv* (`25m`, `memory:24g`): `.venv` persistente (`PYTHONNOUSERSITE=1`, `--without-pip --system-site-packages`), `constraints.txt` travando torch, `TORCH_CUDA_ARCH_LIST=10.0`, compilar deformable-attn (G-DINO/APE), baixar pesos a `HF_HOME`.
  - Job 3 *smoke*: cada modelo carrega + roda 1 batch em imagem limpa e degradada; mede VRAM/RAM pico real e s/img por modelo. **Resolve os pré-requisitos ¹/² da §3.2** (pesos SAM 3 / G-DINO 1.5; compat. V100).
  - **Gate 0 (🟡→🔴 se faltar peso/modelo):** lista final de modelos confirmada.
- **Fase 1 — Pipeline de degradação (Semanas 2–3).** Implementar Trilha A (imagecorruptions + oclusão/resolução/iluminação custom) e Trilha B (Real-ESRGAN/BSRGAN de síntese), **geração determinística por seed**, IQA (PSNR/SSIM/LPIPS/NIQE). **Validar alinhamento de GT** (visualizar caixas/máscaras sobre imagem degradada). Testes unitários do gerador (mesma seed → mesmos pixels/bytes).
- **Fase 2 — Baselines & validação (Semanas 3–4).** Reproduzir SAM 3/OWLv2/G-DINO do piloto sob o **novo protocolo `mAP`** em limpo + 3 corrupções originais → confirmar que o pipeline bate com o piloto (sanity) e **dissecar G4**. Validar pipeline de **máscara** em 2–3 modelos (SAM 3, YOLOE, Grounded-SAM). **Gate 2 (🟡):** pipeline validado.
- **Fase 3 — Matriz completa (Semanas 5–8).** Todos os modelos × datasets × eixos × severidades, em jobs `--ephemeral` com **resume por (modelo, dataset, condição)**. **Cachear predições cruas** (caixas/máscaras-RLE/scores a conf ≥ 0,01) para recomputo sem GPU. Rodar por lotes (um modelo por vez) para limitar VRAM e facilitar *resume*.
- **Fase 4 — Análise, estatística, visual & escrita (Semanas 8–12).** Recomputar **todas** as métricas/calibração/`t*`/stats a partir dos caches (**0 GPU**), gerar figuras (curvas de degradação, Pareto fria/quente, reliability diagrams, IQA×AP, grades de falha), redigir paper + *datasheet* do benchmark. Latência B200+V100 (jobs curtos dedicados).

### 7.2 Orçamento de GPU (estimativa revisada com avaliação federada)

Condições por imagem ≈ **1 limpo + (6 eixos × 5 severidades = 30) + (2 famílias compostas × 3 tiers = 6) ≈ 37**. Usando **LVIS minival federado** (2k–5k imgs, ~10–15 categorias consultadas/img, não 1.203) + **COCO val2017** (2k estratificadas para *per-concept* / 5k para multi-classe) + **Occluded/Separated COCO** (~1,5k imgs):

| Faixa de modelo | Estratégia de prompt | GPU-h/modelo (B200) | Nº modelos | Subtotal |
|---|---|---|---|---|
| Pesados *per-concept* / máscara (SAM 3, APE, Grounded-SAM 2) | Federado (`pos ∪ K neg` no LVIS; subset 2k no COCO) | ~25–35 h | 3 | ~85–105 h |
| Médios multi-classe (OWLv2, G-DINO, MM-G-DINO) | Batch de classes por forward | ~18–22 h | 3 | ~55–65 h |
| Leves tempo-real (OmDet-Turbo, YOLO-World L/S, YOLOE L/S) | Vocabulário pré-codificado / rápido | ~6–10 h | 3–5 | ~25–45 h |
| **Total inferência** | | | | **~165–215 h** |
| Smoke/venv/diag + reruns + latência B200/V100 | | | | **~25–45 h** |
| **Total geral** | | | | **~190–260 GPU-h** |

Como os jobs são **`--ephemeral`**, isso **não consome cota** (268 GB), apenas tempo de fila ocioso. A análise da Fase 4 é **0 GPU** (recomputo de cache).

### 7.3 Orçamento de disco (crítico — `~/workspace` ~3,2 TB compartilhado, 89% usado)

- **Imagens degradadas:** **NÃO cacheadas** — geradas on-the-fly por seed (economia de centenas de GB). Só manifestos de seed (poucos MB).
- **Caches de predição crua (política enxuta `< 100 GB` de pico no Sauron):**
  - Caixas + scores (conf ≥ 0,01, top-100/img) salvos em **Parquet / `.json.zst` (Zstandard)** → poucos GB por modelo.
  - **Máscaras (RLE):** para evitar consumir ~1 TB do NFS compartilhado (89% cheio), cada shard calcula `mask-AP` e `Boundary-AP` **em streaming** ao fim do shard e salva apenas (i) resultados agregados + métricas por objeto, (ii) caches de caixas/scores comprimidos em `zstd` (0 GPU para re-limiarizar/calibrar) e (iii) RLEs compactados apenas do subconjunto de análise visual/erro. Ao fim de cada modelo, os artefatos são exportados para o repo **HF privado** + máquina local e limpos do `~/workspace` antes do modelo seguinte.
- **Pesos de modelos:** em `HF_HOME` (cache compartilhado), **não** contam no projeto.
- **Pico de disco do projeto garantido:** **`< 100 GB`** em `~/workspace/VisionModels`.

### 7.4 Checkpoint/Resume e reprodutibilidade

- *Resume* por tupla `(modelo, dataset, eixo, severidade, shard)` → um job efêmero interrompido retoma sem recomputar.
- Gerador de degradação determinístico (seed por imagem+condição) → qualquer resultado é reconstruível sem guardar pixels.
- Snapshot git antes de cada submit; relatório mestre + grades PNG versionados; checkpoints/métricas espelhados em HF privado com SHA256.

### 7.5 Riscos e mitigações

| Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|
| SAM 3 / G-DINO 1.5 sem pesos abertos | Média | Médio | Plano B §3.2 (checkpoint do piloto / só MM-G-DINO); decidir no Gate 0 |
| Disco do workspace estoura (89% usado) | Média | Alto | Não cachear imagens; RLE comprimido; export+limpeza contínua; §7.3 |
| Kernels (deform-attn/flash) não compilam p/ `sm_100`/`sm_70` | Média | Médio | `TORCH_CUDA_ARCH_LIST`, *fallback* FP16/FP32, V100 só para latência |
| Anomalia G4 persistir sob `mAP` | Baixa | Baixo/Positivo | Vira achado reportável (fragilidade de backbone a JPEG) |
| Equipe enxuta / prazo | Média | Médio | Paralelizar Fase 1 (pipeline) com Fase 0; Fase 4 é CPU-only e incremental |

---

## 8. Referências-chave (seleção)

- Hendrycks & Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* (ImageNet-C). ICLR 2019.
- Michaelis et al. *Benchmarking Robustness in Object Detection* (`mPC`/`rPC`, COCO-C). 2019.
- Mao et al. *COCO-O: A Benchmark for Object Detectors under Natural Distribution Shifts*. ICCV 2023.
- Kar et al. *3D Common Corruptions and Data Augmentation*. CVPR 2022.
- Zhan, Xie, Zisserman. *A Tri-Layer Plugin to Improve Occluded Detection* (Occluded/Separated COCO). BMVC 2022.
- Zhang et al. *Designing a Practical Degradation Model for Deep Blind Super-Resolution* (BSRGAN). ICCV 2021.
- Wang et al. *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data*. ICCVW 2021.
- Cheng et al. *Boundary IoU: Improving Object-Centric Image Segmentation Evaluation*. CVPR 2021.
- Minderer et al. *Simple Open-Vocabulary Object Detection* (OWL-ViT, ECCV 2022) e *Scaling Open-Vocabulary Object Detection* (OWLv2, NeurIPS 2023).
- Liu et al. *Grounding DINO*. ECCV 2024; Ren et al. *Grounding DINO 1.5*. 2024; Zhao et al. *MM-Grounding-DINO*. 2024.
- Cheng et al. *YOLO-World: Real-Time Open-Vocabulary Object Detection*. CVPR 2024.
- Wang et al. *YOLOE: Real-Time Seeing Anything*. 2025.
- Xiao et al. *Florence-2*. CVPR 2024.
- Shen et al. *APE: Aligning and Prompting Everything All at Once*. CVPR 2024.
- Wu et al. *GLEE: General Object Foundation Model*. CVPR 2024.
- Kirillov et al. *Segment Anything*. ICCV 2023; Ravi et al. *SAM 2*. 2024; Meta. *SAM 3 / Segment Anything with Concepts (SA-Co)*. 2025.
- Ren et al. *Grounded SAM*. 2024.
- Gupta, Dollár, Girshick. *LVIS*. CVPR 2019.
- Guo et al. *On Calibration of Modern Neural Networks* (`ECE`). ICML 2017.
- Küppers et al. *Multivariate Confidence Calibration for Object Detection* (`D-ECE`). CVPRW 2020.
- Zhao et al. *OmDet-Turbo: Real-Time Open-Vocabulary Object Detection*. CVPR 2024.
- Zhang et al. *LPIPS*. CVPR 2018; Mittal et al. *NIQE*. 2013; Wang et al. *SSIM*. 2004.
- Bai et al. *Are Transformers More Robust Than CNNs?*. NeurIPS 2021.
- Holm. *A Simple Sequentially Rejective Multiple Test Procedure*. 1979; Wilcoxon 1945; Efron (bootstrap/BCa).

> Nota: anos/venues conferidos contra a memória do autor (cutoff jan/2026); **verificar citações exatas** na redação final (Fase 4), em especial SAM 3 e Grounding DINO 1.5, cujos artefatos finais devem ser confirmados no Gate 0.

---

## 9. Decisões Fechadas e Próximo Passo

1. **✅ Venue primária:** **ICCV** (fallback: **NeurIPS Datasets & Benchmarks**).
2. **✅ Lista de modelos:** 9 modelos do núcleo (SAM 3 com licença confirmada + 8 modelos de pesos abertos); ampliação (GLEE/Florence-2) avaliada apenas pós-1ª leva.
3. **✅ Datasets:** LVIS v1 minival 5k (federado) + COCO val2017 (5k) + Occluded COCO + Separated COCO; COCO-O avaliado pós-1ª leva. Imagens degradadas via receita determinística + manifestos de seed (sem hospedar pixels completos).
4. **✅ Comparativo `mask → tight bbox`:** incluído para equiparação direta entre segmentadores e detectores.
5. **✅ Hardware:** Sauron B200 MIG 89 GB (`--ephemeral`, `< 100 GB` disco) + V100 **32 GB** (compartilhada por ~2 semanas, uso constante após).
6. **✅ Pré-registro obrigatório:** formalizar `docs/PREREGISTRATION.md` antes de iniciar a Fase 3.

**Próximo passo:** iniciar **Fase 0** (estruturação do repositório, `docs/PREREGISTRATION.md` v1 e jobs `diag`/`venv`/`smoke` no Sauron via Executor Claude Code).
