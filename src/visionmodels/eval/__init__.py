"""Avaliação e estatística (recomputável sem GPU a partir dos caches crus).

Métricas: mAP/AP50/75/S-M-L, AP_r/c/f (LVIS federado), mask-AP, Boundary-AP,
mask->tight bbox, mPC/rPC, AUROC/AUPRC (presença vs. ausência), ECE/D-ECE, t* (k-fold).
Estatística: bootstrap BCa 10k (métricas de dataset) e Wilcoxon+Holm+Cliff's delta
(métricas por imagem/objeto).
"""
