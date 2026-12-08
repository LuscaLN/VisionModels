"""Estatística pareada do estudo.

Métricas de dataset (mAP, mask-AP, AUROC, D-ECE):
  - `bootstrap_bca` / `paired_bootstrap_bca`: IC BCa (10k reamostragens, config.)
    estratificado por imagem (cluster bootstrap) + p-valor bootstrap pareado.
  - `cluster_bootstrap_diff`: diferença pareada de uma métrica não-decomponível
    (ex.: mAP) reamostrando imagens e recalculando a métrica.
  - `paired_permutation_test`: p-valor de permutação (sign-flip).

Métricas por imagem/objeto:
  - `wilcoxon_signed_rank` + correções `holm_bonferroni` e `fdr_bh` + `cliffs_delta`.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------
# BCa bootstrap
# --------------------------------------------------------------------------
def _bca_ci(obs: float, boot: np.ndarray, jack: np.ndarray, alpha: float) -> Tuple[float, float]:
    from scipy.stats import norm

    boot = np.sort(boot)
    nb = boot.size
    prop = (np.sum(boot < obs) + 0.5) / (nb + 1.0)  # continuidade evita ±inf
    z0 = norm.ppf(prop)
    jmean = jack.mean()
    diff = jmean - jack
    denom = 6.0 * (np.sum(diff ** 2) ** 1.5)
    a = float(np.sum(diff ** 3) / denom) if denom != 0 else 0.0

    def adj(q):
        z = norm.ppf(q)
        zz = z0 + (z0 + z) / (1.0 - a * (z0 + z))
        return float(norm.cdf(zz))

    lo = float(np.quantile(boot, np.clip(adj(alpha / 2), 0, 1)))
    hi = float(np.quantile(boot, np.clip(adj(1 - alpha / 2), 0, 1)))
    return lo, hi


def bootstrap_bca(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> Dict:
    """IC BCa de uma estatística sobre valores por unidade (ex.: por imagem)."""
    x = np.asarray(values, float)
    n = x.size
    obs = float(statistic(x))
    rng = np.random.default_rng(seed)
    boot = np.array([statistic(x[rng.integers(0, n, n)]) for _ in range(n_boot)])
    jack = np.array([statistic(np.delete(x, i)) for i in range(n)])
    lo, hi = _bca_ci(obs, boot, jack, alpha)
    return {"estimate": obs, "ci": (lo, hi), "se": float(boot.std(ddof=1)), "n_boot": n_boot}


def paired_bootstrap_bca(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261207,
    strata: Optional[Sequence] = None,
) -> Dict:
    """IC BCa da diferença média pareada (a−b) por imagem + p-valor bootstrap.

    `strata` (ex.: eixo de degradação) faz o cluster bootstrap reamostrar DENTRO
    de cada estrato, preservando o balanceamento do desenho.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("a e b devem ter o mesmo comprimento (pareados)")
    d = a - b
    n = d.size
    obs = float(d.mean())
    rng = np.random.default_rng(seed)

    if strata is None:
        strat_idx = [np.arange(n)]
    else:
        strata = np.asarray(strata)
        strat_idx = [np.where(strata == s)[0] for s in np.unique(strata)]

    boot = np.empty(n_boot)
    for k in range(n_boot):
        pick = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in strat_idx])
        boot[k] = d[pick].mean()
    jack = np.array([np.delete(d, i).mean() for i in range(n)])
    lo, hi = _bca_ci(obs, boot, jack, alpha)
    # p-valor bootstrap bicaudal (H0: diferença = 0)
    p = 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0))
    return {"estimate": obs, "ci": (lo, hi), "p_value": float(min(1.0, p)), "n_boot": n_boot}


def cluster_bootstrap_diff(
    units: List,
    stat_fn_a: Callable[[List], float],
    stat_fn_b: Callable[[List], float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> Dict:
    """Diferença pareada de uma métrica de dataset (ex.: mAP) reamostrando unidades.

    `units` são as imagens; `stat_fn_*` recebem uma lista de unidades e devolvem
    o escalar da métrica para cada condição (A e B avaliados nas MESMAS imagens
    reamostradas — pareamento por imagem).
    """
    n = len(units)
    obs = float(stat_fn_a(units) - stat_fn_b(units))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = [units[i] for i in idx]
        boot[k] = stat_fn_a(sample) - stat_fn_b(sample)
    jack = np.empty(n)
    for i in range(n):
        loo = units[:i] + units[i + 1 :]
        jack[i] = stat_fn_a(loo) - stat_fn_b(loo)
    lo, hi = _bca_ci(obs, boot, jack, alpha)
    p = 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0))
    return {"estimate": obs, "ci": (lo, hi), "p_value": float(min(1.0, p)), "n_boot": n_boot}


# --------------------------------------------------------------------------
# Permutação pareada
# --------------------------------------------------------------------------
def paired_permutation_test(
    a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 20261207
) -> Dict:
    """p-valor de permutação (sign-flip) da diferença média pareada a−b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = d.size
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        if abs((signs * d).mean()) >= abs(obs) - 1e-12:
            count += 1
    return {"estimate": obs, "p_value": float((count + 1) / (n_perm + 1))}


# --------------------------------------------------------------------------
# Wilcoxon / Cliff's delta / correções múltiplas
# --------------------------------------------------------------------------
def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> Dict:
    """Cliff's δ ∈ [−1,1] + magnitude (Romano et al.)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    gt = np.sum(a[:, None] > b[None, :])
    lt = np.sum(a[:, None] < b[None, :])
    delta = float((gt - lt) / (a.size * b.size))
    ad = abs(delta)
    mag = "negligible" if ad < 0.147 else "small" if ad < 0.33 else "medium" if ad < 0.474 else "large"
    return {"delta": delta, "magnitude": mag}


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Dict:
    """Wilcoxon signed-rank pareado (+ Cliff's δ como tamanho de efeito)."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "effect": cliffs_delta(a, b)}
    stat, p = wilcoxon(a, b)
    return {"statistic": float(stat), "p_value": float(p), "effect": cliffs_delta(a, b)}


def holm_bonferroni(pvalues: Sequence[float], alpha: float = 0.05) -> Dict:
    """Correção Holm-Bonferroni (controle FWER)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return {"p_adjusted": adj.tolist(), "reject": (adj < alpha).tolist()}


def fdr_bh(pvalues: Sequence[float], alpha: float = 0.05) -> Dict:
    """Correção Benjamini-Hochberg (controle FDR)."""
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = p[idx] * m / (rank + 1)
        prev = min(prev, val)
        adj[idx] = min(prev, 1.0)
    return {"p_adjusted": adj.tolist(), "reject": (adj < alpha).tolist()}
