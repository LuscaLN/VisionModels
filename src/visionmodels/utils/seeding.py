"""Derivação de sementes determinística do benchmark.

Contrato (configs/benchmark.yaml → seeds.derivation):
    seed = blake2b(master | image_id | axis | severity_or_tier) -> uint32

Garante que a mesma tupla (image_id, axis, severity) produza SEMPRE os mesmos
pixels, em qualquer máquina, sem cachear imagens em disco.
"""
from __future__ import annotations

import hashlib

import numpy as np

MASTER_SEED = 20261207  # seed-mestre do estudo (configs/benchmark.yaml)

_UINT32 = 0xFFFFFFFF


def derive_seed(
    image_id: str | int,
    axis: str,
    severity: int | str,
    master: int = MASTER_SEED,
) -> int:
    """Semente uint32 determinística para uma amostra (image_id, axis, severity)."""
    key = f"{master}|{image_id}|{axis}|{severity}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _UINT32


def get_rng(
    image_id: str | int,
    axis: str,
    severity: int | str,
    master: int = MASTER_SEED,
) -> np.random.Generator:
    """Gerador NumPy (PCG64) semeado deterministicamente para a amostra."""
    return np.random.default_rng(derive_seed(image_id, axis, severity, master))
