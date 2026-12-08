"""Testes unitários da Fase 1 — pipeline de degradação determinístico + métricas base.

Cobre: determinismo bit-a-bit, preservação de dimensões, invariância da caixa
amodal vs. redução da máscara visível na oclusão, monotonicidade de PSNR/SSIM por
severidade, e sanidade de Boundary-IoU / mask->bbox.

Não exige LPIPS/NIQE (pesados; validados no job da B200).
"""
import hashlib

import numpy as np
import pytest

from visionmodels.degradation import track_a as A
from visionmodels.degradation import track_b as B
from visionmodels.eval.boundary_iou import boundary_iou, mask_iou
from visionmodels.eval.mask_to_bbox import mask_to_bbox
from visionmodels.eval.iqa import psnr, ssim
from visionmodels.utils.seeding import derive_seed, get_rng


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
def make_image(h=256, w=256) -> np.ndarray:
    """Imagem sintética determinística 'natural-ish' (gradientes + formas)."""
    import cv2
    yy, xx = np.mgrid[0:h, 0:w]
    r = (xx * 255 // w).astype(np.uint8)
    g = (yy * 255 // h).astype(np.uint8)
    b = ((xx + yy) * 255 // (h + w)).astype(np.uint8)
    img = np.stack([r, g, b], axis=2).astype(np.uint8)
    cv2.circle(img, (w // 3, h // 2), 40, (240, 30, 30), -1)
    cv2.rectangle(img, (w // 2, h // 4), (w - 20, h // 2), (20, 200, 60), -1)
    cv2.circle(img, (2 * w // 3, 2 * h // 3), 30, (40, 60, 230), -1)
    return img


def make_mask(h=256, w=256) -> np.ndarray:
    import cv2
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(m, (w // 2, h // 2), 60, 1, -1)
    return m.astype(bool)


def sha(img: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


IMG = make_image()
MASK = make_mask()
PIXEL_AXES = ["low_light", "overexposure", "resolution", "defocus_blur", "motion_blur", "jpeg"]


def apply_axis(axis, img, severity):
    rng = get_rng("img0", axis, severity)
    if axis == "low_light":
        return A.low_light(img, severity, rng)
    if axis == "overexposure":
        return A.overexposure(img, severity, rng)
    if axis == "resolution":
        return A.resolution(img, severity, mode="downup")
    if axis == "defocus_blur":
        return A.defocus_blur(img, severity, rng)
    if axis == "motion_blur":
        return A.motion_blur(img, severity, rng)
    if axis == "jpeg":
        return A.jpeg(img, severity, rng)
    raise AssertionError(axis)


# --------------------------------------------------------------------------
# Seeding
# --------------------------------------------------------------------------
def test_seed_deterministic_and_uint32():
    s1 = derive_seed("img0", "jpeg", 3)
    s2 = derive_seed("img0", "jpeg", 3)
    assert s1 == s2
    assert 0 <= s1 <= 0xFFFFFFFF
    assert derive_seed("img0", "jpeg", 3) != derive_seed("img0", "jpeg", 4)
    assert derive_seed("img0", "jpeg", 3) != derive_seed("img1", "jpeg", 3)


# --------------------------------------------------------------------------
# Determinismo bit-a-bit (Trilha A)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("axis", PIXEL_AXES)
@pytest.mark.parametrize("severity", A.SEVERITIES)
def test_track_a_deterministic(axis, severity):
    out1 = apply_axis(axis, IMG, severity)
    out2 = apply_axis(axis, IMG, severity)
    assert sha(out1) == sha(out2), f"{axis} sev{severity} nao-determinístico"


@pytest.mark.parametrize("axis", PIXEL_AXES)
def test_track_a_shape_preserved(axis):
    out = apply_axis(axis, IMG, 3)
    assert out.shape == IMG.shape
    assert out.dtype == np.uint8


def test_resolution_native_returns_scale():
    small, scale = A.resolution(IMG, 3, mode="native")
    assert 0 < scale < 1
    assert small.shape[0] < IMG.shape[0] and small.shape[1] < IMG.shape[1]
    # determinismo
    small2, scale2 = A.resolution(IMG, 3, mode="native")
    assert scale == scale2 and sha(small) == sha(small2)


# --------------------------------------------------------------------------
# Determinismo bit-a-bit (Trilha B)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tier", B.TIERS)
def test_realesrgan_deterministic_and_grid(tier):
    r1 = get_rng("img0", "track_b:realesrgan", tier)
    r2 = get_rng("img0", "track_b:realesrgan", tier)
    o1, m1 = B.realesrgan_2nd_order(IMG, tier, r1)
    o2, m2 = B.realesrgan_2nd_order(IMG, tier, r2)
    assert sha(o1) == sha(o2)
    assert o1.shape == IMG.shape and o1.dtype == np.uint8
    assert m1["tier"] == tier and len(m1["rounds"]) == 2


@pytest.mark.parametrize("tier", B.TIERS)
def test_bsrgan_deterministic_and_grid(tier):
    r1 = get_rng("img0", "track_b:bsrgan", tier)
    r2 = get_rng("img0", "track_b:bsrgan", tier)
    o1, m1 = B.bsrgan_shuffle(IMG, tier, r1)
    o2, m2 = B.bsrgan_shuffle(IMG, tier, r2)
    assert sha(o1) == sha(o2)
    assert o1.shape == IMG.shape
    assert set(m1["order"]) == {"blur", "down", "noise", "jpeg"}


# --------------------------------------------------------------------------
# Oclusão: caixa amodal invariante; máscara visível reduz com a severidade
# --------------------------------------------------------------------------
def test_occlusion_amodal_invariant_and_visible_monotonic():
    amodal_ref = None
    ratios = {}
    for tier in ("light", "moderate", "severe"):
        rng = get_rng("img0", f"occlusion:{tier}", tier)
        res = A.occlusion_synth(IMG, MASK, tier, rng)
        # caixa amodal = bbox do objeto inteiro, independente do tier
        if amodal_ref is None:
            amodal_ref = res.amodal_bbox
        assert res.amodal_bbox == amodal_ref
        # máscara visível é subconjunto da máscara original
        assert np.all(MASK[res.visible_mask])
        assert res.visible_mask.shape == MASK.shape
        ratios[tier] = res.achieved_visible_ratio
    # mais severo -> menos área visível
    assert ratios["light"] > ratios["moderate"] > ratios["severe"]
    # tiers na faixa esperada (com tolerância de discretização)
    assert ratios["light"] > 0.70
    assert ratios["severe"] < 0.55


def test_occlusion_deterministic():
    r1 = get_rng("img0", "occlusion:moderate", "moderate")
    r2 = get_rng("img0", "occlusion:moderate", "moderate")
    a = A.occlusion_synth(IMG, MASK, "moderate", r1)
    b = A.occlusion_synth(IMG, MASK, "moderate", r2)
    assert sha(a.image) == sha(b.image)
    assert sha(a.visible_mask.astype(np.uint8)) == sha(b.visible_mask.astype(np.uint8))


# --------------------------------------------------------------------------
# Monotonicidade de PSNR/SSIM por severidade
# --------------------------------------------------------------------------
@pytest.mark.parametrize("axis", ["low_light", "defocus_blur", "jpeg", "resolution", "motion_blur"])
def test_psnr_ssim_monotonic_degradation(axis):
    psnrs, ssims = [], []
    for sev in A.SEVERITIES:
        deg = apply_axis(axis, IMG, sev)
        psnrs.append(psnr(IMG, deg))
        ssims.append(ssim(IMG, deg))
    # endpoints: sev5 claramente pior que sev1
    assert psnrs[0] > psnrs[-1], f"{axis} PSNR nao caiu: {psnrs}"
    assert ssims[0] > ssims[-1], f"{axis} SSIM nao caiu: {ssims}"
    # não-crescente com tolerância pequena (ruído determinístico pode oscilar levemente)
    for i in range(len(psnrs) - 1):
        assert psnrs[i + 1] <= psnrs[i] + 1.0, f"{axis} PSNR nao-monotono: {psnrs}"


def test_overexposure_brightens():
    means = [apply_axis("overexposure", IMG, sev).mean() for sev in A.SEVERITIES]
    assert means[0] < means[-1]  # mais ganho -> mais claro


# --------------------------------------------------------------------------
# Boundary-IoU e mask->bbox
# --------------------------------------------------------------------------
def test_boundary_iou_identity_and_shift():
    assert boundary_iou(MASK, MASK) == pytest.approx(1.0)
    empty = np.zeros_like(MASK)
    assert boundary_iou(empty, empty) == pytest.approx(1.0)
    shifted = np.roll(MASK, 15, axis=1)
    biou = boundary_iou(MASK, shifted)
    miou = mask_iou(MASK, shifted)
    assert 0.0 <= biou < 1.0
    # fronteira é mais sensível a deslocamento que a região (motiva H2)
    assert biou <= miou + 1e-6


def test_mask_to_bbox_exact():
    m = np.zeros((20, 20), dtype=bool)
    m[5:11, 3:8] = True  # ys 5..10 (h=6), xs 3..7 (w=5)
    assert mask_to_bbox(m) == (3, 5, 5, 6)
    assert mask_to_bbox(np.zeros((5, 5), dtype=bool)) is None
