"""Testes unitários da Fase 2A — wrappers (registro), cache, métricas, calibração, estatística.

Dados sintéticos controlados: predições perfeitas vs. deslocadas, federação LVIS
ignorando categorias fora de pos∪neg, D-ECE, AUROC/AUPRC, t* k-fold, BCa + Holm/
Wilcoxon, round-trip de cache .zst/parquet e carga do registry sem baixar pesos.
"""
import numpy as np
import pytest

from visionmodels.eval import cache_io
from visionmodels.eval import calibration as cal
from visionmodels.eval import metrics_det_seg as M
from visionmodels.eval import stats as S
from visionmodels.models import Prediction, available, build, get_spec


# ==========================================================================
# Helpers de dados sintéticos
# ==========================================================================
def square_mask(h, w, x0, y0, side):
    m = np.zeros((h, w), dtype=bool)
    m[y0:y0 + side, x0:x0 + side] = True
    return m


def box_from_square(x0, y0, side):
    return [x0, y0, x0 + side, y0 + side]


def perfect_det_image(image_id=0):
    """Uma imagem com 1 GT (cat 1) e detecção perfeita score alto."""
    gt = box_from_square(10, 10, 40)
    return {
        "image_id": image_id,
        "gt_boxes": np.array([gt], float),
        "gt_cats": np.array([1]),
        "dt_boxes": np.array([gt], float),
        "dt_scores": np.array([0.95]),
        "dt_cats": np.array([1]),
    }


# ==========================================================================
# 1. Registry sem baixar pesos
# ==========================================================================
def test_registry_lists_and_builds_without_download():
    keys = available()
    assert {"sam3", "owlv2_base", "owlv2_large", "grounding_dino_base",
            "omdet_turbo", "yolo_world_l", "yoloe_l"} <= set(keys)
    for key in keys:
        m = build(key, device="cpu")
        assert m.key == key
        assert m.is_loaded is False          # nenhum peso tocado
        assert m.source == get_spec(key)[2]
    # máscaras: SAM3 e YOLOE produzem; detectores puros não
    assert build("sam3").produces_masks is True
    assert build("owlv2_base").produces_masks is False
    assert build("yoloe_l").produces_masks is True
    assert build("yolo_world_l").produces_masks is False


def test_registry_unknown_key():
    with pytest.raises(KeyError):
        build("inexistente")


def test_to_numpy_bfloat16_safe():
    """numpy não suporta bf16: to_numpy deve promover a float32; bool preservado."""
    torch = pytest.importorskip("torch")
    from visionmodels.models.base import to_numpy

    t = torch.tensor([0.5, 1.5], dtype=torch.bfloat16)
    arr = to_numpy(t)
    assert arr.dtype == np.float32
    assert arr == pytest.approx([0.5, 1.5], abs=1e-2)
    # máscara booleana preservada (sem cast para float)
    m = torch.tensor([[True, False]], dtype=torch.bool)
    out = to_numpy(m)
    assert out.dtype == np.bool_ and out.tolist() == [[True, False]]


# ==========================================================================
# 2. Prediction (contrato unificado + máscara -> bbox)
# ==========================================================================
def test_prediction_mask_to_box_and_topk():
    from pycocotools import mask as mu

    h = w = 64
    m = square_mask(h, w, 20, 15, 10)
    rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    pred = Prediction(
        boxes_xyxy=np.array([[20, 15, 30, 25], [0, 0, 5, 5]], float),
        scores=np.array([0.9, 0.2]),
        category_ids=np.array([1, 2]),
        masks_rle=[rle, rle],
    )
    assert len(pred) == 2
    # caixa derivada da máscara = caixa tight do quadrado (xyxy)
    bb = pred.boxes_from_mask_xyxy[0]
    assert tuple(bb.astype(int)) == (20, 15, 30, 25)
    # topk + threshold
    top = pred.topk(1, conf_threshold=0.5)
    assert len(top) == 1 and top.scores[0] == pytest.approx(0.9)


def test_prediction_length_validation():
    with pytest.raises(ValueError):
        Prediction(np.zeros((2, 4)), np.zeros(1), np.zeros(2))


# ==========================================================================
# 3. Cache I/O round-trip (.jsonl.zst + parquet)
# ==========================================================================
def _sample_records():
    from pycocotools import mask as mu

    m = square_mask(32, 32, 5, 5, 8)
    rle = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    p1 = Prediction(np.array([[1, 2, 3, 4]], float), np.array([0.8]), np.array([1]), masks_rle=[rle])
    p2 = Prediction(np.array([[5, 6, 7, 8], [0, 0, 1, 1]], float),
                    np.array([0.5, 0.005]), np.array([2, 3]))  # 2ª abaixo do threshold
    return [
        cache_io.prediction_to_record(p1, image_id=1, model="sam3"),
        cache_io.prediction_to_record(p2, image_id=2, model="owlv2_base"),
    ]


def test_cache_jsonl_zst_roundtrip(tmp_path):
    recs = _sample_records()
    path = tmp_path / "preds.jsonl.zst"
    n = cache_io.write_jsonl_zst(path, recs)
    assert n == 2
    back = list(cache_io.read_jsonl_zst(path))
    assert len(back) == 2
    # threshold do cache cru removeu a detecção com conf 0.005
    assert back[1]["scores"] == [0.5]
    # streaming -> Prediction com máscara preservada
    preds = list(cache_io.iter_predictions(path))
    assert preds[0].has_masks and preds[0].masks_rle[0]["counts"]
    assert tuple(preds[0].boxes_xyxy[0].astype(int)) == (1, 2, 3, 4)


def test_cache_parquet_roundtrip(tmp_path):
    recs = _sample_records()
    path = tmp_path / "preds.parquet"
    cache_io.write_parquet(path, recs)
    back = cache_io.read_parquet(path)
    assert len(back) == 2
    assert list(back[0]["boxes_xyxy"][0]) == [1, 2, 3, 4]
    assert back[0]["masks_rle"][0]["size"] == [32, 32]


# ==========================================================================
# 4. Métricas de detecção/segmentação
# ==========================================================================
def test_ap_perfect_vs_shifted():
    perfect = [perfect_det_image()]
    res = M.average_precision(perfect, "box")
    assert res["AP"] == pytest.approx(1.0, abs=1e-6)
    assert res["AP50"] == pytest.approx(1.0, abs=1e-6)

    shifted = perfect_det_image()
    shifted["dt_boxes"] = np.array([box_from_square(35, 35, 40)], float)  # grande deslocamento
    res_s = M.average_precision([shifted], "box")
    assert res_s["AP"] < res["AP"]


def test_coco_eval_perfect():
    res = M.coco_eval([perfect_det_image(1), perfect_det_image(2)], iou_type="bbox")
    assert res["AP"] == pytest.approx(1.0, abs=1e-6)
    assert res["AP75"] == pytest.approx(1.0, abs=1e-6)
    assert "AP_S" in res and "AP_L" in res


def test_boundary_ap_more_sensitive_than_mask():
    h = w = 128
    gt = square_mask(h, w, 30, 30, 50)
    im = {
        "image_id": 0,
        "gt_boxes": np.array([box_from_square(30, 30, 50)], float),
        "gt_cats": np.array([1]),
        "gt_masks": [gt],
        "dt_boxes": np.array([box_from_square(34, 34, 50)], float),
        "dt_scores": np.array([0.9]),
        "dt_cats": np.array([1]),
        "dt_masks": [square_mask(h, w, 34, 34, 50)],  # deslocada 4px
    }
    perfect = dict(im, dt_boxes=np.array([box_from_square(30, 30, 50)], float),
                   dt_masks=[gt])
    assert M.average_precision([perfect], "mask")["AP"] == pytest.approx(1.0, abs=1e-6)
    assert M.average_precision([perfect], "boundary")["AP"] == pytest.approx(1.0, abs=1e-6)
    mask_ap = M.average_precision([im], "mask")["AP50"]
    bnd_ap = M.average_precision([im], "boundary")["AP50"]
    # fronteira degrada ao menos tanto quanto a região (H2)
    assert bnd_ap <= mask_ap + 1e-9


def test_mask_to_box_comparison():
    h = w = 64
    gt = square_mask(h, w, 10, 10, 30)
    im = {
        "image_id": 0,
        "gt_boxes": np.array([box_from_square(10, 10, 30)], float),
        "gt_cats": np.array([1]),
        "gt_masks": [gt],
        "dt_boxes": np.array([[0, 0, 1, 1]], float),  # caixa nativa errada de propósito
        "dt_scores": np.array([0.9]),
        "dt_cats": np.array([1]),
        "dt_masks": [gt],  # máscara perfeita -> caixa derivada perfeita
    }
    # avaliado pela caixa derivada da máscara -> AP perfeito mesmo com dt_boxes ruim
    assert M.average_precision([im], "mask2box")["AP"] == pytest.approx(1.0, abs=1e-6)


def test_lvis_federation_ignores_out_of_set_detections():
    # cat 2 (rara) só é "avaliável" na img1; detecção espúria de cat2 na img0
    # (fora de pos∪neg) deve ser IGNORADA sob federação.
    img0 = {
        "image_id": 0,
        "gt_boxes": np.array([box_from_square(10, 10, 40)], float),
        "gt_cats": np.array([1]),
        "dt_boxes": np.array([box_from_square(10, 10, 40), box_from_square(60, 60, 20)], float),
        "dt_scores": np.array([0.9, 0.95]),
        "dt_cats": np.array([1, 2]),  # 2 = falso positivo fora do eval-set
        "pos_cats": {1}, "neg_cats": set(),
    }
    img1 = {
        "image_id": 1,
        "gt_boxes": np.array([box_from_square(20, 20, 40)], float),
        "gt_cats": np.array([2]),
        "dt_boxes": np.array([box_from_square(20, 20, 40)], float),
        "dt_scores": np.array([0.9]),
        "dt_cats": np.array([2]),
        "pos_cats": {2}, "neg_cats": set(),
    }
    freq = {1: "f", 2: "r"}
    fed = M.lvis_federated_ap([img0, img1], freq)
    assert fed["AP_r"] == pytest.approx(1.0, abs=1e-6)  # cat2 perfeito onde avaliado
    assert fed["AP_f"] == pytest.approx(1.0, abs=1e-6)
    # sem federação, a detecção espúria de cat2 na img0 vira FP -> AP cai
    non_fed = M.average_precision([img0, img1], "box", cat_ids=[2], federated=False)
    assert non_fed["AP"] < 1.0


def test_mpc_rpc_and_kendall():
    r = M.mpc_rpc(0.5, {"blur": [0.4, 0.3, 0.2], "jpeg": [0.45, 0.4]})
    assert r["mPC"] == pytest.approx(np.mean([0.4, 0.3, 0.2, 0.45, 0.4]))
    assert r["rPC"] == pytest.approx(r["mPC"] / 0.5)
    kt = M.kendall_tau([3, 2, 1], [3, 2, 1])
    assert kt["tau"] == pytest.approx(1.0)


def test_top1_accuracy():
    good = perfect_det_image()
    bad = perfect_det_image()
    bad["dt_boxes"] = np.array([box_from_square(60, 60, 10)], float)  # top-1 não casa
    assert M.top1_accuracy([good]) == pytest.approx(1.0)
    assert M.top1_accuracy([bad]) == pytest.approx(0.0)
    assert M.top1_accuracy([good, bad]) == pytest.approx(0.5)


# ==========================================================================
# 5. Calibração
# ==========================================================================
def test_d_ece_calibrated_vs_miscalibrated():
    calibrated = {
        "image_id": 0,
        "gt_boxes": np.array([box_from_square(10, 10, 40)], float),
        "gt_cats": np.array([1]),
        "dt_boxes": np.array([box_from_square(10, 10, 40), box_from_square(60, 60, 5)], float),
        "dt_scores": np.array([1.0, 0.0]),  # TP conf 1.0, FP conf 0.0 -> bem calibrado
        "dt_cats": np.array([1, 1]),
    }
    mis = dict(calibrated,
               dt_boxes=np.array([box_from_square(60, 60, 5)], float),
               dt_scores=np.array([0.9]), dt_cats=np.array([1]))  # FP com conf 0.9
    e_cal = cal.d_ece([calibrated], n_bins=10)["d_ece"]
    e_mis = cal.d_ece([mis], n_bins=10)["d_ece"]
    assert e_cal < 0.05
    assert e_mis > 0.5


def test_query_presence_metrics_separable():
    probs = [0.1, 0.2, 0.15, 0.8, 0.9, 0.85]
    labels = [0, 0, 0, 1, 1, 1]
    r = cal.query_presence_metrics(probs, labels)
    assert r["auroc"] == pytest.approx(1.0)
    assert r["auprc"] == pytest.approx(1.0)
    assert 0.0 <= r["ece"] <= 1.0
    assert len(r["bins"]) == 10


def test_threshold_kfold_deterministic():
    rng = np.random.default_rng(0)
    n = 200
    labels = (np.arange(n) % 2)
    scores = np.where(labels == 1, 0.8, 0.2) + rng.normal(0, 0.02, n)
    scores = np.clip(scores, 0, 1)
    ids = [f"img{i}" for i in range(n)]
    r1 = cal.optimize_threshold_kfold(ids, scores, labels, k=5, n_boot=200)
    r2 = cal.optimize_threshold_kfold(ids, scores, labels, k=5, n_boot=200)
    assert r1["t_star"] == r2["t_star"]              # determinístico
    assert 0.2 < r1["t_star"] < 0.8                  # separa as classes
    assert r1["cv_f1_mean"] > 0.95
    lo, hi = r1["t_star_ci"]
    assert lo <= r1["t_star"] <= hi


# ==========================================================================
# 6. Estatística
# ==========================================================================
def test_bootstrap_bca_mean_ci():
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 1.0, 100)
    r = S.bootstrap_bca(x, n_boot=2000)
    assert r["ci"][0] < r["estimate"] < r["ci"][1]
    assert r["estimate"] == pytest.approx(x.mean())


def test_paired_bootstrap_and_permutation_detect_difference():
    rng = np.random.default_rng(2)
    a = rng.normal(0.70, 0.03, 60)
    b = a - rng.normal(0.05, 0.01, 60)  # A consistentemente melhor
    r = S.paired_bootstrap_bca(a, b, n_boot=2000)
    assert r["estimate"] > 0 and r["ci"][0] > 0      # IC não cruza zero
    assert r["p_value"] < 0.05
    perm = S.paired_permutation_test(a, b, n_perm=2000)
    assert perm["p_value"] < 0.05


def test_cluster_bootstrap_diff_on_map():
    # mAP de A (perfeito) vs B (deslocado) sobre as mesmas imagens
    units = [perfect_det_image(i) for i in range(8)]

    def map_perfect(u):
        return M.average_precision(u, "box")["AP"]

    def map_shift(u):
        shifted = []
        for im in u:
            s = dict(im)
            s["dt_boxes"] = im["gt_boxes"] + 25.0
            shifted.append(s)
        return M.average_precision(shifted, "box")["AP"]

    r = S.cluster_bootstrap_diff(units, map_perfect, map_shift, n_boot=300)
    assert r["estimate"] > 0.0

def test_wilcoxon_holm_fdr_cliffs():
    rng = np.random.default_rng(3)
    a = rng.normal(0.8, 0.02, 40)
    b = a - 0.05
    w = S.wilcoxon_signed_rank(a, b)
    assert w["p_value"] < 0.05
    assert w["effect"]["delta"] > 0.3  # efeito grande (A > B)

    pvals = [0.001, 0.02, 0.04, 0.5]
    holm = S.holm_bonferroni(pvals)
    fdr = S.fdr_bh(pvals)
    assert holm["reject"][0] is True and holm["reject"][-1] is False
    assert fdr["reject"][0] is True
    # Holm é mais conservador que BH -> p-ajustado >=
    assert all(h >= f - 1e-12 for h, f in zip(holm["p_adjusted"], fdr["p_adjusted"]))


def test_cliffs_delta_bounds():
    assert S.cliffs_delta([1, 2, 3], [1, 2, 3])["delta"] == pytest.approx(0.0)
    assert S.cliffs_delta([10, 11, 12], [1, 2, 3])["delta"] == pytest.approx(1.0)
    assert S.cliffs_delta([10, 11, 12], [1, 2, 3])["magnitude"] == "large"
