"""Kit da Fase 3: gerador de jobs --ephemeral + benchmark de latência (sem GPU)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

from visionmodels.models.base import Prediction

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    modname = f"_p3_{name}"
    spec = importlib.util.spec_from_file_location(modname, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod  # dataclasses exige o módulo registrado
    spec.loader.exec_module(mod)
    return mod


gen = _load("generate_phase3_jobs")
lat = _load("run_latency_benchmark")


def _cfgs():
    return gen.load_configs(ROOT / "configs" / "models.yaml", ROOT / "configs" / "benchmark.yaml")


def test_conditions_match_matrix():
    _, bench = _cfgs()
    conds = gen.build_conditions(bench)
    assert len(conds) == bench["matrix"]["conditions_per_image"] == 37
    assert conds[0] == "clean" and "realesrgan:severe" in conds and "bsrgan:light" in conds
    # todas parseáveis pelo runner
    rb = _load("run_benchmark")
    for c in conds:
        rb.parse_condition(c)


def test_plan_grouping_and_sharding():
    models, bench = _cfgs()
    jobs = gen.plan_jobs(models, bench, target_hours=3.0, max_shards=16, trilayer_conditions=["clean"])
    by_model = {}
    for j in jobs:
        by_model.setdefault(j.model, []).append(j)
    assert set(by_model) == set(models["models"])
    for m in gen.FAST_MODELS:
        assert len(by_model[m]) == 1 and by_model[m][0].num_shards == 1
    for m in ("sam3", "grounded_sam2", "ape"):
        js = by_model[m]
        assert len(js) > 1 and [j.shard_idx for j in js] == list(range(js[0].num_shards))
        assert all(j.skip_metrics for j in js)
    sam3 = by_model["sam3"][0]
    assert sam3.max_images["coco_val2017"] == 2000          # subset per-concept
    assert sam3.max_images["lvis_minival_federated"] is None
    assert sam3.conditions["occluded_coco"] == ["clean"]


def test_write_kit_files(tmp_path):
    models, bench = _cfgs()
    jobs = gen.plan_jobs(models, bench, 3.0, 4, ["clean"], only=["yolo_world_s", "sam3"])
    smoke = gen.smoke_job(["yolo_world_s"])
    written = gen.write_kit(tmp_path, jobs, smoke, gen.build_conditions(bench), ["yolo_world_s"], "10.0")
    names = {p.name for p in written}
    assert "MANIFEST.md" in names and "job_p3_latency.yaml" in names
    for p in written:
        assert b"\r\n" not in p.read_bytes(), f"{p.name} não é LF"
    for p in tmp_path.glob("job_*.yaml"):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert cfg["ephemeral"] is True and cfg["vram"] == 20 and cfg["memory"] == "32g"
        assert cfg["workspace"] == "VisionModels"
        assert cfg["script"] == p.name.replace("job_", "wrap_").replace(".yaml", ".sh")
        assert (tmp_path / cfg["script"]).exists()
        assert cfg["max_time"] in ("4h", "30m")
    run = (tmp_path / "run_p3_sam3.sh").read_text(encoding="utf-8")
    for needle in ("WANDB_MODE=disabled", 'YOLO_CONFIG_DIR="${HF_HOME}/ultralytics"', "PYTHONNOUSERSITE=1",
                   "TORCH_CUDA_ARCH_LIST=10.0", ". .venv/bin/activate", ". ./.env",
                   "--resume --compute-iqa", "python -u scripts/run_benchmark.py"):
        assert needle in run
    wrap = (tmp_path / "wrap_p3_sam3_s01of04.sh").read_text(encoding="utf-8")
    assert "run_p3_sam3.sh 1 4" in wrap and len(wrap) <= 4096


class _Dummy:
    def __init__(self):
        self.n_encode = 0

    def load(self):
        pass

    def encode_text(self, prompts):
        self.n_encode += 1

    def predict(self, img, prompts, conf_threshold=0.01):
        return Prediction(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))


def test_latency_measure_dummy():
    d = _Dummy()
    imgs = [np.zeros((8, 8, 3), np.uint8)] * 3
    r = lat.measure_model(d, imgs, ["a", "b"], n=20, warmup=3)
    assert r["cold"]["n"] == r["warm"]["n"] == 20
    assert r["warmup"] == 3 and r["peak_vram_mb"] is None
    assert d.n_encode == 1 + 1 + 20  # process-cold + pré-warmup + 1 por execução fria
    s = lat.summarize([1, 2, 3, 4, 100])
    assert s["p50"] == 3 and s["p95"] > 4


def test_latency_run_isolates_failures():
    def factory(key, dev):
        if key == "bad":
            raise RuntimeError("boom")
        return _Dummy()

    res = lat.run(["ok", "bad"], [np.zeros((4, 4, 3), np.uint8)], ["x"], n=2, warmup=0,
                  device="cpu", model_factory=factory)
    assert res["models"]["ok"]["status"] == "ok"
    assert res["models"]["bad"]["status"] == "failed"
