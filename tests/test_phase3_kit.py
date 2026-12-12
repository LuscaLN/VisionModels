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


def test_production_jobs_skip_metrics_smoke_does_not(tmp_path):
    """Pré-registro §7 + OOM do job #5828: TODO job de produção (inclusive 1 shard, ex.: yoloe_s)
    roda --skip-metrics; só o smoke calcula métricas na GPU."""
    models, bench = _cfgs()
    jobs = gen.plan_jobs(models, bench, 3.0, 16)
    abl = gen.plan_ablation_jobs(models, bench, 3.0)
    assert all(j.skip_metrics for j in jobs + abl)
    assert any(j.num_shards == 1 for j in jobs)              # inclui os FAST_MODELS
    smoke = gen.smoke_job(["yolo_world_s", "sam3"])
    assert not smoke.skip_metrics
    gen.write_kit(tmp_path, jobs, smoke, gen.build_conditions(bench), list(models["models"]), "10.0",
                  abl_jobs=abl)
    for p in tmp_path.glob("run_*.sh"):
        if p.name == "run_p3_latency.sh":
            continue
        txt = p.read_text(encoding="utf-8")
        assert '--out-dir "$OUT" $SKIP_METRICS' in txt
        if p.name == "run_p3_smoke.sh":
            assert 'SKIP_METRICS=""' in txt and '[ "$NUM_SHARDS" -gt 1 ]' in txt
        else:
            assert '\nSKIP_METRICS="--skip-metrics"\n' in txt and '[ "$NUM_SHARDS" -gt 1 ]' not in txt
    for m in ("yoloe_s", "yoloe_l"):
        assert 'SKIP_METRICS="--skip-metrics"' in (tmp_path / f"run_p3_{m}.sh").read_text(encoding="utf-8")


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


def test_trilayer_default_conditions_frozen():
    """Decisão do Gestor #3: clean + 6 degradações representativas no Tri-Layer (7)."""
    models, bench = _cfgs()
    assert gen.TRILAYER_CONDITIONS == ["clean", "low_light:3", "defocus_blur:3", "motion_blur:3",
                                       "resolution:3", "realesrgan:moderate", "bsrgan:moderate"]
    jobs = gen.plan_jobs(models, bench, 3.0, 16, only=["owlv2_base", "sam3"])
    for j in jobs:
        assert j.conditions["occluded_coco"] == gen.TRILAYER_CONDITIONS
        assert j.conditions["separated_coco"] == gen.TRILAYER_CONDITIONS
        assert len(j.conditions["coco_val2017"]) == 37
    rb = _load("run_benchmark")
    for c in gen.TRILAYER_CONDITIONS:
        rb.parse_condition(c)


def test_ablation_block_occlusion_and_resolution_native():
    """Decisão do Gestor #4: occlusion (3 tiers) + resolution_native (5) em COCO, shards <= ~3-4h."""
    models, bench = _cfgs()
    rb = _load("run_benchmark")
    assert gen.ABLATION_CONDITIONS == ["occlusion:light", "occlusion:moderate", "occlusion:severe"] + [
        f"resolution_native:{k}" for k in range(1, 6)]
    for c in gen.ABLATION_CONDITIONS:
        assert rb.condition_needs_gt(c)
    abl = gen.plan_ablation_jobs(models, bench, target_hours=3.0)
    assert {j.model for j in abl} == set(models["models"])
    for j in abl:
        assert j.datasets == ["coco_val2017"] and j.run_tag == "abl"
        assert j.conditions["coco_val2017"] == gen.ABLATION_CONDITIONS
        assert j.est_hours <= 3.0 + 1e-9          # cabe em max_time: 4h com folga
        assert "_abl" in j.id and j.run_id.endswith("_abl")
    sam3 = [j for j in abl if j.model == "sam3"]
    assert sam3[0].max_images["coco_val2017"] == 2000 and len(sam3) > 1
    assert all(j.skip_metrics for j in sam3)


def test_smoke_covers_new_conditions():
    smoke = gen.smoke_job(["yolo_world_s", "sam3"])
    assert smoke.max_time == "30m" and all(n == 8 for n in smoke.max_images.values())
    allc = [c for cs in smoke.conditions.values() for c in cs]
    assert any(c.startswith("occlusion:") for c in smoke.conditions["coco_val2017"])
    assert any(c.startswith("resolution_native:") for c in smoke.conditions["coco_val2017"])
    assert set(smoke.datasets) == {"lvis_minival_federated", "coco_val2017", "occluded_coco", "separated_coco"}
    assert "realesrgan:light" in allc               # alias light->mild da Trilha B
    rb = _load("run_benchmark")
    for c in allc:
        rb.parse_condition(c)


def test_write_kit_with_ablation(tmp_path):
    models, bench = _cfgs()
    jobs = gen.plan_jobs(models, bench, 3.0, 16, only=["yolo_world_s", "sam3"])
    abl = gen.plan_ablation_jobs(models, bench, 3.0, only=["yolo_world_s", "sam3"])
    smoke = gen.smoke_job(["yolo_world_s", "sam3"])
    gen.write_kit(tmp_path, jobs, smoke, gen.build_conditions(bench), ["yolo_world_s"], "10.0", abl_jobs=abl)
    run = (tmp_path / "run_p3_sam3_abl.sh").read_text(encoding="utf-8")
    assert "--run-tag abl" in run and "occlusion:severe" in run and "resolution_native:5" in run
    assert "--dataset coco_val2017" in run and "lvis" not in run.split("OUT=")[1]
    main = (tmp_path / "run_p3_sam3.sh").read_text(encoding="utf-8")
    assert "--run-tag" not in main and "bsrgan:moderate" in main
    smoke_run = (tmp_path / "run_p3_smoke.sh").read_text(encoding="utf-8")
    assert "occlusion:moderate" in smoke_run and "resolution_native:3" in smoke_run
    assert yaml.safe_load((tmp_path / "job_p3_smoke.yaml").read_text(encoding="utf-8"))["max_time"] == "30m"
    man = (tmp_path / "MANIFEST.md").read_text(encoding="utf-8")
    assert "FROZEN" in man and "resolution_native" in man and "M_vis" in man
    for p in tmp_path.iterdir():
        assert b"\r\n" not in p.read_bytes()


def test_committed_kit_in_sync_with_generator():
    """sauron_jobs/phase3/ deve ser exatamente o que o gerador produz (sem edição à mão)."""
    import tempfile

    models, bench = _cfgs()
    jobs = gen.plan_jobs(models, bench, 3.0, 16)
    abl = gen.plan_ablation_jobs(models, bench, 3.0)
    smoke = gen.smoke_job(["yolo_world_s", "sam3"])
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        gen.write_kit(out, jobs, smoke, gen.build_conditions(bench), list(models["models"]), "10.0",
                      abl_jobs=abl)
        kit = ROOT / "sauron_jobs" / "phase3"
        gen_files = {p.name: p.read_bytes() for p in out.iterdir()}
        kit_files = {p.name: p.read_bytes() for p in kit.iterdir()
                     if p.suffix in (".yaml", ".sh") or p.name == "MANIFEST.md"}
        assert gen_files.keys() == kit_files.keys()
        for name, data in gen_files.items():
            assert kit_files[name] == data, f"{name} fora de sincronia: rode scripts/generate_phase3_jobs.py"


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
