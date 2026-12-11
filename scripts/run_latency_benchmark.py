#!/usr/bin/env python
"""run_latency_benchmark.py — RQ5 / H5: latência FRIA vs. QUENTE, p50/p95, VRAM pico.

Protocolo (pré-registrado em docs/PREREGISTRATION.md §6.1 "Custo"):
  - Vocabulário: as 80 classes COCO (mesmo para todos os modelos).
  - Imagens: `--n` (default 200) imagens do COCO val2017, amostragem estratificada
    determinística (seed-mestre), batch 1, sem degradação.
  - Process-cold: 1ª chamada `encode_text + predict` logo após `load()` (inclui
    alocação/autotune) — registrada à parte, fora de p50/p95.
  - Warm-up: `--warmup` (default 10) chamadas descartadas.
  - **Fria (por execução):** `encode_text(vocab) + predict(img)` — re-codifica a
    consulta de texto a cada imagem (cenário "vocabulário muda a cada pedido").
  - **Quente (por execução):** `predict(img)` com o texto já em cache (cenário
    "vocabulário fixo"). Para wrappers sem cache de texto (encode_text no-op),
    fria ≈ quente por construção — é exatamente o que H5 testa.
  - Fria e quente são intercaladas por imagem (reduz deriva térmica/clock).
  - `torch.cuda.synchronize()` antes/depois de cada medida; VRAM pico via
    `torch.cuda.max_memory_allocated` (resetado por modelo).
  - Hardware: B200 MIG 3g.90gb (sm_100) agora; V100 32 GB (sm_70) quando
    disponível — mesmo script, `--out` diferente.

Checkpoint: o JSON de saída é regravado atomicamente após cada modelo; `--resume`
pula modelos já gravados com status ok (jobs efêmeros com max_time).
Caminho frio: `clear_text_cache()` (se o wrapper tiver cache de texto) antes de
cada `encode_text` cronometrado — a fria re-codifica o texto de verdade.

Saída: JSON com ambiente + por modelo {load_s, process_cold_s, cold/warm/text
{p50, p95, mean, n}, peak_vram_mb, status}. Funções importáveis (testes usam um
modelo dummy, sem GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def summarize(xs: Sequence[float]) -> Dict:
    a = np.asarray(list(xs), float)
    if a.size == 0:
        return {"n": 0, "p50": None, "p95": None, "mean": None}
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(a.mean()),
    }


class _Timer:
    """perf_counter com sincronização CUDA opcional (torch pode ser None)."""

    def __init__(self, torch=None, device: str = "cpu"):
        self.cuda = torch is not None and str(device).startswith("cuda") and torch.cuda.is_available()
        self.torch = torch

    def sync(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize()

    def __call__(self, fn: Callable[[], object]) -> float:
        self.sync()
        t0 = time.perf_counter()
        fn()
        self.sync()
        return time.perf_counter() - t0


def _drop_text_cache(model) -> None:
    """Invalida caches de texto do wrapper (ex.: cache por classe do YOLO-World/YOLOE).

    Sem isto a medida "fria" viraria um acerto de cache e subestimaria o custo do
    text encoder. Wrappers sem cache não expõem o método (no-op).
    """
    fn = getattr(model, "clear_text_cache", None)
    if callable(fn):
        fn()


def measure_model(
    model,
    images: List[np.ndarray],
    prompts: Sequence[str],
    n: int = 200,
    warmup: int = 10,
    torch=None,
    device: str = "cpu",
) -> Dict:
    """Mede um modelo JÁ instanciado (load() é chamado aqui e cronometrado)."""
    timer = _Timer(torch, device)
    if timer.cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    out: Dict = {}
    out["load_s"] = timer(model.load) if hasattr(model, "load") else 0.0

    img0 = images[0]
    _drop_text_cache(model)
    out["process_cold_s"] = timer(lambda: (model.encode_text(prompts), model.predict(img0, prompts)))

    model.encode_text(prompts)
    for i in range(max(0, warmup)):
        model.predict(images[i % len(images)], prompts)

    cold, warm, text = [], [], []
    for i in range(n):
        img = images[i % len(images)]
        _drop_text_cache(model)  # FRIA: o texto é re-codificado de verdade (fora do cronômetro)
        t_text = timer(lambda: model.encode_text(prompts))
        t_pred = timer(lambda: model.predict(img, prompts))
        cold.append(t_text + t_pred)
        text.append(t_text)
        warm.append(timer(lambda: model.predict(img, prompts)))  # texto já em cache

    out["cold"] = summarize(cold)
    out["warm"] = summarize(warm)
    out["text_encode"] = summarize(text)
    out["cold_over_warm_p50"] = (out["cold"]["p50"] / out["warm"]["p50"]) if out["warm"]["p50"] else None
    out["peak_vram_mb"] = (torch.cuda.max_memory_allocated() / 2**20) if timer.cuda else None
    out["n"] = n
    out["warmup"] = warmup
    return out


def env_info(torch=None, device: str = "cpu") -> Dict:
    info: Dict = {"utc": datetime.now(timezone.utc).isoformat(), "device": device}
    if torch is not None:
        info["torch"] = torch.__version__
        info["cuda_build"] = getattr(torch.version, "cuda", None)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            info["device_name"] = torch.cuda.get_device_name()
            info["sm"] = f"sm_{cap[0]}{cap[1]}"
            info["total_vram_mb"] = torch.cuda.get_device_properties(0).total_memory / 2**20
    return info


def load_images(n: int, data_root: str) -> List[np.ndarray]:
    from visionmodels.data import load_dataset

    from run_benchmark import load_image_rgb  # noqa: E402  (scripts/ no sys.path)

    bundle = load_dataset("coco_val2017", data_root=data_root, max_images=n, want_masks=False)
    return [load_image_rgb(s.path) for s in bundle.samples]


def atomic_write_json(path: Path, obj: Dict) -> None:
    """Grava JSON de forma atômica (tmp no mesmo diretório + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_previous(path: Optional[Path]) -> Dict[str, Dict]:
    """Modelos já concluídos com status 'ok' num JSON anterior (para --resume)."""
    if path is None or not Path(path).exists():
        return {}
    try:
        prev = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in (prev.get("models") or {}).items()
            if isinstance(v, dict) and v.get("status") == "ok"}


def run(models: Sequence[str], images: List[np.ndarray], prompts: Sequence[str], n: int, warmup: int,
        device: str, model_factory: Optional[Callable] = None, torch=None,
        out_path: Optional[Path] = None, resume: bool = False) -> Dict:
    """Mede `models` em sequência.

    Se `out_path` é dado, o JSON é regravado atomicamente após CADA modelo
    (preempção não perde o que já foi medido). Com `resume=True`, modelos já
    gravados com status 'ok' em `out_path` são reaproveitados sem re-medir
    (falhas são re-tentadas).
    """
    if model_factory is None:
        from visionmodels.models import build as _build
        model_factory = lambda k, dev: _build(k, device=dev)  # noqa: E731
    result = {"env": env_info(torch, device), "protocol": {
        "n": n, "warmup": warmup, "vocab": "coco80", "n_prompts": len(prompts),
        "cold": "encode_text + predict por execução", "warm": "predict com texto em cache",
    }, "models": {}}
    done = load_previous(out_path) if resume else {}
    for key in models:
        if key in done:
            print(f"## latência: {key} — resume: já medido, pulando", flush=True)
            result["models"][key] = dict(done[key], resumed=True)
            continue
        print(f"## latência: {key}", flush=True)
        try:
            model = model_factory(key, device)
            r = measure_model(model, images, prompts, n=n, warmup=warmup, torch=torch, device=device)
            r["status"] = "ok"
            print(f"   cold p50={r['cold']['p50']:.4f}s p95={r['cold']['p95']:.4f}s | "
                  f"warm p50={r['warm']['p50']:.4f}s p95={r['warm']['p95']:.4f}s | "
                  f"VRAM pico={r['peak_vram_mb']} MB", flush=True)
        except Exception as e:  # um modelo falho não derruba o job
            r = {"status": "failed", "error": f"{type(e).__name__}: {e}",
                 "trace_tail": traceback.format_exc().splitlines()[-6:]}
            print(f"   FALHOU: {r['error']}", flush=True)
        result["models"][key] = r
        if out_path is not None:
            atomic_write_json(out_path, result)
        model = None
        if torch is not None and str(device).startswith("cuda") and torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    if out_path is not None:
        atomic_write_json(out_path, result)
    return result


def main() -> None:
    from visionmodels.data.datasets import COCO80

    ap = argparse.ArgumentParser(description="RQ5: latência fria vs. quente (p50/p95) + VRAM pico")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/phase3_latency/latency_b200.json")
    ap.add_argument("--resume", action="store_true",
                    help="reaproveita modelos já gravados com status ok em --out")
    args = ap.parse_args()

    import torch

    prompts = [COCO80[k] for k in sorted(COCO80)]
    images = load_images(args.n, args.data_root)
    out = Path(args.out)
    run(args.models, images, prompts, args.n, args.warmup, args.device, torch=torch,
        out_path=out, resume=args.resume)
    print(f"[done] latência -> {out}", flush=True)


if __name__ == "__main__":
    main()
