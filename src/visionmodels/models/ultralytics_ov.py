"""YOLO-World (L/S) e YOLOE (L/S) via `ultralytics` — detecção OV tempo-real.

Regra 7 Sauron — NENHUM peso no cwd do projeto:
  - `YOLO_CONFIG_DIR` -> `$HF_HOME/ultralytics/config` (definido ANTES do 1º import
    de `ultralytics`, que lê a env na importação);
  - `settings['weights_dir']` -> `$HF_HOME/ultralytics`;
  - o `.pt` é sempre pedido por CAMINHO ABSOLUTO em `$HF_HOME/ultralytics/<nome>`
    (`attempt_download_asset` baixa no caminho pedido; com nome nu baixaria no cwd);
  - load/set_classes rodam com cwd temporário = `$HF_HOME/ultralytics`, pois
    YOLOE baixa o encoder de texto (`mobileclip_blt.ts`) por nome relativo;
  - `clip.load` (YOLO-World) recebe `download_root=$HF_HOME/ultralytics/clip`.

YOLO-World pré-codifica o vocabulário (`txt_feats`) e YOLOE-seg usa
`set_classes(names, embeddings)`; em ambos o wrapper mantém um cache de
embeddings POR NOME DE CLASSE (ver `encode_text`), crucial no LVIS federado.
YOLOE devolve máscaras, convertidas para RLE COCO.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, mask_to_rle, to_numpy


def _hf_home() -> str:
    return os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


def _weights_dir() -> str:
    """Diretório de pesos dentro de HF_HOME (sem poluir o cwd)."""
    d = Path(_hf_home()) / "ultralytics"
    d.mkdir(parents=True, exist_ok=True)
    return str(d.resolve())


def configure_cache() -> str:
    """Aponta config/pesos do ultralytics para HF_HOME. Chamar ANTES de importar ultralytics."""
    wdir = _weights_dir()
    cfg = Path(wdir) / "config"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg))
    return wdir


def weight_path(source: str) -> str:
    """Caminho ABSOLUTO do peso em HF_HOME/ultralytics (download vai direto pra lá)."""
    if os.path.isabs(source):
        return source
    return os.path.join(_weights_dir(), os.path.basename(source))


@contextlib.contextmanager
def _in_dir(path: str):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _patch_clip_download_root(root: str) -> None:
    """Faz `clip.load` (usado pelo YOLO-World) baixar para HF_HOME, não ~/.cache/clip."""
    try:
        import clip  # type: ignore
    except Exception:
        return
    if getattr(clip.load, "_vm_patched", False):
        return
    orig = clip.load

    def load(name, *args, **kwargs):
        kwargs.setdefault("download_root", root)
        return orig(name, *args, **kwargs)

    load._vm_patched = True  # type: ignore[attr-defined]
    clip.load = load


class UltralyticsOVModel(BaseOVModel):
    @property
    def produces_masks(self) -> bool:  # type: ignore[override]
        s = os.path.basename(self.source).lower()
        return "seg" in s or "yoloe" in s

    @property
    def is_yoloe(self) -> bool:
        return "yoloe" in os.path.basename(self.source).lower()

    def load(self) -> None:
        if self._loaded:
            return
        wdir = configure_cache()
        import torch
        from ultralytics import YOLO

        try:
            from ultralytics import settings as ul_settings

            ul_settings.update({"weights_dir": wdir})
        except Exception:  # pragma: no cover - versões antigas
            pass
        _patch_clip_download_root(os.path.join(wdir, "clip"))
        self._torch = torch
        self._wdir = wdir
        self.weight_path = weight_path(self.source)
        with _in_dir(wdir):
            self.model = YOLO(self.weight_path)
        self.device_id = 0 if (str(self.device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self._classes: Optional[List[str]] = None
        self._txt_cache: Dict[str, object] = {}
        self.text_encoder_calls = 0  # nº de chamadas ao text encoder (telemetria/testes)
        self.text_encoded_names = 0  # nº de nomes efetivamente codificados
        self._loaded = True

    # ------------------------------------------------------------------
    # Cache de embeddings de texto POR NOME DE CLASSE
    # ------------------------------------------------------------------
    # LVIS federado: cada imagem consulta uma lista pos ∪ neg diferente (~15 de
    # 1203 classes). `set_classes(lista)` re-codificava a lista inteira a cada
    # imagem (e o YOLOE ainda reconstruía o MobileCLIP a cada chamada, pois
    # `YOLOEModel.get_text_pe` usa `cache_clip_model=False` por padrão) ->
    # 8-10 s/img. Aqui cada nome passa pelo text encoder UMA vez; depois o
    # tensor (1, N, D) é montado por concatenação e injetado no modelo.
    #
    # Equivalência exata: tokenização com contexto fixo (77) + encoder +
    # L2-normalize (+ `reprta` e normalize no YOLOE) são todos por linha, então a
    # linha de uma classe não depende das demais classes do lote. Guardamos o
    # tensor exatamente como `get_text_pe` devolve (mesmo dtype/device) e o
    # resultado montado tem o mesmo shape (1, N, D) que `set_classes` produziria.

    def clear_text_cache(self) -> None:
        """Esvazia o cache por classe (o próximo encode_text re-codifica de verdade)."""
        self._txt_cache = {}
        self._classes = None

    def _inner(self):
        """`WorldModel` / `YOLOEModel` (nn.Module) dentro do wrapper `ultralytics.Model`."""
        return getattr(self.model, "model", None)

    def _raw_text_pe(self, names: List[str]):
        """Chama o text encoder do ultralytics para `names` -> tensor (1, k, D)."""
        inner = self._inner()
        if inner is not None and hasattr(inner, "get_text_pe"):
            try:  # mantém o encoder em memória (YOLOE recarregaria o .ts a cada chamada)
                return inner.get_text_pe(names, cache_clip_model=True)
            except TypeError:  # versões antigas sem o kwarg
                return inner.get_text_pe(names)
        return self.model.get_text_pe(names)

    def _supports_txt_cache(self) -> bool:
        inner = self._inner()
        if inner is None or not hasattr(inner, "get_text_pe"):
            return False
        if self.is_yoloe:
            return hasattr(self.model, "set_classes")
        return hasattr(inner, "txt_feats")

    def _assemble(self, classes: List[str]):
        torch = self._torch
        missing = list(dict.fromkeys(c for c in classes if c not in self._txt_cache))
        if missing:
            feats = self._raw_text_pe(missing)  # (1, k, D)
            feats = feats.reshape(-1, len(missing), feats.shape[-1])[0]
            for name, row in zip(missing, feats):
                self._txt_cache[name] = row
            self.text_encoder_calls += 1
            self.text_encoded_names += len(missing)
        return torch.stack([self._txt_cache[c] for c in classes], 0).unsqueeze(0)  # (1, N, D)

    # ------------------------------------------------------------------
    # Injeção do vocabulário no modelo original E na cópia do predictor
    # ------------------------------------------------------------------
    # ultralytics 8.4.230: na 1ª `Model.predict`, `BasePredictor.setup_model` faz
    # `deepcopy(model)` e cria `AutoBackend(fuse=True)`; o nn.Module que roda de
    # fato fica em `predictor.model.backend.model` (`PyTorchBackend.load_model`) e
    # os nomes em `predictor.model.backend.names` (dict via `check_class_names`;
    # `AutoBackend.__getattr__` delega para `backend`). O predictor é REUSADO
    # enquanto os args de setup não mudam, então mexer só no modelo original
    # deixava a cópia congelada com `txt_feats`/`pe`/`nc`/`names` da 1ª imagem
    # (YOLO-World: `cls >= len(classes)` -> IndexError). `YOLOE.set_classes`
    # resolvia isso zerando `self.predictor` a cada troca -> deepcopy + fuse +
    # warmup por imagem (~0,7 s/img).
    #
    # `fuse=True` é seguro para atualização in-place: `BaseModel.fuse` chama
    # `Detect.fuse()` SEM argumentos, que em `YOLOEDetect.fuse(None)` só remove o
    # ramo `one2one_*` não usado — NÃO funde o texto em `cv3`, não troca `reprta`
    # e não seta `is_fused`. `YOLOEModel.predict` lê `self.pe` a cada forward
    # (`get_cls_pe(None, None)`), `YOLOEDetect.forward_head` recalcula `nc` a
    # partir de `pe`, e `WorldModel.predict` lê `self.txt_feats` +
    # `WorldDetect.nc` a cada forward. Basta trocar esses atributos (no device/
    # dtype dos parâmetros da cópia, que pode estar em CUDA/FP16) e os `names`.

    @staticmethod
    def _names_dict(names: List[str]) -> Dict[int, str]:
        try:
            from ultralytics.nn.autobackend import check_class_names

            return check_class_names(list(names))
        except Exception:  # sem ultralytics (testes) / versões antigas
            return {i: str(n) for i, n in enumerate(names)}

    def _predictor_net(self):
        """(AutoBackend, backend, nn.Module) congelados no predictor atual, ou None."""
        pred = getattr(self.model, "predictor", None)
        if not pred:
            return None
        ab = getattr(pred, "model", None)
        if ab is None:
            return None
        ab = getattr(ab, "_orig_mod", ab)  # torch.compile (args.compile)
        backend = ab.__dict__.get("backend", None) if hasattr(ab, "__dict__") else None
        if backend is None:
            backend = getattr(ab, "backend", None)
        net = getattr(backend, "model", None) if backend is not None else getattr(ab, "model", None)
        net = getattr(net, "module", net)  # DataParallel/DDP
        if net is None or net is self._inner():
            return None
        return ab, backend, net

    def _sync_predictor(self, classes: List[str], feats, names: List[str]) -> None:
        found = self._predictor_net()
        if found is None:
            return
        ab, backend, net = found
        try:
            p = next(net.parameters())
            feats = feats.to(device=p.device, dtype=p.dtype)
        except (StopIteration, AttributeError, TypeError):
            pass
        if self.is_yoloe:
            net.pe = feats
        else:
            net.txt_feats = feats
        net.model[-1].nc = len(classes)
        nd = self._names_dict(names)
        net.names = nd
        if backend is not None:
            backend.names = nd
        ab.names = nd  # sobrepõe qualquer `names` gravado direto no AutoBackend

    def _inject(self, classes: List[str], feats) -> None:
        inner = self._inner()
        if self.is_yoloe:
            # nn.Module `YOLOEModel.set_classes(names, emb)`: valida e grava pe/nc/names
            # SEM zerar o predictor (o wrapper `YOLOE.set_classes` faria predictor=None).
            assert " " not in classes
            if hasattr(inner, "set_classes"):
                inner.set_classes(classes, feats)
            else:  # pragma: no cover - fallback
                self.model.set_classes(classes, feats)
            self._sync_predictor(classes, feats, list(classes))
            return
        # Equivalente a YOLOWorld.set_classes -> WorldModel.set_classes, sem o encoder
        inner.txt_feats = feats
        inner.model[-1].nc = len(classes)
        names = [c for c in classes if c != " "]
        inner.names = names
        self._sync_predictor(classes, feats, names)

    def encode_text(self, prompts: Sequence[str], force_reencode: bool = False):
        """Prepara o vocabulário. Classes já vistas vêm do cache (sem text encoder).

        `force_reencode=True` limpa o cache antes (latência FRIA de verdade).
        """
        if not self._loaded:
            self.load()
        if force_reencode:
            self.clear_text_cache()
        classes = list(prompts)
        with _in_dir(self._wdir):
            if self._supports_txt_cache():
                self._inject(classes, self._assemble(classes))
            elif self.is_yoloe and hasattr(self.model, "get_text_pe"):  # fallback sem cache
                try:
                    self.model.set_classes(classes, self.model.get_text_pe(classes))
                except TypeError:  # versões que aceitam só os nomes
                    self.model.set_classes(classes)
            elif hasattr(self.model, "set_classes"):
                self.model.set_classes(classes)
        self._classes = classes
        return classes

    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        classes = list(prompts)
        if self._classes != classes:
            self.encode_text(classes)

        bgr = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1])  # BGR
        results = self.model.predict(
            bgr,
            conf=conf_threshold,
            device=self.device_id,
            verbose=False,
            save=False,
            # máscaras na resolução ORIGINAL (sem letterbox/padding do 640x640)
            retina_masks=self.produces_masks,
        )[0]

        boxes_xyxy = to_numpy(results.boxes.xyxy).astype(np.float32)
        scores = to_numpy(results.boxes.conf).astype(np.float32)
        cats = to_numpy(results.boxes.cls).astype(np.int64)

        rles = None
        if self.produces_masks:
            rles = []
            masks = getattr(results, "masks", None)
            if masks is not None and len(scores):
                import cv2

                h, w = bgr.shape[:2]
                for m in to_numpy(masks.data):  # (N, mh, mw) float
                    mm = (m > 0.5).astype(np.uint8)
                    if mm.shape != (h, w):
                        mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                    rles.append(mask_to_rle(mm))
            if len(rles) != len(scores):  # sem máscara p/ alguma caixa: não inventa
                rles = None

        return Prediction(
            boxes_xyxy=boxes_xyxy,
            scores=scores,
            category_ids=cats,
            masks_rle=rles,
        )
