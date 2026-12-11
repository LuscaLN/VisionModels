"""APE (Aligning and Prompting Everything) — wrapper DEFENSIVO.

APE não tem port no `transformers`: depende de `detectron2` + ops CUDA custom
(deformable attention / MSDA) que precisam ser compiladas para sm_100
(`TORCH_CUDA_ARCH_LIST=10.0`). Este wrapper:

  - NÃO importa nada pesado na importação do módulo (registry continua leve);
  - em `load()`, verifica `detectron2` + pacote `ape` e baixa o checkpoint para
    HF_HOME via `hf_hub_download` (NUNCA no cwd);
  - se qualquer dependência faltar, levanta `ApeUnavailableError` com um
    diagnóstico claro (o que falta + como resolver) — o smoke registra
    `status=failed` sem derrubar os demais modelos.

Variáveis de ambiente opcionais:
  APE_CONFIG      caminho do LazyConfig (.py) do APE (ex.: configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k.py)
  APE_CHECKPOINT  nome do arquivo no repo HF (default abaixo) ou caminho local
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
from typing import List, Optional, Sequence

import numpy as np

from .base import BaseOVModel, Prediction, mask_to_rle, to_numpy

APE_DEFAULT_CKPT = "configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k_mdl_20230829_162438/model_final.pth"


#: Config (LazyConfig) do APE-L_D no GitHub (não existe no repo HF), relativa a APE_SRC.
APE_DEFAULT_CONFIG = (
    "configs/LVISCOCOCOCOSTUFF_O365_OID_VGR_SA1B_REFCOCO_GQA_PhraseCut_Flickr30k/ape_deta/"
    "ape_deta_vitl_eva02_clip_vlf_lsj1024_cp_16x4_1080k.py"
)


def default_config_path() -> str:
    """Config do APE-L_D dentro de APE_SRC (default: $HF_HOME/ape_src/APE-main, fora do projeto)."""
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    src = os.environ.get("APE_SRC") or os.path.join(hf_home, "ape_src", "APE-main")
    return os.path.join(src, APE_DEFAULT_CONFIG)


class ApeUnavailableError(RuntimeError):
    """APE não pode ser carregado neste ambiente (dependência/compilação ausente)."""


def missing_dependencies() -> List[str]:
    """Lista dependências ausentes SEM importá-las (find_spec é barato)."""
    missing = []
    for mod in ("detectron2", "ape"):
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except (ImportError, ValueError):
            missing.append(mod)
    return missing


def diagnostic(missing: Sequence[str]) -> str:
    return (
        "APE indisponível: dependências ausentes "
        f"{list(missing)}. APE exige detectron2 + ops CUDA custom compilados para a GPU "
        "(B200 = sm_100: `TORCH_CUDA_ARCH_LIST=10.0 pip install --no-build-isolation "
        "'git+https://github.com/facebookresearch/detectron2'` e "
        "`pip install --no-build-isolation 'git+https://github.com/shenyunhang/APE'`), "
        "além de APE_CONFIG apontando para o LazyConfig. Sem port transformers; "
        "modelo marcado como pendente de build dedicado."
    )


def ape_forward_context(torch, device: str):
    """`inference_mode()` + `autocast("cuda", float16)` em CUDA.

    O APE (config LazyConfig `train.amp.precision="float16"`) mistura tensores Half
    (backbone/EVA02-CLIP) e Float (texto/queries) dentro do forward; sem autocast o
    `layer_norm` recebe dtypes diferentes ("expected scalar type Half but found
    Float"). Sob autocast `layer_norm` roda em fp32 e aceita entradas mistas.
    FP16 (e não BF16) porque é a precisão nativa do checkpoint APE-L_D.
    """
    ctx = contextlib.ExitStack()
    ctx.enter_context(torch.inference_mode())
    if str(device).startswith("cuda"):
        ctx.enter_context(torch.amp.autocast("cuda", dtype=torch.float16))
    return ctx


class ApeModel(BaseOVModel):
    produces_masks = True

    def __init__(self, source: Optional[str] = None, device: str = "cuda", dtype: str = "float16",
                 config_path: Optional[str] = None, checkpoint: Optional[str] = None):
        super().__init__(source=source, device=device, dtype=dtype)
        self.config_path = config_path or os.environ.get("APE_CONFIG") or default_config_path()
        self.checkpoint = checkpoint or os.environ.get("APE_CHECKPOINT") or APE_DEFAULT_CKPT

    def _resolve_checkpoint(self) -> str:
        if os.path.isabs(self.checkpoint) and os.path.exists(self.checkpoint):
            return self.checkpoint
        from huggingface_hub import hf_hub_download  # cache em HF_HOME

        return hf_hub_download(repo_id=self.source, filename=self.checkpoint)

    def load(self) -> None:
        if self._loaded:
            return
        missing = missing_dependencies()
        if missing:
            raise ApeUnavailableError(diagnostic(missing))
        if not self.config_path or not os.path.exists(self.config_path):
            raise ApeUnavailableError(
                f"APE: APE_CONFIG ausente/inexistente ({self.config_path!r}). "
                "Aponte para o LazyConfig .py do checkpoint escolhido."
            )
        _env_key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        _env_prev = os.environ.get(_env_key)
        try:
            import torch
            from detectron2.checkpoint import DetectionCheckpointer
            from detectron2.config import LazyConfig, instantiate

            cfg = LazyConfig.load(self.config_path)
            # como o demo_lazy.py do APE: sem cache_dir local do text encoder e sem fed-loss
            cfg.model.model_language.cache_dir = ""
            cfg.model.model_vision.criterion[0].use_fed_loss = False
            cfg.model.model_vision.select_box_nums_for_evaluation = 300
            model = instantiate(cfg.model)
            ckpt_path = self._resolve_checkpoint()
            # Checkpoint oficial de 2023 (shenyunhang/APE) não é compatível com o
            # weights_only=True padrão do PyTorch 2.13: escopado só a esta carga.
            os.environ[_env_key] = "1"
            try:
                DetectionCheckpointer(model).load(ckpt_path)
            finally:
                if _env_prev is None:
                    os.environ.pop(_env_key, None)
                else:
                    os.environ[_env_key] = _env_prev
            self.model = model.to(self.device).eval()
            self._torch = torch
        except ApeUnavailableError:
            raise
        except Exception as e:  # ops custom não compiladas p/ sm_100 etc.
            raise ApeUnavailableError(f"APE: falha ao instanciar ({type(e).__name__}: {e})"[:600]) from e
        self._loaded = True

    def predict(
        self,
        image_rgb: np.ndarray,
        prompts: Sequence[str],
        conf_threshold: float = 0.01,
    ) -> Prediction:
        if not self._loaded:
            self.load()
        torch = self._torch
        bgr = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8)[:, :, ::-1])
        h, w = bgr.shape[:2]
        inp = {
            "image": torch.as_tensor(bgr.transpose(2, 0, 1).copy()),
            "height": h,
            "width": w,
            "prompt": "text",
            "text_prompt": ",".join(p.strip() for p in prompts),
        }
        with ape_forward_context(torch, self.device):
            out = self.model([inp])[0]
        inst = out["instances"].to("cpu")
        scores = to_numpy(inst.scores)
        keep = scores >= conf_threshold
        boxes = to_numpy(inst.pred_boxes.tensor)[keep]
        cats = to_numpy(inst.pred_classes)[keep]
        rles = None
        if inst.has("pred_masks"):
            rles = [mask_to_rle(m) for m in to_numpy(inst.pred_masks)[keep]]
        return Prediction(boxes, scores[keep], cats, masks_rle=rles)
