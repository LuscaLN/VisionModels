"""APE: forward deve rodar sob autocast fp16 em CUDA (regressão do layer_norm Half/Float)."""
import contextlib

from visionmodels.models.ape import ape_forward_context


class _FakeTorch:
    float16 = "fp16"

    def __init__(self):
        self.calls = []
        outer = self

        class _Amp:
            @staticmethod
            @contextlib.contextmanager
            def autocast(dev, dtype=None):
                outer.calls.append(("autocast", dev, dtype))
                yield

        self.amp = _Amp

    @contextlib.contextmanager
    def inference_mode(self):
        self.calls.append(("inference_mode",))
        yield


def test_cuda_uses_fp16_autocast():
    t = _FakeTorch()
    with ape_forward_context(t, "cuda"):
        pass
    assert ("autocast", "cuda", "fp16") in t.calls and ("inference_mode",) in t.calls


def test_cpu_has_no_autocast():
    t = _FakeTorch()
    with ape_forward_context(t, "cpu"):
        pass
    assert t.calls == [("inference_mode",)]
