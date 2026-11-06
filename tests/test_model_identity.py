"""Model switching is essential to a valid baseline/adapter comparison."""

import sys
from types import SimpleNamespace

from qlora_support.runtime import Engine


def test_switching_base_adapter_and_updated_weights_reloads(tmp_path, monkeypatch):
    calls = []

    def load(model, **kwargs):
        calls.append((model, kwargs["adapter_path"]))
        return object(), object()

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=load))
    engine = Engine.__new__(Engine)
    engine.loaded = engine.loaded_identity = None
    model = tmp_path / "base"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = adapter / "adapters.safetensors"
    weights.write_bytes(b"first")
    base = engine.load_mlx(model, None)
    assert engine.load_mlx(model, None) is base
    adapted = engine.load_mlx(model, adapter)
    assert adapted is not base
    assert engine.load_mlx(model, adapter) is adapted
    weights.write_bytes(b"second")
    assert engine.load_mlx(model, adapter) is not adapted
    engine.load_mlx(model, None)
    assert len(calls) == 4
