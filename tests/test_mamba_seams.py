"""Native Mamba2 wiring reaches the convolution and the scan wherever Transformers
calls them: in the mixer's forward (< 5.25) or one helper down (>= 5.25)."""

import types

import pytest
import torch

pytest.importorskip("transformers")


def _mixer():
    from transformers.models.mamba2.configuration_mamba2 import Mamba2Config
    from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer

    config = Mamba2Config(
        hidden_size=16,
        expand=2,
        num_heads=4,
        head_dim=8,
        state_size=8,
        n_groups=1,
        num_hidden_layers=1,
        chunk_size=8,
    )
    torch.manual_seed(0)
    return Mamba2Mixer(config, layer_idx=0).float().train()


def test_native_mixer_is_detected():
    from ringmaster.mamba import mamba2_mixers

    mixer = _mixer()
    assert mamba2_mixers(torch.nn.ModuleList([mixer])) == [mixer]


def test_wiring_routes_both_kernels_and_restores(monkeypatch):
    import ringmaster.mamba as adapter

    mixer = _mixer()
    x = torch.randn(1, 8, 16)
    expected = mixer(x)
    calls = []

    def bindings(raw, group):
        scan = raw.__globals__["mamba2_chunk_scan"]
        conv = raw.__globals__["causal_conv1d_fn"]

        def traced(name, kernel):
            def call(*args, **kwargs):
                calls.append(name)
                return kernel(*args, **kwargs)

            return call

        return {
            "mamba2_chunk_scan": traced("scan", scan),
            "causal_conv1d_fn": traced("conv", conv),
            # stays on the decomposed path, as under context parallelism
            "mamba2_split_conv1d_scan_combined": lambda *args, **kwargs: None,
        }

    monkeypatch.setattr(adapter, "_bindings", bindings)
    original = mixer.forward
    restore = adapter.wire_mamba2([mixer], None)
    try:
        torch.testing.assert_close(mixer(x), expected)
        assert sorted(calls) == ["conv", "scan"]
    finally:
        restore()
    assert mixer.forward == original
    # instance-local: other mixers and the module globals are untouched
    calls.clear()
    torch.testing.assert_close(_mixer()(x), expected)
    assert calls == []


def test_helpers_are_found_through_hub_wrappers():
    from ringmaster.mamba import _KERNELS
    from ringmaster.recurrent import _plain, _seams

    def helper():
        return causal_conv1d_fn()  # noqa: F821

    module = types.ModuleType("fake_modeling")
    exec(  # noqa: S102
        "def forward(self):\n    return helper()\n",
        module.__dict__,
    )
    clone = types.FunctionType(helper.__code__, module.__dict__, "helper")

    # kernels' hub Func: a module whose forward closes over the function
    def wrap(func):
        class Wrapped(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return func(*args, **kwargs)

        return Wrapped()

    module.helper = wrap(clone)
    assert _plain(module.helper) is clone
    assert _seams(module.forward, _KERNELS) == {"helper": clone}
