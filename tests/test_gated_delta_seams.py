"""Stock gated-delta wiring reaches the convolution and the chunk rule wherever
Transformers calls them: in the mixer's forward (< 5.25) or one helper down (>= 5.25)."""

import importlib
import types
from types import SimpleNamespace

import pytest
import torch

from ringmaster import recurrent

pytest.importorskip("transformers")

MIXERS = [
    ("qwen3_5", "Qwen3_5TextConfig", "Qwen3_5GatedDeltaNet"),
    ("qwen3_5_moe", "Qwen3_5MoeTextConfig", "Qwen3_5MoeGatedDeltaNet"),
    ("qwen3_next", "Qwen3NextConfig", "Qwen3NextGatedDeltaNet"),
    ("olmo_hybrid", "OlmoHybridConfig", "OlmoHybridGatedDeltaNet"),
    ("qwen4", "Qwen4TextConfig", "Qwen4TextGatedDeltaNet"),
    ("qwen4_moe", "Qwen4MoeTextConfig", "Qwen4MoeTextGatedDeltaNet"),
    ("qwen4_exp", "Qwen4ExpTextConfig", "Qwen4ExpTextGatedDeltaNet"),
    ("lara_mini", "LaraMiniConfig", "LaraMiniGatedDeltaNet"),
]


def _mixer(model_type, config_name, mixer_name):
    try:
        configuration = importlib.import_module(
            f"transformers.models.{model_type}.configuration_{model_type}"
        )
        modeling = importlib.import_module(
            f"transformers.models.{model_type}.modeling_{model_type}"
        )
    except ImportError:
        pytest.skip(f"transformers has no {model_type}")
    config = getattr(configuration, config_name)(
        hidden_size=64,
        num_hidden_layers=2,
        # OLMo-Hybrid requires an attention layer
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    torch.manual_seed(0)
    return getattr(modeling, mixer_name)(config, 0).float().train(), modeling


def _fla_on_torch(modeling, calls):
    """FLA-shaped kernels that record their CP context and compute with
    Transformers' own torch reference implementations."""

    def build_context(cu, **kwargs):
        return SimpleNamespace(cu=cu, conv_size=kwargs.get("conv1d_kernel_size"))

    def chunk(q, k, v, g, beta, cp_context, **kwargs):
        calls.append(("chunk", cp_context.cu.tolist(), cp_context.conv_size))
        torch_chunk = recurrent._plain(modeling.torch_chunk_gated_delta_rule)
        return torch_chunk(q, k, v, g=g, beta=beta, **kwargs)

    def conv(x, weight, bias=None, activation=None, cp_context=None):
        calls.append(("conv", cp_context.cu.tolist(), cp_context.conv_size))
        torch_conv = recurrent._plain(modeling.causal_conv1d_fn)
        output = torch_conv(x.transpose(1, 2), weight, bias, activation=activation)
        return output.transpose(1, 2), None

    return build_context, chunk, conv


@pytest.mark.parametrize("spec", MIXERS, ids=[spec[0] for spec in MIXERS])
def test_stock_mixer_routes_conv_and_chunk_through_cp(monkeypatch, spec):
    mixer, modeling = _mixer(*spec)
    x = torch.randn(1, 8, 64)
    with torch.no_grad():
        expected = mixer(x)
    calls = []
    monkeypatch.setattr(
        recurrent, "require_fla_cp", lambda: _fla_on_torch(modeling, calls)
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    assert recurrent.validate_recurrent([mixer], 2) == [mixer]
    original = mixer.forward
    restore = recurrent.wire_gated_delta([mixer], object())
    try:
        with torch.no_grad():
            torch.testing.assert_close(mixer(x), expected)
        kernel = mixer.conv1d.kernel_size[0]
        assert calls == [("conv", [0, 16], kernel), ("chunk", [0, 16], None)]
    finally:
        restore()
    assert mixer.forward == original
    # instance-local: other mixers and the module globals are untouched
    calls.clear()
    with torch.no_grad():
        torch.testing.assert_close(_mixer(*spec)[0](x), expected)
    assert calls == []


def _layout(source):
    module = types.ModuleType("fake_gated_delta_modeling")
    exec(source, module.__dict__)  # noqa: S102
    return module


_KERNELS = """
def causal_conv1d_fn(x, weight, bias=None, activation=None, **kwargs):
    return ("torch conv", x)

def torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs):
    return ("torch chunk", q), None
"""

# transformers < 5.25: the forward loads the convolution itself
DIRECT = (
    _KERNELS
    + """
class GatedDeltaNet:
    def forward(self, x):
        conv = causal_conv1d_fn(x, self.weight, activation="silu")
        return conv, torch_chunk_gated_delta_rule(x, x, x, x, x)[0]
"""
)

# transformers >= 5.25: through a module-level helper
HELPER = (
    _KERNELS
    + """
def causal_conv1d_forward(conv1d, x, cache, layer_idx, activation=None, **kwargs):
    return causal_conv1d_fn(x, conv1d.weight, activation=activation, **kwargs)

class GatedDeltaNet:
    def forward(self, x):
        conv = causal_conv1d_forward(self, x, None, 0, activation="silu")
        return conv, torch_chunk_gated_delta_rule(x, x, x, x, x)[0]
"""
)

# no convolution in reach: rebinding could not install the halo exchange
NO_CONV = """
def torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs):
    return q, None

class GatedDeltaNet:
    def forward(self, x):
        return torch_chunk_gated_delta_rule(x, x, x, x, x)[0]
"""


def _module_mixer(source):
    layout = _layout(source)

    class GatedDeltaNet(torch.nn.Module):
        forward = layout.GatedDeltaNet.forward

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3, 4))

    return GatedDeltaNet(), layout


@pytest.mark.parametrize("source", [DIRECT, HELPER], ids=["direct", "helper"])
def test_both_call_layouts_are_wired(monkeypatch, source):
    mixer, layout = _module_mixer(source)
    calls = []

    def build_context(cu, **kwargs):
        return SimpleNamespace(conv_size=kwargs.get("conv1d_kernel_size"))

    def chunk(q, k, v, g, beta, cp_context, **kwargs):
        calls.append("chunk")
        return "cp chunk", None

    def conv(x, weight, bias=None, activation=None, cp_context=None):
        calls.append(("conv", cp_context.conv_size, activation))
        return x, None

    monkeypatch.setattr(
        recurrent, "require_fla_cp", lambda: (build_context, chunk, conv)
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    assert recurrent.validate_recurrent([mixer], 2) == [mixer]
    restore = recurrent.wire_gated_delta([mixer], object())
    x = torch.ones(1, 3, 6)
    convolved, chunked = mixer(x)
    assert torch.equal(convolved, x)
    assert chunked == "cp chunk"
    assert calls == [("conv", 4, "silu"), "chunk"]
    restore()
    assert mixer(x)[1] == ("torch chunk", x)
    # the module's own functions keep their kernels
    assert layout.causal_conv1d_fn(x, None)[0] == "torch conv"


# kernels called as attributes of a module object: rebinding globals cannot reach them
ATTRIBUTE = (
    _KERNELS
    + """
import types
kernels = types.SimpleNamespace(
    causal_conv1d_fn=causal_conv1d_fn,
    torch_chunk_gated_delta_rule=torch_chunk_gated_delta_rule,
)

class GatedDeltaNet:
    def forward(self, x):
        conv = kernels.causal_conv1d_fn(x, self.weight)
        return conv, kernels.torch_chunk_gated_delta_rule(x, x, x, x, x)[0]
"""
)


@pytest.mark.parametrize("source", [NO_CONV, ATTRIBUTE], ids=["no-conv", "attribute"])
def test_unreachable_kernels_are_rejected(monkeypatch, source):
    mixer, _ = _module_mixer(source)
    monkeypatch.setattr(recurrent, "require_fla_cp", lambda: (None, None, None))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    with pytest.raises(ValueError, match="Unsupported gated-delta forward"):
        recurrent.validate_recurrent([mixer], 2)
    with pytest.raises(ValueError, match="Unsupported gated-delta forward"):
        recurrent.wire_gated_delta([mixer], None)
