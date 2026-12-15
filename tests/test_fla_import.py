"""FLA's causal conv moved from fla.modules.convolution to fla.modules.causal_conv1d in FLA 0.6.0."""

import sys
import types

import pytest
from ringmaster import recurrent

NEW = "fla.modules.causal_conv1d"
OLD = "fla.modules.convolution"


def causal_conv1d(x, weight, cp_context=None):
    return x


def chunk_gated_delta_rule(q, k, v, cp_context=None):
    return q


def build_cp_context(*args, **kwargs):
    return None


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _fla(monkeypatch, conv_path):
    # a None entry makes the import raise ModuleNotFoundError
    for path in (NEW, OLD):
        module = _module(path, causal_conv1d=causal_conv1d) if path == conv_path else None
        monkeypatch.setitem(sys.modules, path, module)
    monkeypatch.setitem(sys.modules, "fla.ops.cp", _module("fla.ops.cp", build_cp_context=build_cp_context))
    monkeypatch.setitem(
        sys.modules,
        "fla.ops.gated_delta_rule",
        _module("fla.ops.gated_delta_rule", chunk_gated_delta_rule=chunk_gated_delta_rule),
    )


@pytest.mark.parametrize("conv_path", [NEW, OLD])
def test_finds_the_conv_in_either_layout(monkeypatch, conv_path):
    _fla(monkeypatch, conv_path)
    assert recurrent.fla_causal_conv1d() is causal_conv1d


def test_require_fla_cp_accepts_fla_0_6_layout(monkeypatch):
    _fla(monkeypatch, NEW)
    assert recurrent.require_fla_cp() == (build_cp_context, chunk_gated_delta_rule, causal_conv1d)


def test_require_fla_cp_rejects_missing_conv(monkeypatch):
    _fla(monkeypatch, None)
    with pytest.raises(ValueError, match="FLA CP kernels"):
        recurrent.require_fla_cp()
