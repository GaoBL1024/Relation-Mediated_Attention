"""Contract tests for the AMF-plus same-frame compute control."""

from __future__ import annotations

import math

import torch

from fastwam.models.wan22.amf_plus import AMFPlusLayer


def _inputs():
    torch.manual_seed(20260915)
    batch, frames, spatial, heads, head_dim = 1, 3, 3, 2, 4
    query = torch.randn(batch, frames, spatial, heads, head_dim)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    phase = torch.randn(frames * spatial, 1, head_dim // 2)
    freqs = torch.polar(torch.ones_like(phase), phase)
    return query, key, value, freqs


def _build(layer: AMFPlusLayer):
    query, key, value, freqs = _inputs()
    bank = layer.build_bank(
        video_query=query.flatten(3).flatten(1, 2),
        video_key=key.flatten(3).flatten(1, 2),
        video_value=value.flatten(3).flatten(1, 2),
        video_freqs=freqs,
        video_tokens_per_frame=3,
        action_sequence=4,
        video_attention_mask=torch.ones(9, 9, dtype=torch.bool),
    )
    return bank, query, key, value


def test_late_self_matches_explicit_same_frame_oracle() -> None:
    layer = AMFPlusLayer(
        attn_dim=8, num_heads=2, lags=(1, 2), source_mode="late_self"
    )
    bank, query, key, value = _build(layer)

    expected = []
    for late in (1, 2, 2):
        logits = torch.einsum(
            "bihd,bjhd->bhij", query[:, late], key[:, late]
        ) / math.sqrt(4)
        aligned = torch.einsum(
            "bhij,bjhd->bihd", logits.softmax(dim=-1), value[:, late]
        )
        expected.append(aligned.flatten(2))

    torch.testing.assert_close(
        bank.carrier, torch.cat(expected, dim=1), rtol=2e-6, atol=2e-6
    )
    assert bank.endpoints.tolist() == [1, 1, 1, 2, 2, 2, 2, 2, 2]
    assert bank.early_frames.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert bank.source_frames.tolist() == bank.endpoints.tolist()
    assert bank.lags.tolist() == [1, 1, 1, 1, 1, 1, 2, 2, 2]
    assert float(layer.latest_stats()["source_same_frame_fraction"]) == 1.0


def test_source_mode_changes_no_parameters_or_tensor_shapes() -> None:
    early = AMFPlusLayer(attn_dim=8, num_heads=2, lags=(1, 2), source_mode="early")
    late_self = AMFPlusLayer(
        attn_dim=8, num_heads=2, lags=(1, 2), source_mode="late_self"
    )
    assert early.parameters_added == late_self.parameters_added
    assert {
        name: tuple(tensor.shape) for name, tensor in early.state_dict().items()
    } == {
        name: tuple(tensor.shape) for name, tensor in late_self.state_dict().items()
    }

    early_bank, *_ = _build(early)
    late_bank, *_ = _build(late_self)
    assert early_bank.carrier.shape == late_bank.carrier.shape
    assert early_bank.key.shape == late_bank.key.shape
    assert early_bank.value.shape == late_bank.value.shape
    assert early_bank.action_mask.shape == late_bank.action_mask.shape


def test_invalid_source_mode_fails_closed() -> None:
    try:
        AMFPlusLayer(attn_dim=8, num_heads=2, source_mode="random")
    except ValueError as error:
        assert "source_mode" in str(error)
    else:
        raise AssertionError("invalid AMF-plus source mode was accepted")
