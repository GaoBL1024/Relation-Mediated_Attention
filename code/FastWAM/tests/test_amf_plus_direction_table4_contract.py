"""Fail-closed contracts for the Table-4 reverse/bidirectional arms."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam import runtime
from fastwam.models.wan22.amf_plus import AMFPlusLayer
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import DiTBlock, precompute_freqs_cis


class TinyExpert(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.num_heads = 2
        self.attn_head_dim = 4
        self.use_gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, self.attn_head_dim, self.num_heads, hidden_dim * 2)]
        )


def make_mot(direction: str) -> MoT:
    return MoT(
        mixtures={"video": TinyExpert(8), "action": TinyExpert(6)},
        amf1={"mode": "off"},
        amf_plus={"mode": "joint", "source_mode": "early", "direction": direction},
    )


def tiny_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(20260919)
    batch, video_sequence, action_sequence, spatial = 1, 12, 4, 4
    total = video_sequence + action_sequence
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:video_sequence, :video_sequence] = True
    mask[:spatial, spatial:video_sequence] = False
    mask[video_sequence:, :] = True
    return {
        "video_tokens": torch.randn(batch, video_sequence, 8),
        "action_tokens": torch.randn(batch, action_sequence, 6),
        "video_freqs": precompute_freqs_cis(4, end=video_sequence).unsqueeze(1),
        "action_freqs": precompute_freqs_cis(4, end=action_sequence).unsqueeze(1),
        "video_t_mod": torch.zeros(batch, 6, 8),
        "action_t_mod": torch.zeros(batch, 6, 6),
        "video_context": torch.randn(batch, 3, 8),
        "video_context_mask": torch.ones(batch, 3, dtype=torch.bool),
        "action_context": torch.randn(batch, 3, 6),
        "action_context_mask": torch.ones(batch, 3, dtype=torch.bool),
        "attention_mask": mask,
        "video_tokens_per_frame": spatial,
    }


def layer_inputs():
    torch.manual_seed(47)
    batch, frames, spatial, heads, head_dim = 1, 3, 3, 2, 4
    query = torch.randn(batch, frames, spatial, heads, head_dim)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    phase = torch.randn(frames * spatial, 1, head_dim // 2)
    freqs = torch.polar(torch.ones_like(phase), phase)
    mask = torch.ones(frames * spatial, frames * spatial, dtype=torch.bool)
    mask[:spatial, spatial:] = False
    return query, key, value, freqs, mask


def build(layer: AMFPlusLayer, direction: str):
    query, key, value, freqs, mask = layer_inputs()
    bank = layer.build_bank(
        video_query=query.flatten(3).flatten(1, 2),
        video_key=key.flatten(3).flatten(1, 2),
        video_value=value.flatten(3).flatten(1, 2),
        video_freqs=freqs,
        video_tokens_per_frame=3,
        action_sequence=4,
        video_attention_mask=mask,
        bank_direction=direction,
    )
    return bank, query, key, value


def test_reverse_swaps_endpoint_roles_and_directed_geometry() -> None:
    layer = AMFPlusLayer(attn_dim=8, num_heads=2, direction="reverse")
    bank, query, key, value = build(layer, "reverse")

    expected = []
    for early, late in ((0, 1), (1, 2), (0, 2)):
        logits = torch.einsum("bihd,bjhd->bhij", query[:, early], key[:, late])
        logits = logits / math.sqrt(4)
        aligned = torch.einsum(
            "bhij,bjhd->bihd", logits.softmax(dim=-1), value[:, late]
        )
        expected.append(aligned.flatten(2))
    torch.testing.assert_close(
        bank.carrier, torch.cat(expected, dim=1), rtol=2e-6, atol=2e-6
    )
    assert bank.direction == "reverse"
    assert bank.query_frames.tolist() == [0] * 3 + [1] * 3 + [0] * 3
    assert bank.source_frames.tolist() == [1] * 3 + [2] * 6
    assert bank.pair_spans.tolist() == [-2] * 6 + [-4] * 3
    assert bank.anchor_times.tolist() == [0] * 3 + [2] * 3 + [0] * 3
    assert bank.query_indices.tolist() == [[0, 1, 2, 3, 4, 5, 0, 1, 2]]
    assert int(layer.latest_stats()["direction_violations"].item()) == 0
    assert float(layer.latest_stats()["source_same_frame_fraction"]) == 0.0


def test_reverse_full_pair_visibility_is_independent_of_native_mask() -> None:
    layer = AMFPlusLayer(attn_dim=8, num_heads=2, direction="reverse")
    bank, *_ = build(layer, "reverse")
    assert bank.carrier.shape == (1, 9, 8)
    assert bank.action_mask.all()


def test_bidirectional_shares_projection_and_adds_only_one_gate_per_head() -> None:
    reverse = AMFPlusLayer(attn_dim=8, num_heads=2, direction="reverse")
    bidi = AMFPlusLayer(attn_dim=8, num_heads=2, direction="bidirectional")
    assert bidi.parameters_added - reverse.parameters_added == 2
    assert hasattr(bidi, "reverse_head_gate")
    assert bidi.head_gate.data_ptr() != bidi.reverse_head_gate.data_ptr()
    assert torch.count_nonzero(bidi.head_gate) == 0
    assert torch.count_nonzero(bidi.reverse_head_gate) == 0
    assert sum(name.startswith("pair_kv_") for name, _ in bidi.named_parameters()) == 2

    forward_bank, *_ = build(bidi, "forward")
    reverse_bank, *_ = build(bidi, "reverse")
    assert forward_bank.key.shape == reverse_bank.key.shape == (1, 9, 8)
    stats = bidi.latest_stats()
    assert "forward_directed_span_mean" in stats
    assert "reverse_directed_span_mean" in stats


def test_bidirectional_gates_are_independent() -> None:
    layer = AMFPlusLayer(attn_dim=8, num_heads=2, direction="bidirectional")
    attended = torch.ones(1, 1, 8)
    with torch.no_grad():
        layer.head_gate.fill_(0.1)
        layer.reverse_head_gate.fill_(0.2)
    forward = layer.gated_residual(attended, bank_direction="forward")
    reverse = layer.gated_residual(attended, bank_direction="reverse")
    torch.testing.assert_close(forward, torch.full_like(forward, math.tanh(0.1)))
    torch.testing.assert_close(reverse, torch.full_like(reverse, math.tanh(0.2)))


@pytest.mark.parametrize("direction", ["reverse", "bidirectional"])
def test_zero_gates_preserve_official_joint_core(direction: str) -> None:
    torch.manual_seed(91)
    baseline = MoT(
        mixtures={"video": TinyExpert(8), "action": TinyExpert(6)},
        amf1={"mode": "off"}, amf_plus={"mode": "off"},
    )
    torch.manual_seed(91)
    arm = make_mot(direction)
    arm.mixtures.load_state_dict(baseline.mixtures.state_dict(), strict=True)
    actual = arm.forward_joint_core(**tiny_inputs())
    expected = baseline.forward_joint_core(**tiny_inputs())
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_bidirectional_first_step_reaches_both_gates_only() -> None:
    arm = make_mot("bidirectional")
    _, action = arm.forward_joint_core(**tiny_inputs())
    action.float().square().mean().backward()
    layer = arm.amf_plus_layers[0]
    assert layer.head_gate.grad is not None and layer.head_gate.grad.abs().sum() > 0
    assert layer.reverse_head_gate.grad is not None
    assert layer.reverse_head_gate.grad.abs().sum() > 0
    assert layer.pair_kv_weight.grad is not None
    torch.testing.assert_close(
        layer.pair_kv_weight.grad, torch.zeros_like(layer.pair_kv_weight.grad),
        rtol=0, atol=0,
    )


def test_checkpoint_identity_separates_direction_arms() -> None:
    reverse = make_mot("reverse")
    bidi = make_mot("bidirectional")
    assert reverse.amf_plus_checkpoint_metadata()["direction"] == "reverse"
    with pytest.raises(ValueError, match="identity mismatch"):
        reverse.validate_amf_plus_checkpoint_metadata(
            bidi.amf_plus_checkpoint_metadata()
        )


def test_table4_task_configs_are_frozen() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    expected = {
        "libero_joint_amf_plus_reverse_2cam224_1e-4": "reverse",
        "libero_joint_amf_plus_bidirectional_2cam224_1e-4": "bidirectional",
    }
    for task, direction in expected.items():
        with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
            cfg = compose(config_name="train", overrides=[f"task={task}"])
        assert cfg.model.amf_plus.direction == direction
        assert cfg.model.amf_plus.source_mode == "early"
        assert cfg.model._target_ == "fastwam.runtime.create_fastwam_joint_amf_plus"


@pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
def test_resolved_hydra_model_factory_accepts_direction(
    direction: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the exact instantiate boundary that failed all six v1 jobs."""

    captured: dict = {}

    def fake_create_fastwam_joint(*, amf_plus: dict, **kwargs):
        captured["amf_plus"] = amf_plus
        captured["kwargs"] = kwargs
        return captured

    monkeypatch.setattr(runtime, "create_fastwam_joint", fake_create_fastwam_joint)
    names = {
        "forward": "libero_joint_amf_plus_2cam224_1e-4",
        "reverse": "libero_joint_amf_plus_reverse_2cam224_1e-4",
        "bidirectional": "libero_joint_amf_plus_bidirectional_2cam224_1e-4",
    }
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="train", overrides=[f"task={names[direction]}"])
    instantiate(cfg.model, model_dtype=torch.bfloat16, device="cpu")
    assert captured["amf_plus"] == {
        "mode": "joint",
        "source_mode": "early",
        "direction": direction,
    }
    assert captured["kwargs"]["model_dtype"] == torch.bfloat16
    assert captured["kwargs"]["device"] == "cpu"


def test_invalid_direction_combinations_fail_closed() -> None:
    with pytest.raises(ValueError, match="direction"):
        AMFPlusLayer(attn_dim=8, num_heads=2, direction="unordered")
    with pytest.raises(ValueError, match="source_mode='early'"):
        AMFPlusLayer(
            attn_dim=8, num_heads=2, direction="reverse", source_mode="late_self"
        )
