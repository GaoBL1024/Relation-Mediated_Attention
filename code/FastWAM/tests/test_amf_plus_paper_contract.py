"""Paper-parity mechanism gates for AMF-plus on the official Joint core."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from fastwam.models.wan22.amf_plus import AMFPlusLayer
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import DiTBlock, precompute_freqs_cis


class TinyExpert(nn.Module):
    def __init__(self, hidden_dim: int, *, num_layers: int = 1) -> None:
        super().__init__()
        self.num_heads = 2
        self.attn_head_dim = 4
        self.use_gradient_checkpointing = False
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=self.attn_head_dim,
                    num_heads=self.num_heads,
                    ffn_dim=hidden_dim * 2,
                )
                for _ in range(num_layers)
            ]
        )


def make_mot(
    *,
    plus_mode: str = "off",
    plus_source_mode: str = "early",
    amf1_mode: str = "off",
) -> MoT:
    return MoT(
        mixtures={"video": TinyExpert(8), "action": TinyExpert(6)},
        amf1={"mode": amf1_mode},
        amf_plus={"mode": plus_mode, "source_mode": plus_source_mode},
    )


def tiny_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(20260831)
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


def assert_exact(left, right) -> None:
    for actual, expected in zip(left, right):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_zero_gate_is_bitwise_equal_to_official_joint_core() -> None:
    torch.manual_seed(10)
    baseline = make_mot()
    torch.manual_seed(10)
    plus = make_mot(plus_mode="joint")
    plus.mixtures.load_state_dict(baseline.mixtures.state_dict(), strict=True)

    assert all(torch.count_nonzero(layer.head_gate) == 0 for layer in plus.amf_plus_layers)
    assert_exact(
        plus.forward_joint_core(**tiny_inputs()),
        baseline.forward_joint_core(**tiny_inputs()),
    )


def test_copy_initialization_and_zero_gate_gradient_contract() -> None:
    torch.manual_seed(11)
    plus = make_mot(plus_mode="joint")
    layer = plus.amf_plus_layers[0]
    video_attn = plus.mixtures["video"].blocks[0].self_attn

    torch.testing.assert_close(layer.pair_kv_weight[:8], video_attn.k.weight)
    torch.testing.assert_close(layer.pair_kv_weight[8:], video_attn.v.weight)
    assert layer.pair_kv_weight.data_ptr() != video_attn.k.weight.data_ptr()

    _, action = plus.forward_joint_core(**tiny_inputs())
    action.float().square().mean().backward()
    assert layer.head_gate.grad is not None
    assert torch.isfinite(layer.head_gate.grad).all()
    assert layer.head_gate.grad.abs().sum() > 0
    assert layer.pair_kv_weight.grad is not None
    torch.testing.assert_close(
        layer.pair_kv_weight.grad,
        torch.zeros_like(layer.pair_kv_weight.grad),
        rtol=0,
        atol=0,
    )


def test_dense_carrier_matches_explicit_per_pair_softmax_oracle() -> None:
    torch.manual_seed(12)
    layer = AMFPlusLayer(attn_dim=8, num_heads=2, lags=(1,))
    batch, frames, spatial, heads, head_dim = 1, 3, 3, 2, 4
    query = torch.randn(batch, frames, spatial, heads, head_dim)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    phase = torch.randn(frames * spatial, 1, head_dim // 2)
    freqs = torch.polar(torch.ones_like(phase), phase)

    bank = layer.build_bank(
        video_query=query.reshape(batch, frames * spatial, heads * head_dim),
        video_key=key.reshape(batch, frames * spatial, heads * head_dim),
        video_value=value.reshape(batch, frames * spatial, heads * head_dim),
        video_freqs=freqs,
        video_tokens_per_frame=spatial,
        action_sequence=4,
        video_attention_mask=torch.ones(
            frames * spatial, frames * spatial, dtype=torch.bool
        ),
    )

    expected = []
    for late in (1, 2):
        early = late - 1
        logits = torch.einsum(
            "bihd,bjhd->bhij", query[:, late], key[:, early]
        ) / math.sqrt(head_dim)
        aligned = torch.einsum(
            "bhij,bjhd->bihd", logits.softmax(dim=-1), value[:, early]
        )
        expected.append(aligned.flatten(2))
    expected_carrier = torch.cat(expected, dim=1)
    torch.testing.assert_close(bank.carrier, expected_carrier, rtol=2e-6, atol=2e-6)
    assert torch.all(bank.lags > 0)
    assert torch.all(bank.endpoints > bank.early_frames)
    assert int(layer.latest_stats()["direction_violations"].item()) == 0


def test_nonzero_gate_trains_pair_path_and_changes_only_plus_arm() -> None:
    torch.manual_seed(13)
    baseline = make_mot()
    torch.manual_seed(13)
    plus = make_mot(plus_mode="joint")
    plus.mixtures.load_state_dict(baseline.mixtures.state_dict(), strict=True)
    with torch.no_grad():
        plus.amf_plus_layers[0].head_gate.fill_(0.1)

    baseline_output = baseline.forward_joint_core(**tiny_inputs())
    plus_output = plus.forward_joint_core(**tiny_inputs())
    assert torch.equal(plus_output[0], baseline_output[0])
    assert not torch.equal(plus_output[1], baseline_output[1])
    plus_output[1].float().square().mean().backward()
    pair_grad = plus.amf_plus_layers[0].pair_kv_weight.grad
    assert pair_grad is not None
    assert torch.isfinite(pair_grad).all()
    assert pair_grad.abs().sum() > 0


def test_plus_identity_and_mutual_exclusion_fail_closed() -> None:
    with pytest.raises(ValueError, match="Unsupported AMF-plus mode"):
        make_mot(plus_mode="pure")
    with pytest.raises(ValueError, match="mutually exclusive"):
        make_mot(plus_mode="joint", amf1_mode="joint")
    plus = make_mot(plus_mode="joint")
    off = make_mot()
    with pytest.raises(ValueError, match="another paper arm"):
        off.validate_amf_plus_checkpoint_metadata(
            plus.amf_plus_checkpoint_metadata()
        )
    with pytest.raises(ValueError, match="identity mismatch"):
        metadata = plus.amf_plus_checkpoint_metadata()
        metadata["lags"] = [1]
        plus.validate_amf_plus_checkpoint_metadata(metadata)
    late_self = make_mot(plus_mode="joint", plus_source_mode="late_self")
    with pytest.raises(ValueError, match="identity mismatch"):
        late_self.validate_amf_plus_checkpoint_metadata(
            plus.amf_plus_checkpoint_metadata()
        )
