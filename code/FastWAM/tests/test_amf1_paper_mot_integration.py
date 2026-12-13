"""Paper-parity gates for the official OptV5 compiled MoT core."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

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


def make_mot(mode: str | None) -> MoT:
    kwargs = {} if mode is None else {"amf1": {"mode": mode}}
    return MoT(
        mixtures={"video": TinyExpert(8), "action": TinyExpert(6)},
        mot_checkpoint_mixed_attn=False,
        **kwargs,
    )


def tiny_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(20260815)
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


def assert_exact(left, right):
    for actual, expected in zip(left, right):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_default_off_preserves_off_state_and_compiled_core_exactly():
    torch.manual_seed(1)
    default = make_mot(None)
    torch.manual_seed(1)
    explicit_off = make_mot("off")
    assert default.state_dict().keys() == explicit_off.state_dict().keys()
    assert not any("amf1" in key for key in default.state_dict())
    assert_exact(default.forward_joint_core(**tiny_inputs()), explicit_off.forward_joint_core(**tiny_inputs()))


def test_joint_zero_ed_is_bitwise_equal_to_baseline_core():
    torch.manual_seed(2)
    off = make_mot("off")
    torch.manual_seed(2)
    joint = make_mot("joint")
    joint.mixtures.load_state_dict(off.mixtures.state_dict(), strict=True)
    for layer in joint.amf1_layers:
        nn.init.zeros_(layer.o_ed.weight)
        nn.init.zeros_(layer.o_ed.bias)
    assert_exact(joint.forward_joint_core(**tiny_inputs()), off.forward_joint_core(**tiny_inputs()))


def test_pure_removes_only_action_base_kvo_and_keeps_trainable_ed_path():
    torch.manual_seed(3)
    pure = make_mot("pure")
    action_block = pure.mixtures["action"].blocks[0]
    calls = {"k": 0, "v": 0, "o": 0}
    handles = []
    for name in calls:
        module = getattr(action_block.self_attn, name)

        def record_call(_module, _inputs, _output, *, projection=name):
            calls[projection] += 1

        handles.append(module.register_forward_hook(record_call))
    try:
        _, action = pure.forward_joint_core(**tiny_inputs())
        action.float().square().mean().backward()
    finally:
        for handle in handles:
            handle.remove()

    assert calls == {"k": 0, "v": 0, "o": 0}
    assert action_block.self_attn.k.weight.grad is None
    assert action_block.self_attn.v.weight.grad is None
    assert action_block.self_attn.o.weight.grad is None
    for parameter in (
        pure.amf1_layers[0].pair_k.weight,
        pure.amf1_layers[0].pair_v.weight,
        pure.amf1_layers[0].o_ed.weight,
        action_block.cross_attn.q.weight,
        action_block.ffn[0].weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_mode_contract_and_checkpoint_identity_fail_closed():
    with pytest.raises(ValueError, match="Unsupported AMF-1 mode"):
        make_mot("top5")
    with pytest.raises(ValueError, match="unexpected fields"):
        MoT(
            mixtures={"video": TinyExpert(8), "action": TinyExpert(6)},
            amf1={"mode": "joint", "lags": [1, 2]},
        )
    joint = make_mot("joint")
    pure = make_mot("pure")
    with pytest.raises(ValueError, match="identity mismatch"):
        joint.validate_amf1_checkpoint_metadata(pure.amf1_checkpoint_metadata())
    with pytest.raises(ValueError, match="baseline/off"):
        make_mot("off").validate_amf1_checkpoint_metadata(
            joint.amf1_checkpoint_metadata()
        )
