"""Public implementation contract for the minimal AMF-1 layer."""

from __future__ import annotations

import math

import pytest
import torch

from fastwam.models.wan22.amf1_ed import AMF1EDLayer
from fastwam.models.wan22.wan_video_dit import DiTBlock, precompute_freqs_cis


def make_layer(*, lags: tuple[int, ...] = (1, 2)):
    video = DiTBlock(
        hidden_dim=8,
        attn_head_dim=4,
        num_heads=2,
        ffn_dim=16,
    )
    action = DiTBlock(
        hidden_dim=6,
        attn_head_dim=4,
        num_heads=2,
        ffn_dim=12,
    )
    layer = AMF1EDLayer(
        attn_dim=8,
        action_hidden_dim=6,
        num_heads=2,
        lags=lags,
        max_position=64,
    )
    layer.initialize_from_blocks(video, action)
    return layer, video, action


def video_freqs(sequence: int) -> torch.Tensor:
    return precompute_freqs_cis(4, end=sequence).unsqueeze(1)


def test_pair_projections_are_exact_copies_with_independent_trainable_storage():
    layer, video, action = make_layer()

    for pair_projection, source_projection in (
        (layer.pair_k, video.self_attn.k),
        (layer.pair_v, video.self_attn.v),
        (layer.o_ed, action.self_attn.o),
    ):
        torch.testing.assert_close(pair_projection.weight, source_projection.weight)
        torch.testing.assert_close(pair_projection.bias, source_projection.bias)
        assert pair_projection.weight.data_ptr() != source_projection.weight.data_ptr()
        assert pair_projection.bias.data_ptr() != source_projection.bias.data_ptr()
        assert pair_projection.weight.requires_grad
        assert pair_projection.bias.requires_grad

    torch.testing.assert_close(
        layer.pair_norm_k.weight,
        video.self_attn.norm_k.weight,
    )
    assert (
        layer.pair_norm_k.weight.data_ptr()
        != video.self_attn.norm_k.weight.data_ptr()
    )
    assert layer.pair_norm_k.weight.requires_grad

    expected_parameter_count = sum(parameter.numel() for parameter in layer.parameters())
    assert layer.parameters_added == expected_parameter_count

    with torch.no_grad():
        layer.pair_k.weight.add_(1.0)
    assert not torch.equal(layer.pair_k.weight, video.self_attn.k.weight)


def test_build_bank_matches_mean_head_top1_and_k1_carrier():
    layer, video, _ = make_layer(lags=(1,))
    batch, endpoints, spatial, heads, head_dim = 1, 2, 4, 2, 4
    sequence = endpoints * spatial
    query = torch.zeros(batch, sequence, heads, head_dim)
    key = torch.zeros_like(query)
    value = torch.arange(
        batch * sequence * heads * head_dim, dtype=torch.float32
    ).reshape(batch, sequence, heads, head_dim)

    # Only endpoint 1 is a late query.  The construction is the same
    # counterexample used by the independent oracle: early spatial index 0
    # must win mean-head logits, while index 1 wins the incorrect mean-QK rule.
    query[:, spatial:, :, :] = 0.0
    query[:, spatial:, 0, 0] = 2.0
    key[:, 0, 0, 0] = 1.0
    key[:, 0, 1, 0] = 1.0
    key[:, 1, 0, 0] = 0.0
    key[:, 1, 1, 0] = 4.0
    key[:, 2:spatial, :, 0] = -2.0

    bank = layer.build_bank(
        video_query=query.flatten(2),
        video_key=key.flatten(2),
        video_value=value.flatten(2),
        video_freqs=video_freqs(sequence),
        video_tokens_per_frame=spatial,
        action_sequence=4,
        video_attention_mask=torch.ones(sequence, sequence, dtype=torch.bool),
    )

    assert torch.equal(bank.early_indices, torch.zeros_like(bank.early_indices))
    assert torch.all(bank.endpoints > bank.endpoints - bank.lags)
    selected_value = value[:, 0].reshape(batch, 1, -1).expand(-1, spatial, -1)
    torch.testing.assert_close(bank.value, layer.pair_v(selected_value))

    # Guard the counterexample itself so this test cannot pass accidentally.
    q_late = query[:, spatial:]
    k_early = key[:, :spatial]
    headwise = torch.einsum("bihd,bjhd->bhij", q_late, k_early) / math.sqrt(head_dim)
    wrong = torch.einsum(
        "bid,bjd->bij", q_late.mean(dim=2), k_early.mean(dim=2)
    ) / math.sqrt(head_dim)
    assert torch.all(headwise.mean(dim=1).argmax(dim=-1) == 0)
    assert torch.all(wrong.argmax(dim=-1) == 1)


def test_official_ratio4_bank_has_294_strict_candidates():
    layer, video, _ = make_layer(lags=(1, 2))
    torch.manual_seed(11)
    endpoints, spatial = 3, 98
    sequence = endpoints * spatial
    query = torch.randn(1, sequence, 8)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    bank = layer.build_bank(
        video_query=query,
        video_key=key,
        video_value=value,
        video_freqs=video_freqs(sequence),
        video_tokens_per_frame=spatial,
        action_sequence=32,
        video_attention_mask=torch.ones(sequence, sequence, dtype=torch.bool),
    )

    assert bank.key.shape[:2] == (1, 294)
    assert bank.value.shape[:2] == (1, 294)
    assert bank.early_indices.shape == (1, 294)
    assert bank.late_indices.shape == (1, 294)
    assert torch.all(bank.lags > 0)
    assert torch.all(bank.endpoints - bank.lags >= 0)
    assert torch.all(bank.endpoints > bank.endpoints - bank.lags)
    assert set(zip(bank.endpoints.tolist(), bank.lags.tolist())) == {
        (1, 1),
        (2, 1),
        (2, 2),
    }
    assert bank.action_mask.shape == (32, 294)
    assert bool(bank.action_mask.all())
    assert int(layer.latest_stats()["candidates"].item()) == 294


def test_bank_distinguishes_invalid_qk_from_an_illegal_attention_mask():
    layer, _, _ = make_layer(lags=(1,))
    endpoints, spatial = 2, 4
    sequence = endpoints * spatial
    query = torch.randn(1, sequence, 8)
    key = torch.randn_like(query)
    value = torch.randn_like(query)
    kwargs = {
        "video_key": key,
        "video_value": value,
        "video_freqs": video_freqs(sequence),
        "video_tokens_per_frame": spatial,
        "action_sequence": 4,
    }

    poisoned_query = query.clone()
    poisoned_query[:, spatial, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="Q/K state"):
        layer.build_bank(
            video_query=poisoned_query,
            video_attention_mask=torch.ones(
                sequence, sequence, dtype=torch.bool
            ),
            **kwargs,
        )

    with pytest.raises(ValueError, match="no legal early-frame key"):
        layer.build_bank(
            video_query=query,
            video_attention_mask=torch.zeros(
                sequence, sequence, dtype=torch.bool
            ),
            **kwargs,
        )
