from __future__ import annotations

import torch

from fastwam.models.wan22.amf1_ed import AMF1EDLayer


def make_kwargs(*, action_sequence: int = 4) -> dict[str, object]:
    torch.manual_seed(20260829)
    batch, frames, spatial, heads, head_dim = 2, 3, 5, 2, 12
    shape = (batch, frames * spatial, heads * head_dim)
    phase = torch.randn(frames * spatial, 1, head_dim // 2)
    return {
        "video_query": torch.randn(shape),
        "video_key": torch.randn(shape),
        "video_value": torch.randn(shape),
        "video_freqs": torch.polar(torch.ones_like(phase), phase),
        "video_tokens_per_frame": spatial,
        "action_sequence": action_sequence,
        "video_attention_mask": None,
        "collect_stats": False,
        "validate_mask": False,
    }


def test_repeated_official_layout_reuses_cache_and_is_bitwise_equal():
    layer = AMF1EDLayer(attn_dim=24, action_hidden_dim=6, num_heads=2)
    kwargs = make_kwargs()

    first = layer.build_bank(**kwargs)
    cached_layout = layer._layout_cache
    cached_spatial = layer._pair_spatial_cache
    second = layer.build_bank(**kwargs)

    assert layer._layout_cache is cached_layout
    assert layer._pair_spatial_cache is cached_spatial
    assert torch.equal(second.key, first.key)
    assert torch.equal(second.value, first.value)
    assert torch.equal(second.early_indices, first.early_indices)
    assert second.action_mask is first.action_mask


def test_frequency_identity_and_action_shape_invalidate_only_their_caches():
    layer = AMF1EDLayer(attn_dim=24, action_hidden_dim=6, num_heads=2)
    kwargs = make_kwargs()
    first = layer.build_bank(**kwargs)
    first_spatial = layer._pair_spatial_cache

    changed = dict(kwargs)
    changed_frequency = kwargs["video_freqs"].clone()
    # Pair spatial RoPE gathers late-frame rows, so mutate a used endpoint row.
    changed_frequency[5] *= complex(0.0, 1.0)
    changed["video_freqs"] = changed_frequency
    second = layer.build_bank(**changed)
    assert layer._pair_spatial_cache is not first_spatial
    assert not torch.equal(second.key, first.key)

    different_action = dict(changed)
    different_action["action_sequence"] = 6
    third = layer.build_bank(**different_action)
    assert third.action_mask.shape == (6, 15)
    assert layer._layout_cache_signature[:3] == (3, 5, 6)


def test_cache_accepts_inference_tensors_without_version_counter():
    layer = AMF1EDLayer(attn_dim=24, action_hidden_dim=6, num_heads=2).eval()
    with torch.inference_mode():
        kwargs = make_kwargs()
        first = layer.build_bank(**kwargs)
        second = layer.build_bank(**kwargs)
    assert torch.equal(second.key, first.key)
    assert torch.equal(second.value, first.value)


def test_action_position_and_rope_cache_preserve_exact_output():
    layer = AMF1EDLayer(attn_dim=24, action_hidden_dim=6, num_heads=2)
    query = torch.randn(2, 4, 24)
    first = layer.action_query(query)
    cached_positions = next(iter(layer._action_position_cache.values()))
    second = layer.action_query(query)
    assert next(iter(layer._action_position_cache.values())) is cached_positions
    assert torch.equal(second, first)
