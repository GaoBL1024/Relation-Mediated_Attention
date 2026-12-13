"""Implementation-independent oracles for the fixed AMF-1 experiment.

The production implementation is free to batch or fuse these operations.  The
reference here deliberately uses explicit endpoint/lag loops so that an error
in a vectorized implementation is not repeated in its expected value.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from fastwam.models.wan22.amf1_ed import AMF1EDLayer


@dataclass(frozen=True)
class OracleSelection:
    endpoints: torch.Tensor
    lags: torch.Tensor
    late_indices: torch.Tensor
    early_indices: torch.Tensor
    carrier: torch.Tensor


def _complex_rope_oracle(
    x: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Rotate one real-valued RoPE axis using explicit complex arithmetic."""

    real_dim = x.shape[-1]
    assert real_dim > 0 and real_dim % 2 == 0
    inverse_frequency = torch.pow(
        10000.0,
        -torch.arange(0, real_dim, 2, dtype=torch.float64) / real_dim,
    )
    phase = torch.polar(
        torch.ones((*positions.shape, real_dim // 2), dtype=torch.float64),
        positions.to(torch.float64).unsqueeze(-1) * inverse_frequency,
    ).unsqueeze(2)
    complex_x = torch.view_as_complex(
        x.to(torch.float64).reshape(*x.shape[:-1], real_dim // 2, 2)
    )
    return torch.view_as_real(complex_x * phase).flatten(-2).to(x.dtype)


def _official_spatial_frequencies(
    *,
    temporal_positions: torch.Tensor,
    y_positions: torch.Tensor,
    x_positions: torch.Tensor,
) -> torch.Tensor:
    """Build official Wan [44 time, 42 y, 42 x] complex frequencies."""

    def frequencies(positions: torch.Tensor, real_dim: int) -> torch.Tensor:
        inverse_frequency = torch.pow(
            10000.0,
            -torch.arange(0, real_dim, 2, dtype=torch.float64) / real_dim,
        )
        phase = positions.to(torch.float64).unsqueeze(-1) * inverse_frequency
        return torch.polar(torch.ones_like(phase), phase)

    return torch.cat(
        (
            frequencies(temporal_positions, 44),
            frequencies(y_positions, 42),
            frequencies(x_positions, 42),
        ),
        dim=-1,
    ).unsqueeze(2)


def amf1_oracle(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    lags: tuple[int, ...],
) -> OracleSelection:
    """Select one early spatial token for every legal late query/frame pair.

    Inputs use ``[batch, endpoint, spatial, head, head_dim]``.  AMF-1 follows
    the released DiTFlow reduction: compute QK independently per head, average
    the resulting logits, then take the early-frame-local Top-1.
    """

    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("query, key and value must have identical shapes")
    if query.ndim != 5:
        raise ValueError("expected [batch, endpoint, spatial, head, head_dim]")

    batch, num_endpoints, spatial, _, head_dim = query.shape
    endpoint_parts: list[torch.Tensor] = []
    lag_parts: list[torch.Tensor] = []
    late_parts: list[torch.Tensor] = []
    early_parts: list[torch.Tensor] = []
    carrier_parts: list[torch.Tensor] = []

    for endpoint in range(1, num_endpoints):
        for lag in lags:
            early_endpoint = endpoint - lag
            if early_endpoint < 0:
                continue

            headwise_logits = torch.einsum(
                "bihd,bjhd->bhij",
                query[:, endpoint],
                key[:, early_endpoint],
            ) / math.sqrt(head_dim)
            selected = headwise_logits.mean(dim=1).argmax(dim=-1)

            selected_value = torch.gather(
                value[:, early_endpoint],
                1,
                selected[:, :, None, None].expand(
                    batch, spatial, value.shape[3], head_dim
                ),
            )
            endpoint_parts.append(
                torch.full((spatial,), endpoint, dtype=torch.long)
            )
            lag_parts.append(torch.full((spatial,), lag, dtype=torch.long))
            late_parts.append(torch.arange(spatial, dtype=torch.long))
            early_parts.append(selected)
            carrier_parts.append(selected_value)

    return OracleSelection(
        endpoints=torch.cat(endpoint_parts),
        lags=torch.cat(lag_parts),
        late_indices=torch.cat(late_parts),
        early_indices=torch.cat(early_parts, dim=1),
        carrier=torch.cat(carrier_parts, dim=1),
    )


def test_official_ratio4_geometry_has_exactly_294_amf1_candidates():
    # LIBERO: 33 raw observations sampled every 4 frames -> 9 RGB frames.
    sampled_rgb_frames = len(range(0, 33, 4))
    assert sampled_rgb_frames == 9

    # Wan VAE temporal factor 4 maps those frames to 3 latent endpoints.
    latent_endpoints = (sampled_rgb_frames - 1) // 4 + 1
    assert latent_endpoints == 3

    # 224x448 with the official VAE/patch geometry yields 98 tokens/endpoint.
    spatial_tokens = 98
    legal_blocks = sum(
        1
        for endpoint in range(1, latent_endpoints)
        for lag in (1, 2)
        if endpoint - lag >= 0
    )
    assert legal_blocks == 3
    assert legal_blocks * spatial_tokens == 294


def test_amf1_is_mean_of_headwise_logits_not_product_of_head_means():
    """A counterexample distinguishes the released rule from a common bug."""

    query = torch.zeros(1, 4, 2, 4)
    key = torch.zeros_like(query)

    # q_head0=2, q_head1=0 for every late spatial query.
    query[..., 0, 0] = 2.0
    # Candidate 0 wins mean_h(q_h @ k_h): (2*1 + 0*1)/2 = 1.
    key[:, 0, 0, 0] = 1.0
    key[:, 0, 1, 0] = 1.0
    # Candidate 1 incorrectly wins mean(q) @ mean(k), while its released score
    # is zero: (2*0 + 0*4)/2 = 0.
    key[:, 1, 0, 0] = 0.0
    key[:, 1, 1, 0] = 4.0
    key[:, 2:, :, 0] = -2.0

    headwise = torch.einsum("bihd,bjhd->bhij", query, key) / math.sqrt(4)
    released = headwise.mean(dim=1)
    wrong = torch.einsum(
        "bid,bjd->bij", query.mean(dim=2), key.mean(dim=2)
    ) / math.sqrt(4)

    assert released[0, 0].argmax().item() == 0
    assert wrong[0, 0].argmax().item() == 1


def test_oracle_emits_only_strict_late_to_early_edges():
    torch.manual_seed(20260815)
    tensors = torch.randn(1, 3, 7, 2, 4)
    selection = amf1_oracle(tensors, tensors + 0.1, tensors - 0.2, lags=(1, 2))

    early_endpoints = selection.endpoints.unsqueeze(0) - selection.lags
    assert torch.all(selection.lags > 0)
    assert torch.all(selection.endpoints.unsqueeze(0) > early_endpoints)
    assert set(zip(selection.endpoints.tolist(), selection.lags.tolist())) == {
        (1, 1),
        (2, 1),
        (2, 2),
    }
    assert selection.early_indices.shape == (1, 3 * 7)


def test_k1_selected_mass_carrier_is_exactly_the_selected_video_value():
    torch.manual_seed(7)
    selected_value = torch.randn(2, 11, 3, 5)
    selected_log_alpha = torch.randn(2, 11, 1, 3)

    # selected-mass normalization is over K.  For K=1, every head coefficient
    # is exactly one regardless of the original attention probability.
    used_alpha = torch.softmax(selected_log_alpha, dim=2)
    carrier = (
        used_alpha.permute(0, 1, 3, 2).unsqueeze(-1)
        * selected_value.unsqueeze(3)
    ).sum(dim=3)

    torch.testing.assert_close(used_alpha, torch.ones_like(used_alpha))
    torch.testing.assert_close(carrier, selected_value)


def test_production_head128_del_rope_matches_independent_complex_oracle():
    """Guard the production 44/42/42 split and its 22/22 time factorization."""

    layer = AMF1EDLayer(
        attn_dim=2 * 128,
        action_hidden_dim=8,
        num_heads=2,
        max_position=128,
    )
    assert (
        layer.head_dim,
        layer.time_dim,
        layer.span_dim,
        layer.anchor_dim,
        layer.y_dim,
        layer.x_dim,
    ) == (128, 44, 22, 22, 42, 42)

    torch.manual_seed(128)
    batch, sequence, heads = 2, 3, 2
    x = torch.randn(batch, sequence, heads * 128)
    pair_span = torch.tensor([[1, 4, 7], [2, 5, 8]])
    anchor_time = torch.tensor([[9, 12, 15], [10, 13, 16]])
    temporal_positions = torch.tensor([[3, 6, 11], [4, 8, 14]])
    y_positions = torch.tensor([[1, 2, 5], [3, 7, 9]])
    x_positions = torch.tensor([[4, 6, 8], [5, 10, 12]])
    video_frequencies = _official_spatial_frequencies(
        temporal_positions=temporal_positions,
        y_positions=y_positions,
        x_positions=x_positions,
    )
    assert video_frequencies.shape == (batch, sequence, 1, 64)

    actual = layer._factorized_rope(
        x,
        pair_span=pair_span,
        anchor_time=anchor_time,
        spatial_freqs=video_frequencies,
    )

    split_x = x.reshape(batch, sequence, heads, 128)
    span_x, anchor_x, y_x, spatial_x = torch.split(
        split_x,
        (22, 22, 42, 42),
        dim=-1,
    )
    expected = torch.cat(
        (
            _complex_rope_oracle(span_x, pair_span),
            _complex_rope_oracle(anchor_x, anchor_time),
            _complex_rope_oracle(y_x, y_positions),
            _complex_rope_oracle(spatial_x, x_positions),
        ),
        dim=-1,
    ).flatten(2)

    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

    # The original 44-channel Video time phase is deliberately replaced by
    # independent span/anchor del-RoPE.  Poisoning it must not change Pair K.
    poisoned_frequencies = video_frequencies.clone()
    poisoned_frequencies[..., :22] *= torch.polar(
        torch.ones(22, dtype=torch.float64),
        torch.arange(1, 23, dtype=torch.float64),
    )
    poisoned = layer._factorized_rope(
        x,
        pair_span=pair_span,
        anchor_time=anchor_time,
        spatial_freqs=poisoned_frequencies,
    )
    torch.testing.assert_close(poisoned, actual, rtol=0, atol=0)
