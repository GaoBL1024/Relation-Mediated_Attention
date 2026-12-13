from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn


OperatorMode = Literal[
    "point",
    "point_index",
    "point_time",
    "pair",
    "ct",
    "center",
    "endpoint",
    "endpoint_span_roll",
    "finite_difference",
]


@dataclass
class LocalWindow:
    values: torch.Tensor
    times: torch.Tensor
    valid: torch.Tensor
    indices: torch.Tensor


@dataclass
class OperatorOutput:
    prediction: torch.Tensor
    telemetry: dict[str, torch.Tensor]


def _split_heads(value: torch.Tensor, heads: int) -> torch.Tensor:
    *prefix, width = value.shape
    if width % heads:
        raise ValueError("embedding width must be divisible by heads")
    return value.view(*prefix, heads, width // heads)


def _merge_heads(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(-2)


def _rotate_pairs(value: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply ordinary 2-D RoPE rotations while evaluating phase in FP32."""
    rotary_dim = angles.shape[-1] * 2
    if rotary_dim > value.shape[-1]:
        raise ValueError("more rotary planes than value dimensions")
    source_dtype = value.dtype
    pair = value[..., :rotary_dim].float().reshape(*value.shape[:-1], -1, 2)
    cosine = torch.cos(angles.float())
    sine = torch.sin(angles.float())
    even, odd = pair[..., 0], pair[..., 1]
    rotated = torch.stack(
        (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
    ).flatten(-2).to(source_dtype)
    return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)


def _masked_softmax(logits: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    """Finite softmax with exact zeros for fully masked rows."""
    masked = logits.float().masked_fill(~valid, -torch.inf)
    has_value = valid.any(dim=dim, keepdim=True)
    safe = torch.where(has_value, masked, torch.zeros_like(masked))
    result = torch.softmax(safe, dim=dim)
    return torch.where(has_value, result, torch.zeros_like(result)).to(logits.dtype)


def select_local_window(
    values: torch.Tensor,
    times: torch.Tensor,
    valid: torch.Tensor,
    query_times: torch.Tensor,
    *,
    length: int,
    horizon_seconds: float,
    causal: bool,
) -> LocalWindow:
    """Select a true-timestamp local window for each query without interpolation.

    Causal queries receive the most recent ``length`` source observations in
    ``[tau-H, tau]``.  Oracle queries receive the nearest observations inside
    ``|t-tau| <= H``.  Returned tokens are ordered by their actual timestamps.
    """
    if values.ndim != 3 or times.ndim != 2 or valid.ndim != 2:
        raise ValueError("values/times/valid must have shapes [B,T,D]/[B,T]/[B,T]")
    if query_times.ndim == 1:
        query_times = query_times[:, None]
    if query_times.ndim != 2 or query_times.shape[0] != values.shape[0]:
        raise ValueError("query_times must have shape [B,Q]")
    if length <= 0 or horizon_seconds <= 0.0:
        raise ValueError("length and horizon_seconds must be positive")
    batch, source_length, width = values.shape
    query_length = query_times.shape[1]
    available = valid[:, None, :].expand(batch, query_length, source_length)
    delta = times[:, None, :] - query_times[:, :, None]
    if causal:
        available = available & (delta <= 1.0e-7) & (delta >= -horizon_seconds)
        score = times[:, None, :].expand_as(delta)
    else:
        available = available & (delta.abs() <= horizon_seconds)
        score = -delta.abs()
    safe_score = score.masked_fill(~available, -torch.inf)
    take = min(length, source_length)
    _, indices = torch.topk(safe_score, k=take, dim=-1, largest=True, sorted=False)
    selected_valid = torch.gather(available, -1, indices)
    selected_times = torch.gather(
        times[:, None, :].expand(batch, query_length, source_length), -1, indices
    )
    order_key = selected_times.masked_fill(~selected_valid, torch.inf)
    order = torch.argsort(order_key, dim=-1)
    indices = torch.gather(indices, -1, order)
    selected_valid = torch.gather(selected_valid, -1, order)
    selected_times = torch.gather(selected_times, -1, order)
    expanded_values = values[:, None].expand(batch, query_length, source_length, width)
    selected_values = torch.gather(
        expanded_values, 2, indices[..., None].expand(batch, query_length, take, width)
    )
    if take < length:
        pad = length - take
        selected_values = F.pad(selected_values, (0, 0, 0, pad))
        selected_times = F.pad(selected_times, (0, pad))
        selected_valid = F.pad(selected_valid, (0, pad), value=False)
        indices = F.pad(indices, (0, pad))
    selected_values = selected_values * selected_valid[..., None].to(selected_values.dtype)
    return LocalWindow(selected_values, selected_times, selected_valid, indices)


def _rotation_6d_to_matrix(value: torch.Tensor) -> torch.Tensor:
    first = F.normalize(value[..., :3], dim=-1, eps=1.0e-6)
    raw_second = value[..., 3:6]
    second = F.normalize(
        raw_second - (first * raw_second).sum(-1, keepdim=True) * first,
        dim=-1,
        eps=1.0e-6,
    )
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _rotation_log_vector(matrix: torch.Tensor) -> torch.Tensor:
    trace = matrix.diagonal(dim1=-2, dim2=-1).sum(-1)
    cosine = ((trace - 1.0) * 0.5).clamp(-1.0 + 1.0e-6, 1.0 - 1.0e-6)
    angle = torch.acos(cosine)
    vee = torch.stack(
        (matrix[..., 2, 1] - matrix[..., 1, 2],
         matrix[..., 0, 2] - matrix[..., 2, 0],
         matrix[..., 1, 0] - matrix[..., 0, 1]),
        dim=-1,
    )
    scale = angle / (2.0 * torch.sin(angle).clamp_min(1.0e-6))
    small = angle < 1.0e-3
    vector = vee * scale[..., None]
    return torch.where(small[..., None], 0.5 * vee, vector)


class DifferentialPairAttention(nn.Module):
    """Two-stage MiRA CT-RoPE + endpoint del-RoPE operator probe.

    The module is deliberately a maximal supernet.  All comparison modes have
    identical parameters and initial values; ``mode`` only selects a forward
    path.  Pair tokens are the unreduced ``alpha[a,b] * v[b]`` contributions of
    ordinary attention, rather than an additional nonlinear pair network.
    """

    modes = frozenset({
        "point",
        "point_index",
        "point_time",
        "pair",
        "ct",
        "center",
        "endpoint",
        "endpoint_span_roll",
        "finite_difference",
    })

    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        *,
        d_model: int = 128,
        heads: int = 4,
        window_length: int = 16,
        horizon_seconds: float = 0.30,
        time_unit_seconds: float = 0.02,
        rope_base: float = 10000.0,
        pair_min_span_seconds: float = 0.0,
        pair_max_span_seconds: float | None = None,
        pair_lags: tuple[int, ...] | None = None,
        pair_selection_execution: Literal["dense", "sparse_gather"] = "dense",
        source_mean: torch.Tensor | None = None,
        source_std: torch.Tensor | None = None,
        source_kind: Literal["pose_state", "pose_first"] = "pose_state",
    ):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        if (d_model // heads) % 2:
            raise ValueError("head dimension must be even for full-head RoPE")
        if source_kind not in {"pose_state", "pose_first"}:
            raise ValueError("unsupported source_kind")
        self.source_dim = int(source_dim)
        self.target_dim = int(target_dim)
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5
        self.window_length = int(window_length)
        self.horizon_seconds = float(horizon_seconds)
        self.time_unit_seconds = float(time_unit_seconds)
        self.pair_min_span_seconds = float(pair_min_span_seconds)
        self.pair_max_span_seconds = (
            None if pair_max_span_seconds is None else float(pair_max_span_seconds)
        )
        if self.pair_min_span_seconds < 0.0:
            raise ValueError("pair_min_span_seconds must be non-negative")
        if (
            self.pair_max_span_seconds is not None
            and self.pair_max_span_seconds <= self.pair_min_span_seconds
        ):
            raise ValueError(
                "pair_max_span_seconds must be greater than pair_min_span_seconds"
            )
        if pair_selection_execution not in {"dense", "sparse_gather"}:
            raise ValueError("unsupported pair_selection_execution")
        if pair_lags is not None:
            normalized_lags = tuple(sorted({int(lag) for lag in pair_lags}))
            if not normalized_lags or normalized_lags[0] <= 0:
                raise ValueError("pair_lags must contain positive integer lags")
            if normalized_lags[-1] >= self.window_length:
                raise ValueError("pair_lags must be smaller than window_length")
            self.pair_lags: tuple[int, ...] | None = normalized_lags
        else:
            self.pair_lags = None
        self.pair_selection_execution = pair_selection_execution
        self.source_kind = source_kind

        self.source_projection = nn.Linear(source_dim, d_model)
        self.source_norm = nn.LayerNorm(d_model)

        # Stage 1 matches MiRA's projection convention: Q/K/V may use bias;
        # the output projection is bias-free so pair contributions sum exactly.
        self.stage1_q = nn.Linear(d_model, d_model, bias=True)
        self.stage1_k = nn.Linear(d_model, d_model, bias=True)
        self.stage1_v = nn.Linear(d_model, d_model, bias=True)
        self.stage1_out = nn.Linear(d_model, d_model, bias=False)

        self.high_order_query = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.high_order_query, std=0.02)
        self.stage2_q = nn.Linear(d_model, d_model, bias=True)
        self.stage2_k = nn.Linear(d_model, d_model, bias=True)
        self.stage2_v = nn.Linear(d_model, d_model, bias=True)
        self.stage2_out = nn.Linear(d_model, d_model, bias=False)

        self.point_q = nn.Linear(d_model, d_model, bias=True)
        self.point_k = nn.Linear(d_model, d_model, bias=True)
        self.point_v = nn.Linear(d_model, d_model, bias=True)
        self.point_out = nn.Linear(d_model, d_model, bias=False)

        # Both supported physical routes produce six-dimensional finite
        # differences (linear + angular).  The second-order head may predict
        # only the linear first three channels.
        self.finite_difference_projection = nn.Linear(6, d_model, bias=True)
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, target_dim),
        )

        plane_index = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        frequencies = 1.0 / (float(rope_base) ** (plane_index / self.head_dim))
        sigma = torch.where(
            torch.arange(plane_index.numel()) % 2 == 0,
            torch.ones_like(plane_index),
            -torch.ones_like(plane_index),
        )
        self.register_buffer("rope_frequencies", frequencies, persistent=True)
        self.register_buffer("endpoint_sigma", sigma, persistent=True)
        mean = torch.zeros(source_dim) if source_mean is None else source_mean.float()
        std = torch.ones(source_dim) if source_std is None else source_std.float()
        self.register_buffer("source_mean", mean, persistent=True)
        self.register_buffer("source_std", std, persistent=True)

    def _angles(self, times: torch.Tensor) -> torch.Tensor:
        return (
            times.float()[..., None]
            / self.time_unit_seconds
            * self.rope_frequencies.float()
        )

    def _index_angles(self, indices: torch.Tensor) -> torch.Tensor:
        """Canonical RoPE phase for dimensionless token indices.

        The legacy ``point`` path routed indices through ``_angles`` and thus
        divided them by ``time_unit_seconds``.  It remains available only to
        reproduce earlier results.  New ordinary-QKV controls use this method.
        """
        return indices.float()[..., None] * self.rope_frequencies.float()

    def _reference_time(self, window: LocalWindow) -> torch.Tensor:
        masked = window.times.masked_fill(~window.valid, torch.inf)
        reference = masked.amin(dim=-1)
        return torch.where(torch.isfinite(reference), reference, torch.zeros_like(reference))

    def _standard_rope(self, value: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # value [..., H, Dh], times [...] -> angles [..., 1, P]
        return _rotate_pairs(value, self._angles(times).unsqueeze(-2))

    def _pair_validity(self, window: LocalWindow) -> torch.Tensor:
        """Return the frozen true-time pair bank mask for one local window.

        The default interval ``[0, +inf)`` exactly reproduces the historical
        ordered L^2 pair bank, including self-pairs.  A positive lower bound
        removes zero/near-zero spans; an upper bound removes long-span pairs.
        The implementation is a dense diagnostic mask: it changes which pair
        tokens can carry attention, but does not claim sparse-kernel FLOP gains.
        """
        pair_valid = (
            window.valid[:, :, :, None]
            & window.valid[:, :, None, :]
        )
        if self.pair_min_span_seconds > 0.0 or self.pair_max_span_seconds is not None:
            span = (
                window.times[:, :, None, :]
                - window.times[:, :, :, None]
            ).abs()
            if self.pair_min_span_seconds > 0.0:
                pair_valid = pair_valid & (span >= self.pair_min_span_seconds)
            if self.pair_max_span_seconds is not None:
                pair_valid = pair_valid & (span <= self.pair_max_span_seconds)
        return pair_valid

    def _pair_edge_indices(
        self, length: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic directed endpoint indices for sparse Stage 2.

        ``pair_lags=None`` preserves the historical row-major ordered L^2 bank,
        including self-pairs.  Explicit positive lags keep both directions and
        exclude self-pairs.  The selector is parameter-free and depends only on
        the sorted local-window indices; endpoint phases still use true times.
        """
        index = torch.arange(length, device=device, dtype=torch.long)
        if self.pair_lags is None:
            a = index[:, None].expand(length, length).reshape(-1)
            b = index[None, :].expand(length, length).reshape(-1)
            return a, b
        left: list[torch.Tensor] = []
        right: list[torch.Tensor] = []
        for lag in self.pair_lags:
            start = index[: length - lag]
            end = index[lag:]
            left.extend((start, end))
            right.extend((end, start))
        return torch.cat(left), torch.cat(right)

    def _stage1_sparse_edges(
        self, window: LocalWindow, use_ct_rope: bool
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Compute standard Stage-1 attention and gather only selected edges.

        Stage 1 retains the O(L^2 d) score computation of ordinary dense QKV,
        but Stage-2 pair features, projections, and memory scale with E rather
        than L^2.  This is the execution path used by the L=64 visibility study.
        """
        source = self.source_norm(self.source_projection(window.values))
        q = _split_heads(self.stage1_q(source), self.heads).permute(0, 1, 3, 2, 4)
        k = _split_heads(self.stage1_k(source), self.heads).permute(0, 1, 3, 2, 4)
        v = _split_heads(self.stage1_v(source), self.heads).permute(0, 1, 3, 2, 4)
        if use_ct_rope:
            reference = self._reference_time(window)
            relative = window.times - reference[..., None]
            q = _rotate_pairs(q, self._angles(relative)[:, :, None])
            k = _rotate_pairs(k, self._angles(relative)[:, :, None])
        logits = torch.einsum("bqhid,bqhjd->bqhij", q, k) * self.scale
        a_index, b_index = self._pair_edge_indices(
            window.times.shape[-1], window.times.device
        )
        selected = torch.zeros(
            (window.times.shape[-1], window.times.shape[-1]),
            dtype=torch.bool,
            device=window.times.device,
        )
        selected[a_index, b_index] = True
        dense_valid = self._pair_validity(window) & selected.view(1, 1, *selected.shape)
        alpha = _masked_softmax(logits, dense_valid[:, :, None], dim=-1)
        edge_alpha = alpha[..., a_index, b_index]
        edge_v = v.index_select(3, b_index)
        pair_heads = edge_alpha[..., None] * edge_v
        pair = pair_heads.permute(0, 1, 3, 2, 4).flatten(-2)
        pair_valid = dense_valid[..., a_index, b_index]
        pair = pair * pair_valid[..., None].to(pair.dtype)
        time_a = window.times.index_select(-1, a_index)
        time_b = window.times.index_select(-1, b_index)
        return pair, alpha, pair_valid, time_a, time_b, a_index, b_index

    def _stage2_sparse_edges(
        self,
        pair: torch.Tensor,
        pair_valid: torch.Tensor,
        time_a: torch.Tensor,
        time_b: torch.Tensor,
        window: LocalWindow,
        query_times: torch.Tensor,
        geometry: Literal["none", "center", "endpoint", "endpoint_span_roll"],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, queries, edge_count, _ = pair.shape
        query = self.high_order_query.view(1, 1, -1).expand(batch, queries, -1)
        q = _split_heads(self.stage2_q(query), self.heads).unsqueeze(-2)
        k = _split_heads(self.stage2_k(pair), self.heads).permute(0, 1, 3, 2, 4)
        v = _split_heads(self.stage2_v(pair), self.heads).permute(0, 1, 3, 2, 4)
        reference = self._reference_time(window)
        if geometry != "none":
            query_relative = query_times - reference
            q = _rotate_pairs(q, self._angles(query_relative)[:, :, None, None])
            midpoint = 0.5 * (time_a + time_b)
            if geometry == "center":
                angles = self._angles(midpoint - reference[..., None])
            else:
                if geometry == "endpoint_span_roll":
                    rolled_time_b = torch.roll(time_b, shifts=1, dims=-1)
                    half_span = 0.5 * (rolled_time_b - time_a)
                else:
                    half_span = 0.5 * (time_b - time_a)
                endpoint = midpoint[..., None] + self.endpoint_sigma * half_span[..., None]
                angles = (
                    (endpoint - reference[..., None, None]).float()
                    / self.time_unit_seconds
                    * self.rope_frequencies.float()
                )
            k = _rotate_pairs(k, angles[:, :, None])
        logits = torch.einsum("bqhxd,bqhkd->bqhxk", q, k) * self.scale
        valid = pair_valid[:, :, None, None, :]
        beta = _masked_softmax(logits, valid, dim=-1)
        update = torch.einsum("bqhxk,bqhkd->bqhxd", beta, v).squeeze(-2)
        update = self.stage2_out(_merge_heads(update))
        update = update * pair_valid.any(-1)[..., None].to(update.dtype)
        return update, beta.squeeze(-2)

    def _stage1_pairs(
        self, window: LocalWindow, use_ct_rope: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source = self.source_norm(self.source_projection(window.values))
        q = _split_heads(self.stage1_q(source), self.heads).permute(0, 1, 3, 2, 4)
        k = _split_heads(self.stage1_k(source), self.heads).permute(0, 1, 3, 2, 4)
        v = _split_heads(self.stage1_v(source), self.heads).permute(0, 1, 3, 2, 4)
        if use_ct_rope:
            reference = self._reference_time(window)
            relative = window.times - reference[..., None]
            q = _rotate_pairs(q, self._angles(relative)[:, :, None])
            k = _rotate_pairs(k, self._angles(relative)[:, :, None])
        logits = torch.einsum("bqhid,bqhjd->bqhij", q, k) * self.scale
        pair_valid = self._pair_validity(window)
        alpha = _masked_softmax(logits, pair_valid[:, :, None], dim=-1)
        pair_heads = alpha[..., None] * v[:, :, :, None, :, :]
        pair = pair_heads.permute(0, 1, 3, 4, 2, 5).flatten(-2)
        pair = pair * pair_valid[..., None].to(pair.dtype)
        return pair, alpha, pair_valid

    def _finite_difference_pairs(
        self, window: LocalWindow
    ) -> tuple[torch.Tensor, torch.Tensor]:
        physical = window.values.float() * self.source_std + self.source_mean
        a = physical[:, :, :, None, :]
        b = physical[:, :, None, :, :]
        dt = window.times[:, :, None, :] - window.times[:, :, :, None]
        pair_valid = self._pair_validity(window) & (dt.abs() > 1.0e-6)
        if self.source_kind == "pose_state":
            linear = (b[..., :3] - a[..., :3]) / dt[..., None].clamp(
                max=-1.0e-6
            ).where(dt[..., None] < 0, dt[..., None].clamp_min(1.0e-6))
            matrix_a = _rotation_6d_to_matrix(a[..., 3:9])
            matrix_b = _rotation_6d_to_matrix(b[..., 3:9])
            relative = matrix_a.transpose(-1, -2) @ matrix_b
            angular = _rotation_log_vector(relative) / dt[..., None].clamp(
                max=-1.0e-6
            ).where(dt[..., None] < 0, dt[..., None].clamp_min(1.0e-6))
            difference = torch.cat((linear, angular), dim=-1)
        else:
            difference = (b - a) / dt[..., None].clamp(
                max=-1.0e-6
            ).where(dt[..., None] < 0, dt[..., None].clamp_min(1.0e-6))
        difference = torch.where(
            pair_valid[..., None], difference, torch.zeros_like(difference)
        )
        return self.finite_difference_projection(difference), pair_valid

    def _stage2(
        self,
        pair: torch.Tensor,
        pair_valid: torch.Tensor,
        window: LocalWindow,
        query_times: torch.Tensor,
        geometry: Literal["none", "center", "endpoint", "endpoint_span_roll"],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, queries, length_a, length_b, _ = pair.shape
        pair_count = length_a * length_b
        flat = pair.flatten(2, 3)
        query = self.high_order_query.view(1, 1, -1).expand(batch, queries, -1)
        q = _split_heads(self.stage2_q(query), self.heads).permute(0, 1, 2, 3)
        k = _split_heads(self.stage2_k(flat), self.heads).permute(0, 1, 3, 2, 4)
        v = _split_heads(self.stage2_v(flat), self.heads).permute(0, 1, 3, 2, 4)
        q = q.unsqueeze(-2)  # [B,Q,H,1,Dh]
        reference = self._reference_time(window)
        if geometry != "none":
            query_relative = query_times - reference
            q = _rotate_pairs(q, self._angles(query_relative)[:, :, None, None])
            time_a = window.times[:, :, :, None].expand(-1, -1, -1, length_b)
            time_b = window.times[:, :, None, :].expand(-1, -1, length_a, -1)
            if geometry == "center":
                plane_time = 0.5 * (time_a + time_b)
                angles = self._angles(plane_time - reference[..., None, None])
            else:
                midpoint = 0.5 * (time_a + time_b)
                if geometry == "endpoint_span_roll":
                    # Deterministic negative control: preserve each pair token
                    # and its midpoint, but cyclically assign the b-endpoint of
                    # another valid pair in the same sample/query.  This breaks
                    # the signed half-span identity without changing parameters
                    # or introducing an additional RNG stream.
                    valid_count = window.valid.sum(-1).clamp_min(1)
                    b_index = torch.arange(length_b, device=window.times.device)
                    b_index = b_index.view(1, 1, length_b).expand(
                        batch, queries, length_b
                    )
                    rolled_b_index = torch.where(
                        b_index < valid_count[..., None],
                        (b_index + 1) % valid_count[..., None],
                        b_index,
                    )
                    rolled_time_b = torch.gather(
                        window.times, -1, rolled_b_index
                    )[:, :, None, :].expand(-1, -1, length_a, -1)
                    half_span = 0.5 * (rolled_time_b - time_a)
                else:
                    half_span = 0.5 * (time_b - time_a)
                endpoint = (
                    midpoint[..., None]
                    + self.endpoint_sigma * half_span[..., None]
                )
                angles = (
                    (endpoint - reference[..., None, None, None]).float()
                    / self.time_unit_seconds
                    * self.rope_frequencies.float()
                )
            angles = angles.flatten(2, 3)[:, :, None]
            k = _rotate_pairs(k, angles)
        logits = torch.einsum("bqhxd,bqhkd->bqhxk", q, k) * self.scale
        valid = pair_valid.flatten(2, 3)[:, :, None, None, :]
        beta = _masked_softmax(logits, valid, dim=-1)
        update = torch.einsum("bqhxk,bqhkd->bqhxd", beta, v).squeeze(-2)
        update = self.stage2_out(_merge_heads(update.permute(0, 1, 2, 3)))
        has_pair = pair_valid.flatten(2, 3).any(-1)
        update = update * has_pair[..., None].to(update.dtype)
        return update, beta.squeeze(-2)

    def _point_attention(
        self,
        window: LocalWindow,
        query_times: torch.Tensor,
        geometry: Literal["legacy_index", "canonical_index", "actual_time"],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.source_norm(self.source_projection(window.values))
        batch, queries, length, _ = source.shape
        query = self.high_order_query.view(1, 1, -1).expand(batch, queries, -1)
        q = _split_heads(self.point_q(query), self.heads).unsqueeze(-2)
        k = _split_heads(self.point_k(source), self.heads).permute(0, 1, 3, 2, 4)
        v = _split_heads(self.point_v(source), self.heads).permute(0, 1, 3, 2, 4)
        if geometry == "actual_time":
            reference = self._reference_time(window)
            q_coordinate = query_times - reference
            k_coordinate = window.times - reference[..., None]
            q_angles = self._angles(q_coordinate)
            k_angles = self._angles(k_coordinate)
        else:
            q_index = torch.full(
                (batch, queries), float(length), device=source.device
            )
            k_index = torch.arange(
                length, device=source.device, dtype=torch.float32
            )
            k_index = k_index.view(1, 1, length).expand(batch, queries, length)
            if geometry == "canonical_index":
                q_angles = self._index_angles(q_index)
                k_angles = self._index_angles(k_index)
            else:
                q_angles = self._angles(q_index)
                k_angles = self._angles(k_index)
        q = _rotate_pairs(q, q_angles[:, :, None, None])
        k = _rotate_pairs(k, k_angles[:, :, None])
        logits = torch.einsum("bqhxd,bqhkd->bqhxk", q, k) * self.scale
        valid = window.valid[:, :, None, None, :]
        attention = _masked_softmax(logits, valid, dim=-1)
        update = torch.einsum("bqhxk,bqhkd->bqhxd", attention, v).squeeze(-2)
        update = self.point_out(_merge_heads(update))
        update = update * window.valid.any(-1)[..., None].to(update.dtype)
        return update, attention.squeeze(-2)

    def reconstruct_stage1_output(
        self, pair: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """Expose the exact ordinary-attention reduction for unit tests/audits."""
        reduced = (pair * valid[..., None].to(pair.dtype)).sum(dim=-2)
        return self.stage1_out(reduced)

    def forward(
        self,
        source_values: torch.Tensor,
        source_times: torch.Tensor,
        source_valid: torch.Tensor,
        query_times: torch.Tensor,
        *,
        mode: OperatorMode,
        causal: bool = True,
    ) -> OperatorOutput:
        if mode not in self.modes:
            raise ValueError(f"unsupported operator mode: {mode}")
        if query_times.ndim == 1:
            query_times = query_times[:, None]
        window = select_local_window(
            source_values, source_times, source_valid, query_times,
            length=self.window_length,
            horizon_seconds=self.horizon_seconds,
            causal=causal,
        )
        if mode in {"point", "point_index", "point_time"}:
            point_geometry: Literal[
                "legacy_index", "canonical_index", "actual_time"
            ] = (
                "canonical_index" if mode == "point_index" else
                "actual_time" if mode == "point_time" else
                "legacy_index"
            )
            update, attention = self._point_attention(
                window, query_times, point_geometry
            )
            pair_valid = window.valid
            stage1_entropy = torch.zeros((), device=update.device)
            stage2_entropy = -(
                attention.float().clamp_min(1.0e-12).log() * attention.float()
            ).sum(-1).mean()
            self_pair_mass = torch.zeros((), device=update.device)
            pair_count_mean = window.valid.sum(-1).float().mean()
            pair_span_mean = torch.zeros((), device=update.device)
            pair_pruned_fraction = torch.zeros((), device=update.device)
            pair_compute_fraction = torch.zeros((), device=update.device)
            pair_capacity = window.valid.sum(-1).float().mean()
        else:
            sparse_edges = (
                self.pair_selection_execution == "sparse_gather"
                and mode != "finite_difference"
            )
            if mode == "finite_difference":
                pair, pair_valid = self._finite_difference_pairs(window)
                alpha = None
                time_a = time_b = a_index = b_index = None
            elif sparse_edges:
                (
                    pair,
                    alpha,
                    pair_valid,
                    time_a,
                    time_b,
                    a_index,
                    b_index,
                ) = self._stage1_sparse_edges(
                    window,
                    use_ct_rope=mode in {
                        "ct", "center", "endpoint", "endpoint_span_roll"
                    },
                )
            else:
                pair, alpha, pair_valid = self._stage1_pairs(
                    window,
                    use_ct_rope=mode in {
                        "ct", "center", "endpoint", "endpoint_span_roll"
                    },
                )
                time_a = time_b = a_index = b_index = None
            geometry: Literal[
                "none", "center", "endpoint", "endpoint_span_roll"
            ] = (
                "center" if mode == "center" else
                "endpoint_span_roll" if mode == "endpoint_span_roll" else
                "endpoint" if mode in {"endpoint", "finite_difference"} else
                "none"
            )
            if sparse_edges:
                assert time_a is not None and time_b is not None
                update, attention = self._stage2_sparse_edges(
                    pair, pair_valid, time_a, time_b,
                    window, query_times, geometry,
                )
            else:
                update, attention = self._stage2(
                    pair, pair_valid, window, query_times, geometry
                )
            if alpha is None:
                stage1_entropy = torch.zeros((), device=update.device)
            else:
                stage1_entropy = -(
                    alpha.float().clamp_min(1.0e-12).log() * alpha.float()
                ).sum(-1).mean()
            stage2_entropy = -(
                attention.float().clamp_min(1.0e-12).log() * attention.float()
            ).sum(-1).mean()
            flat_attention = attention.mean(dim=2)
            all_pair_valid = (
                window.valid[:, :, :, None] & window.valid[:, :, None, :]
            )
            if sparse_edges:
                assert a_index is not None and b_index is not None
                assert time_a is not None and time_b is not None
                edge_self = (a_index == b_index).view(1, 1, -1)
                self_pair_mass = (flat_attention * edge_self).sum(-1).mean()
                pair_count_mean = pair_valid.sum(-1).float().mean()
                pair_span = (time_b - time_a).abs()
                pair_capacity = torch.tensor(
                    float(a_index.numel()), device=pair_valid.device
                )
                pair_compute_fraction = pair_capacity / float(
                    self.window_length * self.window_length
                )
            else:
                diagonal = torch.eye(
                    self.window_length, device=pair_valid.device, dtype=torch.bool
                ).reshape(1, 1, -1)
                self_pair_mass = (flat_attention * diagonal).sum(-1).mean()
                pair_count_mean = pair_valid.sum(dim=(-1, -2)).float().mean()
                pair_span = (
                    window.times[:, :, None, :]
                    - window.times[:, :, :, None]
                ).abs()
                pair_capacity = torch.tensor(
                    float(self.window_length * self.window_length),
                    device=pair_valid.device,
                )
                pair_compute_fraction = torch.ones((), device=pair_valid.device)
            pair_span_mean = (
                (pair_span * pair_valid.to(pair_span.dtype)).sum()
                / pair_valid.sum().clamp_min(1).to(pair_span.dtype)
            )
            pair_pruned_fraction = 1.0 - (
                pair_valid.sum().float()
                / all_pair_valid.sum().clamp_min(1).float()
            )
        prediction = self.output_head(update)
        valid_fraction = pair_valid.float().mean()
        telemetry = {
            "valid_fraction": valid_fraction.detach(),
            "stage1_attention_entropy": stage1_entropy.detach(),
            "stage2_attention_entropy": stage2_entropy.detach(),
            "self_pair_mass": self_pair_mass.detach(),
            "pair_count_mean": pair_count_mean.detach(),
            "pair_span_mean_seconds": pair_span_mean.detach(),
            "pair_pruned_fraction": pair_pruned_fraction.detach(),
            "pair_compute_fraction": pair_compute_fraction.detach(),
            "pair_capacity": pair_capacity.detach(),
            "selected_time_span_seconds": (
                (window.times.amax(-1) - window.times.masked_fill(~window.valid, torch.inf).amin(-1))
                .masked_fill(~window.valid.any(-1), 0.0)
                .mean()
                .detach()
            ),
        }
        return OperatorOutput(prediction, telemetry)


class DifferentialOperatorSystem(nn.Module):
    """Maximal zero-to-first and first-to-second probe system."""

    def __init__(self, config: dict[str, Any], normalization: dict[str, Any]):
        super().__init__()
        model = config["model"]
        common = {
            "d_model": int(model.get("d_model", 128)),
            "heads": int(model.get("num_heads", 4)),
            "window_length": int(model.get("window_length", 16)),
            "horizon_seconds": float(model.get("horizon_seconds", 0.30)),
            "time_unit_seconds": float(model.get("time_unit_seconds", 0.02)),
            "rope_base": float(model.get("rope_base", 10000.0)),
            "pair_min_span_seconds": float(
                model.get("pair_min_span_seconds", 0.0)
            ),
            "pair_max_span_seconds": (
                None
                if model.get("pair_max_span_seconds") is None
                else float(model["pair_max_span_seconds"])
            ),
            "pair_lags": (
                None
                if model.get("pair_lags") is None
                else tuple(int(value) for value in model["pair_lags"])
            ),
            "pair_selection_execution": str(
                model.get("pair_selection_execution", "dense")
            ),
        }

        def stat(stream: str, key: str) -> torch.Tensor:
            return torch.tensor(normalization[stream][key], dtype=torch.float32)

        self.zero_to_first = DifferentialPairAttention(
            9, 6,
            source_mean=stat("pose_state", "mean"),
            source_std=stat("pose_state", "std"),
            source_kind="pose_state",
            **common,
        )
        self.first_to_second = DifferentialPairAttention(
            6, 3,
            source_mean=stat("pose_first", "mean"),
            source_std=stat("pose_first", "std"),
            source_kind="pose_first",
            **common,
        )

    @staticmethod
    def state_sha256(state: dict[str, torch.Tensor]) -> str:
        import hashlib

        digest = hashlib.sha256()
        for name, value in sorted(state.items()):
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("utf-8"))
            digest.update(str(tuple(value.shape)).encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
