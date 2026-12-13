from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .constants import IMU_STREAMS, STREAM_DIMS, STREAMS


class _FallbackRMSNorm(nn.Module):
    """RMSNorm compatibility for the project's older local PyTorch runtime."""

    def __init__(self, normalized_shape: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        epsilon = torch.finfo(value.dtype).eps
        normalized = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True) + epsilon
        )
        return normalized * self.weight.to(value.dtype)


def _rms_norm(normalized_shape: int) -> nn.Module:
    rms_norm = getattr(nn, "RMSNorm", None)
    return (
        rms_norm(normalized_shape)
        if rms_norm is not None
        else _FallbackRMSNorm(normalized_shape)
    )


def _causal_mask(query_length: int, key_length: int, device: torch.device) -> torch.Tensor:
    query_time = torch.linspace(0.0, 1.0, query_length, device=device)[:, None]
    key_time = torch.linspace(0.0, 1.0, key_length, device=device)[None, :]
    return key_time > query_time + 1.0e-7


def _causal_integral_matrix(
    query_length: int, key_length: int, device: torch.device, dtype: torch.dtype,
) -> torch.Tensor:
    """Unit lower-triangular carrier on normalized physical time."""
    return (~_causal_mask(query_length, key_length, device)).to(dtype=dtype)


def _causal_dt_integral_matrix(
    query_time: torch.Tensor, key_time: torch.Tensor, key_dt: float | torch.Tensor,
    query_valid: torch.Tensor | None = None, key_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal Riemann carrier on a shared physical time axis, in seconds.

    Inputs may be unbatched ``[T]`` or batched ``[B, T]``.  The output is
    ``[Q, K]`` or ``[B, Q, K]`` and supports rectangular 100 Hz -> 50 Hz
    mappings without normalizing the two endpoints independently.
    """
    unbatched = query_time.ndim == 1 and key_time.ndim == 1
    if query_time.ndim == 1:
        query_time = query_time[None]
    if key_time.ndim == 1:
        key_time = key_time[None]
    batch = max(query_time.shape[0], key_time.shape[0])
    query_time = query_time.expand(batch, -1)
    key_time = key_time.expand(batch, -1)
    causal = key_time[:, None, :] <= query_time[:, :, None] + 1.0e-7
    dt = torch.as_tensor(key_dt, device=key_time.device, dtype=key_time.dtype)
    if dt.ndim == 0:
        dt = dt.expand(batch, key_time.shape[1])
    elif dt.ndim == 1:
        dt = dt[None].expand(batch, -1)
    result = causal.to(key_time.dtype) * dt[:, None, :]
    if query_valid is not None:
        if query_valid.ndim == 1:
            query_valid = query_valid[None]
        result = result * query_valid[:, :, None].to(result.dtype)
    if key_valid is not None:
        if key_valid.ndim == 1:
            key_valid = key_valid[None]
        result = result * key_valid[:, None, :].to(result.dtype)
    return result[0] if unbatched else result


def _valid_mask(value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return torch.ones(value.shape[:2], dtype=torch.bool, device=value.device)
    return mask.to(device=value.device, dtype=torch.bool)


def _relative_time_features(
    times: torch.Tensor, d_model: int, window_seconds: float,
    scale: float = 0.1, harmonics: tuple[int, ...] = (1, 2, 4, 8),
) -> torch.Tensor:
    """Fixed, frequency-limited features on a window-local physical clock.

    The first eight channels encode four harmonics whose periods are
    ``window_seconds / harmonic``. Remaining channels stay zero, which keeps
    the feature RMS comparable to the learned index embeddings without adding
    trainable parameters or high-frequency timestamp capacity.
    """
    if times.ndim != 2:
        raise ValueError("relative time features require times with shape [B,T]")
    if window_seconds <= 0.0:
        raise ValueError("window_seconds must be positive")
    feature_count = 2 * len(harmonics)
    if d_model < feature_count:
        raise ValueError(
            f"d_model={d_model} is smaller than {feature_count} relative-time channels"
        )
    phase = (
        2.0 * math.pi * times.float()[..., None]
        / float(window_seconds)
        * torch.as_tensor(harmonics, device=times.device, dtype=torch.float32)
    )
    encoded = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1) * float(scale)
    result = torch.zeros(
        *times.shape, d_model, device=times.device, dtype=torch.float32
    )
    result[..., :feature_count] = encoded
    return result


class ContinuousTimeAttention(nn.Module):
    """Multi-head attention with optional timestamp RoPE and batched causal masks."""

    def __init__(
        self, d_model: int, heads: int, dropout: float,
        use_continuous_time_rope: bool, time_unit_seconds: float,
        rope_phase_precision: str = "input",
        rope_frequency_mode: str = "legacy",
        rope_base: float = 10000.0,
        rope_min_period_seconds: float = 0.1,
        rope_max_period_seconds: float = 8.0,
        rope_use_learned_scale: bool = False,
        rope_use_phase_gate: bool = False,
    ):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        if rope_phase_precision not in {"input", "fp32"}:
            raise ValueError(
                "rope_phase_precision must be one of {'input', 'fp32'}"
            )
        if rope_frequency_mode not in {"legacy", "physical_band"}:
            raise ValueError(
                "rope_frequency_mode must be one of {'legacy', 'physical_band'}"
            )
        if time_unit_seconds <= 0.0:
            raise ValueError("time_unit_seconds must be positive")
        if rope_base <= 0.0:
            raise ValueError("rope_base must be positive")
        if (
            rope_min_period_seconds <= 0.0
            or rope_max_period_seconds < rope_min_period_seconds
        ):
            raise ValueError(
                "RoPE physical periods must satisfy 0 < min_period <= max_period"
            )
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = self.head_dim ** -0.5
        self.use_continuous_time_rope = bool(use_continuous_time_rope)
        self.time_unit_seconds = float(time_unit_seconds)
        self.rope_phase_precision = str(rope_phase_precision)
        self.rope_frequency_mode = str(rope_frequency_mode)
        self.rope_use_learned_scale = bool(rope_use_learned_scale)
        self.rope_use_phase_gate = bool(rope_use_phase_gate)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        rotary_dim = self.head_dim - self.head_dim % 2
        pair_indices = torch.arange(0, rotary_dim, 2, dtype=torch.float32)
        if self.rope_frequency_mode == "legacy":
            # Dimensionless omega_i from ordinary text RoPE.  Physical phase is
            # theta_i(t) = omega_i * t / time_unit_seconds.
            frequencies = 1.0 / (
                float(rope_base)
                ** (pair_indices / max(rotary_dim, 1))
            )
        else:
            # Directly cover the motion-relevant physical periods instead of
            # inheriting the text-token base.  Frequencies are radians/second.
            periods = torch.logspace(
                math.log10(float(rope_min_period_seconds)),
                math.log10(float(rope_max_period_seconds)),
                steps=pair_indices.numel(),
                dtype=torch.float32,
            )
            frequencies = (2.0 * math.pi) / periods
        self.register_buffer("rope_frequencies", frequencies, persistent=False)

    def _split(self, value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = value.shape
        return value.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

    def rope_periods_seconds(self) -> torch.Tensor:
        """Return the represented physical periods for audit and logging."""
        if self.rope_frequency_mode == "legacy":
            return (
                2.0 * math.pi * self.time_unit_seconds
                / self.rope_frequencies.float()
            )
        return 2.0 * math.pi / self.rope_frequencies.float()

    def _rope(
        self, value: torch.Tensor, times: torch.Tensor | None,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.use_continuous_time_rope or times is None:
            return value
        rotary_dim = self.rope_frequencies.numel() * 2
        if rotary_dim == 0:
            return value
        phase_dtype = (
            torch.float32 if self.rope_phase_precision == "fp32" else value.dtype
        )
        phase_time = times.to(device=value.device, dtype=phase_dtype)
        frequencies = self.rope_frequencies.to(
            device=value.device, dtype=phase_dtype
        )
        if self.rope_frequency_mode == "legacy":
            # Keep this operation order for the input-precision arm so it
            # exactly reproduces the original BF16 phase quantization.
            phase_time = phase_time / self.time_unit_seconds
        angles = phase_time[:, None, :, None] * frequencies[None, None, None]
        if self.rope_use_learned_scale:
            if rope_log_scale is None:
                raise ValueError("learned RoPE scale requires rope_log_scale")
            angles = angles * torch.exp(rope_log_scale.float()).to(phase_dtype)
        if self.rope_use_phase_gate:
            if rope_phase_gate is None:
                raise ValueError("gated RoPE requires rope_phase_gate")
            angles = angles * torch.tanh(rope_phase_gate.float()).to(phase_dtype)
        cosine = torch.cos(angles).to(value.dtype)
        sine = torch.sin(angles).to(value.dtype)
        rotary = value[..., :rotary_dim].reshape(*value.shape[:-1], -1, 2)
        even, odd = rotary[..., 0], rotary[..., 1]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2)
        return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        query_times: torch.Tensor | None = None, key_times: torch.Tensor | None = None,
        query_valid: torch.Tensor | None = None, key_valid: torch.Tensor | None = None,
        causal: bool = False,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
        return_qk: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self._rope(
            self._split(self.q_proj(query)), query_times,
            rope_log_scale, rope_phase_gate,
        )
        k = self._rope(
            self._split(self.k_proj(key)), key_times,
            rope_log_scale, rope_phase_gate,
        )
        v = self._split(self.v_proj(value))
        query_valid = _valid_mask(query, query_valid)
        key_valid = _valid_mask(key, key_valid)
        allowed = query_valid[:, :, None] & key_valid[:, None, :]
        if causal:
            if query_times is None or key_times is None:
                causal_allowed = ~_causal_mask(
                    query.shape[1], key.shape[1], query.device
                )[None]
            else:
                causal_allowed = (
                    key_times[:, None, :] <= query_times[:, :, None] + 1.0e-7
                )
            allowed = allowed & causal_allowed
        update = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed[:, None],
            dropout_p=self.dropout.p if self.training else 0.0,
            scale=self.scale,
        )
        # PyTorch 2.2 returns NaN for a fully masked row.  Such a row carries
        # no update; selecting an explicit zero before the output projection
        # keeps padded/no-source queries finite across supported runtimes.
        has_key = allowed.any(dim=-1)
        update = torch.where(
            has_key[:, None, :, None], update, torch.zeros_like(update)
        )
        update = update.transpose(1, 2).contiguous().view(query.shape)
        update = self.out_proj(update)
        update = update * (query_valid & has_key)[:, :, None].to(update.dtype)
        if return_qk:
            # The cache contains the exact projected (and, when enabled,
            # timestamp-rotated) tensors used by the same-order attention.
            # It deliberately does not materialize or retain the N x N logits.
            return update, q, k
        return update


class SigmaEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        value = torch.stack(
            [sigma, torch.log(sigma.clamp_min(1.0e-6)), torch.sin(math.pi * sigma), torch.cos(math.pi * sigma)],
            dim=-1,
        )
        return self.net(value.float())


class ContextLayer(nn.Module):
    def __init__(
        self, d_model: int, heads: int, ffn: int, dropout: float,
        use_continuous_time_rope: bool = False, time_unit_seconds: float = 0.01,
        rope_options: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ContinuousTimeAttention(
            d_model, heads, dropout, use_continuous_time_rope, time_unit_seconds,
            **(rope_options or {}),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d_model))

    def forward(
        self, value: torch.Tensor, times: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.norm1(value)
        update = self.attn(
            normalized, normalized, normalized, times, times, valid, valid, causal=True,
            rope_log_scale=rope_log_scale, rope_phase_gate=rope_phase_gate,
        )
        value = value + update
        result = value + self.ffn(self.norm2(value))
        if valid is not None:
            result = result * valid[:, :, None].to(result.dtype)
        return result


class EventConditionedTowerFlow(nn.Module):
    """Causal solver-free latent flow followed by a gated observation update."""

    def __init__(self, d_model: int, time_unit_seconds: float = 0.01):
        super().__init__()
        self.time_unit_seconds = float(time_unit_seconds)
        self.norm = nn.LayerNorm(d_model)
        self.vector_field = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )
        self.observation_gate = nn.Linear(2 * d_model, d_model)
        self.flow_scale = nn.Parameter(torch.full((), 1.0e-2))
        self.last_flow_update_rms: torch.Tensor | None = None
        self.last_observation_gate_mean: torch.Tensor | None = None
        self.last_observation_gate_std: torch.Tensor | None = None
        self.last_observation_gate_saturation: torch.Tensor | None = None

    def forward(
        self, observations: torch.Tensor, times: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = _valid_mask(observations, valid)
        delta = torch.diff(times, dim=-1, prepend=times[:, :1])
        delta = torch.tanh((delta / self.time_unit_seconds).clamp_min(0.0))
        delta = delta[:, :, None].to(observations.dtype)
        flow_updates = (
            torch.tanh(self.flow_scale).to(observations.dtype)
            * delta
            * torch.tanh(self.vector_field(self.norm(observations)))
            * valid[:, :, None].to(observations.dtype)
        )
        cumulative_before_event = torch.cumsum(flow_updates, dim=1) - flow_updates
        propagated = observations[:, :1] + cumulative_before_event
        gates = torch.sigmoid(
            self.observation_gate(torch.cat((observations, propagated), dim=-1))
        )
        result = gates * observations + (1.0 - gates) * propagated
        result = result * valid[:, :, None].to(result.dtype)
        with torch.no_grad():
            self.last_flow_update_rms = flow_updates.float().square().mean().sqrt()
            valid_gates = gates[valid[:, :, None].expand_as(gates)].float()
            if valid_gates.numel():
                self.last_observation_gate_mean = valid_gates.mean()
                self.last_observation_gate_std = valid_gates.std(unbiased=False)
                self.last_observation_gate_saturation = (
                    ((valid_gates < 0.01) | (valid_gates > 0.99)).float().mean()
                )
        return result


class CausalIntegralOperator(nn.Module):
    """Fixed all-one causal integration with learnable value/output maps."""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        # Biases are intentionally disabled: a constant bias would itself be
        # accumulated once per causal source token.
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_length: int, sources: list[torch.Tensor]) -> torch.Tensor:
        if not sources:
            raise ValueError("CausalIntegralOperator requires at least one source")
        integrated = None
        for source in sources:
            carrier = _causal_integral_matrix(query_length, source.shape[1], source.device, source.dtype)
            update = torch.matmul(carrier, self.value(source))
            integrated = update if integrated is None else integrated + update
        return self.dropout(self.output(integrated))


class DirectedTimeIntegralOperator(nn.Module):
    """Source-specific, fixed-dt causal integration with configurable gates.

    ``scalar_shared`` preserves the physical-v2 operator: sources have separate
    value maps, but are summed before one output projection and scalar gate.
    ``edge_channel`` keeps every physical edge separate through optional
    post-integral normalization and a bounded channel-wise gate while sharing
    the output map, so the ablation changes only gate granularity.
    """

    def __init__(
        self, d_model: int, dropout: float, source_names: tuple[str, ...],
        source_dt: dict[str, float], gate_init: float,
        gate_type: str = "scalar_shared", post_norm: str = "none",
        gate_scale: float = 0.1, gate_parameterization: str = "scaled_tanh",
        target_seconds: float = 2.0, normalize_dt_by_target: bool = False,
    ):
        super().__init__()
        if gate_type not in {"scalar_shared", "edge_channel"}:
            raise ValueError(f"Unknown integral gate type: {gate_type}")
        if post_norm not in {"none", "rmsnorm"}:
            raise ValueError(f"Unknown integral post norm: {post_norm}")
        if gate_parameterization not in {"scaled_tanh", "scaled_tanh_unit_slope"}:
            raise ValueError(f"Unknown integral gate parameterization: {gate_parameterization}")
        if gate_type == "scalar_shared" and post_norm != "none":
            raise ValueError("post-integral normalization requires edge_channel gates")
        self.source_names = source_names
        self.source_dt = source_dt
        self.gate_type = gate_type
        self.post_norm_type = post_norm
        self.gate_scale = float(gate_scale)
        self.gate_parameterization = gate_parameterization
        self.target_seconds = float(target_seconds)
        self.normalize_dt_by_target = bool(normalize_dt_by_target)
        self.value = nn.ModuleDict({name: nn.Linear(d_model, d_model, bias=False) for name in source_names})
        self.output = nn.Linear(d_model, d_model, bias=False)
        if gate_type == "scalar_shared":
            self.gate = nn.Parameter(torch.full((), float(gate_init)))
            self.edge_gate = None
            self.edge_norm = None
        else:
            if self.gate_scale <= 0.0:
                raise ValueError("integral gate scale must be positive")
            ratio = float(gate_init) / self.gate_scale
            if abs(ratio) >= 1.0:
                raise ValueError("absolute integral gate init must be smaller than gate scale")
            raw_gate_init = math.atanh(ratio)
            if gate_parameterization == "scaled_tanh_unit_slope":
                raw_gate_init *= self.gate_scale
            self.gate = None
            self.edge_gate = nn.ParameterDict({
                name: nn.Parameter(torch.full((d_model,), raw_gate_init)) for name in source_names
            })
            self.edge_norm = nn.ModuleDict({
                name: _rms_norm(d_model) if post_norm == "rmsnorm" else nn.Identity()
                for name in source_names
            })
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, query_time: torch.Tensor, sources: dict[str, torch.Tensor],
        source_times: dict[str, torch.Tensor],
        query_valid: torch.Tensor | None = None,
        source_valid: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        integrated = None
        for name in self.source_names:
            source = sources[name]
            times = source_times[name]
            nominal_dt = float(self.source_dt[name])
            dt = torch.diff(times, dim=-1, prepend=times[:, :1])
            if dt.shape[1] > 1:
                dt[:, 0] = dt[:, 1]
            else:
                dt[:, 0] = nominal_dt
            dt = dt.clamp_min(0.0)
            if self.normalize_dt_by_target:
                dt = dt / self.target_seconds
            valid = None if source_valid is None else source_valid.get(name)
            carrier = _causal_dt_integral_matrix(
                query_time, times, dt, query_valid=query_valid, key_valid=valid
            )
            update = torch.bmm(carrier.to(source.dtype), self.value[name](source))
            if self.gate_type == "edge_channel":
                # Keep one shared output map so the gate ablation does not also
                # change the projection parameterization. Linearity makes this
                # identical to projecting the summed sources before gating.
                update = self.output(update)
                update = self.edge_norm[name](update)
                raw_gate = self.edge_gate[name]
                if self.gate_parameterization == "scaled_tanh_unit_slope":
                    raw_gate = raw_gate / self.gate_scale
                gate = self.gate_scale * torch.tanh(raw_gate)
                update = gate.to(update.dtype)[None, None] * update
            integrated = update if integrated is None else integrated + update
        if integrated is None:
            raise ValueError("DirectedTimeIntegralOperator requires at least one configured source")
        if self.gate_type == "scalar_shared":
            return self.gate.to(integrated.dtype) * self.dropout(self.output(integrated))
        return self.dropout(integrated)


class GatedTimeIntegralKVInput(nn.Module):
    """Blend ordinary and causal-dt-integrated source states before K/V maps.

    The same blended source is passed to the existing ``MultiheadAttention``,
    so its original K/V projections are reused.  A zero gate is therefore
    exactly the ordinary QKV path, without an extra residual branch.
    """

    def __init__(
        self, source_names: tuple[str, ...], source_dt: dict[str, float],
        gate_init: float = 0.0, gate_scale: float = 1.0,
    ):
        super().__init__()
        if gate_scale <= 0.0:
            raise ValueError("KV integral gate scale must be positive")
        ratio = float(gate_init) / float(gate_scale)
        if abs(ratio) >= 1.0:
            raise ValueError("absolute KV integral gate init must be smaller than gate scale")
        self.source_names = source_names
        self.source_dt = source_dt
        self.gate_scale = float(gate_scale)
        raw_init = self.gate_scale * math.atanh(ratio)
        self.edge_gate = nn.ParameterDict({
            name: nn.Parameter(torch.full((), raw_init)) for name in source_names
        })

    def effective_gate(self, name: str) -> torch.Tensor:
        return self.gate_scale * torch.tanh(self.edge_gate[name] / self.gate_scale)

    def forward(
        self, sources: dict[str, torch.Tensor], source_times: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        result = dict(sources)
        for name in self.source_names:
            source = sources[name]
            time = source_times[name]
            carrier = _causal_dt_integral_matrix(time, time, self.source_dt[name])
            integrated = torch.bmm(carrier.to(source.dtype), source)
            gate = self.effective_gate(name).to(source.dtype)
            result[name] = source + gate * (integrated - source)
        return result


class SparseCausalStencil(NamedTuple):
    """Sparse source intervals attached to every higher-order query."""

    index_a: torch.Tensor
    index_b: torch.Tensor
    time_a: torch.Tensor
    time_b: torch.Tensor
    center: torch.Tensor
    half_span: torch.Tensor
    availability: torch.Tensor
    valid: torch.Tensor


def _gather_sparse_sequence(
    value: torch.Tensor, indices: torch.Tensor,
) -> torch.Tensor:
    """Gather ``[B, N, ...]`` at ``[B, Q, K]`` without an N x Q expansion."""
    if value.ndim < 2 or indices.ndim != 3 or value.shape[0] != indices.shape[0]:
        raise ValueError("sparse gather expects value [B,N,...] and indices [B,Q,K]")
    batch, queries, edges = indices.shape
    flat_indices = indices.reshape(batch, queries * edges)
    gather_indices = flat_indices.view(
        batch, queries * edges, *([1] * (value.ndim - 2))
    ).expand(batch, queries * edges, *value.shape[2:])
    gathered = torch.gather(value, 1, gather_indices)
    return gathered.reshape(batch, queries, edges, *value.shape[2:])


def _sorted_valid_source_timestamps(
    source_times: torch.Tensor, source_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress valid timestamps into a sorted prefix without an ``N x N`` grid.

    The returned indices refer to the original source sequence.  Sorting rather
    than merely replacing invalid entries by ``+inf`` also supports internal
    validity gaps and externally supplied context/target concatenations.
    """
    if source_times.shape != source_valid.shape:
        raise ValueError("source validity mask must match source timestamps")
    if source_times.shape[1] == 0:
        raise ValueError("cross-order stencil requires at least one source token")
    sortable = torch.where(
        source_valid,
        source_times,
        torch.full_like(source_times, float("inf")),
    )
    order = torch.argsort(sortable, dim=1, stable=True)
    sorted_times = torch.gather(sortable, 1, order).contiguous()
    sorted_valid = torch.gather(source_valid, 1, order)
    return sorted_times, order, sorted_valid


class SparseCausalStencilSelector(nn.Module):
    """Select six frozen causal endpoint pairs on actual timestamps.

    Every configured ``(a_offset, b_offset)`` denotes desired endpoints
    ``(tau-a_offset, tau-b_offset)`` with ``a_offset > b_offset >= 0``. The
    latest observed source token no later than each desired endpoint is used.
    Consequently the edge bank is always ``[B,Q,6]`` and never an
    ``N_source x N_query`` grid.
    """

    edge_count = 6

    def __init__(
        self, endpoint_offsets_seconds: tuple[tuple[float, float], ...],
    ):
        super().__init__()
        if (
            len(endpoint_offsets_seconds) != self.edge_count
            or any(
                len(pair) != 2 or pair[0] <= pair[1] or pair[1] < 0.0
                for pair in endpoint_offsets_seconds
            )
        ):
            raise ValueError(
                "cross-order stencil requires six (a,b) offsets with a > b >= 0"
            )
        self.register_buffer(
            "endpoint_offsets_seconds",
            torch.tensor(endpoint_offsets_seconds, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self, source_times: torch.Tensor, query_times: torch.Tensor,
        source_valid: torch.Tensor | None = None,
        query_valid: torch.Tensor | None = None,
    ) -> SparseCausalStencil:
        if source_times.ndim != 2 or query_times.ndim != 2:
            raise ValueError("stencil timestamps must have shape [B,T]")
        if source_times.shape[0] != query_times.shape[0]:
            raise ValueError("source and query timestamps must share a batch")
        if source_valid is None:
            source_valid = torch.ones_like(source_times, dtype=torch.bool)
        else:
            source_valid = source_valid.to(source_times.device, dtype=torch.bool)
        if query_valid is None:
            query_valid = torch.ones_like(query_times, dtype=torch.bool)
        else:
            query_valid = query_valid.to(query_times.device, dtype=torch.bool)
        if source_valid.shape != source_times.shape or query_valid.shape != query_times.shape:
            raise ValueError("stencil validity masks must match their timestamps")

        search_times, source_order, sorted_valid = _sorted_valid_source_timestamps(
            source_times, source_valid
        )
        offsets = self.endpoint_offsets_seconds.to(
            device=query_times.device, dtype=query_times.dtype
        )
        desired_a = query_times[:, :, None] - offsets[None, None, :, 0]
        desired_b = query_times[:, :, None] - offsets[None, None, :, 1]
        raw_a = (
            torch.searchsorted(search_times, desired_a.flatten(1).contiguous(), right=True)
            .view_as(desired_a) - 1
        )
        raw_b = (
            torch.searchsorted(search_times, desired_b.flatten(1).contiguous(), right=True)
            .view_as(desired_b) - 1
        )
        rank_a = raw_a.clamp(min=0, max=source_times.shape[1] - 1)
        rank_b = raw_b.clamp(min=0, max=source_times.shape[1] - 1)
        index_a = torch.gather(source_order, 1, rank_a.flatten(1)).view_as(rank_a)
        index_b = torch.gather(source_order, 1, rank_b.flatten(1)).view_as(rank_b)

        time_a = torch.gather(source_times, 1, index_a.flatten(1)).view_as(index_a)
        time_b = torch.gather(source_times, 1, index_b.flatten(1)).view_as(index_b)
        valid_a = torch.gather(sorted_valid, 1, rank_a.flatten(1)).view_as(rank_a)
        valid_b = torch.gather(sorted_valid, 1, rank_b.flatten(1)).view_as(rank_b)
        valid = (
            (raw_a >= 0)
            & (raw_b >= 0)
            & (rank_a < rank_b)
            & valid_a
            & valid_b
            & (time_b > time_a + 1.0e-7)
            & (time_b <= query_times[:, :, None] + 1.0e-7)
            & query_valid[:, :, None]
        )
        center = 0.5 * (time_a + time_b)
        half_span = 0.5 * (time_b - time_a)
        return SparseCausalStencil(
            index_a=index_a,
            index_b=index_b,
            time_a=time_a,
            time_b=time_b,
            center=center,
            half_span=half_span,
            # An interval becomes available only when its later endpoint has
            # been observed; this is the causal clock used by the mask.
            availability=time_b,
            valid=valid,
        )


class CausalQuantilePairSelector(nn.Module):
    """Build all causal pairs from continuous-time quantile landmarks.

    For every query time ``tau``, ``landmark_count`` desired times are spaced
    uniformly over the *actual causal time range* of valid source tokens.  A
    batched ``searchsorted(..., right=True)`` maps each desired time to the
    nearest real token on its left.  All ordered landmark pairs are returned;
    duplicate mapped landmarks are retained in the fixed-width bank but marked
    invalid by the strict ``t1 < t2 <= tau`` contract.

    Memory is ``O(B*N + B*Q*(M + choose(M,2)))``.  In particular this selector
    never constructs a source-by-source or source-by-query dense square tensor.
    """

    def __init__(self, landmark_count: int = 6):
        super().__init__()
        if landmark_count < 2:
            raise ValueError("causal quantile selector requires at least two landmarks")
        self.landmark_count = int(landmark_count)
        pairs = torch.triu_indices(
            self.landmark_count, self.landmark_count, offset=1
        )
        self.pair_count = int(pairs.shape[1])
        self.edge_count = self.pair_count
        self.register_buffer("pair_landmark_a", pairs[0], persistent=False)
        self.register_buffer("pair_landmark_b", pairs[1], persistent=False)
        self.register_buffer(
            "landmark_quantiles",
            torch.linspace(0.0, 1.0, self.landmark_count, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self, source_times: torch.Tensor, query_times: torch.Tensor,
        source_valid: torch.Tensor | None = None,
        query_valid: torch.Tensor | None = None,
    ) -> SparseCausalStencil:
        if source_times.ndim != 2 or query_times.ndim != 2:
            raise ValueError("stencil timestamps must have shape [B,T]")
        if source_times.shape[0] != query_times.shape[0]:
            raise ValueError("source and query timestamps must share a batch")
        if source_valid is None:
            source_valid = torch.ones_like(source_times, dtype=torch.bool)
        else:
            source_valid = source_valid.to(source_times.device, dtype=torch.bool)
        if query_valid is None:
            query_valid = torch.ones_like(query_times, dtype=torch.bool)
        else:
            query_valid = query_valid.to(query_times.device, dtype=torch.bool)
        if source_valid.shape != source_times.shape or query_valid.shape != query_times.shape:
            raise ValueError("stencil validity masks must match their timestamps")

        search_times, source_order, sorted_valid = _sorted_valid_source_timestamps(
            source_times, source_valid
        )
        batch, queries = query_times.shape
        source_length = source_times.shape[1]

        last_rank = torch.searchsorted(
            search_times, query_times.contiguous(), right=True
        ) - 1
        has_causal_source = last_rank >= 0
        safe_last_rank = last_rank.clamp(min=0, max=source_length - 1)
        first_time = search_times[:, :1].expand(batch, queries)
        last_time = torch.gather(search_times, 1, safe_last_rank)
        safe_first_time = torch.where(
            has_causal_source, first_time, torch.zeros_like(first_time)
        )
        safe_last_time = torch.where(
            has_causal_source, last_time, safe_first_time
        )
        quantiles = self.landmark_quantiles.to(
            device=query_times.device, dtype=query_times.dtype
        )
        desired = safe_first_time[:, :, None] + (
            safe_last_time - safe_first_time
        )[:, :, None] * quantiles[None, None]
        landmark_raw_rank = torch.searchsorted(
            search_times, desired.flatten(1).contiguous(), right=True
        ).view(batch, queries, self.landmark_count) - 1
        landmark_rank = landmark_raw_rank.clamp(min=0, max=source_length - 1)
        landmark_index = torch.gather(
            source_order, 1, landmark_rank.flatten(1)
        ).view_as(landmark_rank)
        landmark_time = torch.gather(
            source_times, 1, landmark_index.flatten(1)
        ).view_as(landmark_index)
        landmark_sorted_valid = torch.gather(
            sorted_valid, 1, landmark_rank.flatten(1)
        ).view_as(landmark_rank)
        landmark_valid = (
            has_causal_source[:, :, None]
            & (landmark_raw_rank >= 0)
            & (landmark_rank <= last_rank[:, :, None])
            & landmark_sorted_valid
            & query_valid[:, :, None]
        )
        # Invalid rows must stay numerically finite because downstream RoPE is
        # evaluated before the edge mask is applied.
        landmark_time = torch.where(
            landmark_valid, landmark_time, query_times[:, :, None]
        )

        pair_a = self.pair_landmark_a.to(query_times.device)
        pair_b = self.pair_landmark_b.to(query_times.device)
        index_a = landmark_index.index_select(-1, pair_a)
        index_b = landmark_index.index_select(-1, pair_b)
        time_a = landmark_time.index_select(-1, pair_a)
        time_b = landmark_time.index_select(-1, pair_b)
        valid = (
            landmark_valid.index_select(-1, pair_a)
            & landmark_valid.index_select(-1, pair_b)
            & (time_b > time_a + 1.0e-7)
            & (time_b <= query_times[:, :, None] + 1.0e-7)
            & query_valid[:, :, None]
        )
        center = 0.5 * (time_a + time_b)
        half_span = 0.5 * (time_b - time_a)
        return SparseCausalStencil(
            index_a=index_a,
            index_b=index_b,
            time_a=time_a,
            time_b=time_b,
            center=center,
            half_span=half_span,
            availability=time_b,
            valid=valid,
        )


class CrossOrderCTRoPERoute(nn.Module):
    """Sparse adjacent-order bridge with two-basis continuous-time RoPE."""

    carrier_modes = ("pair", "qk_logit", "qk_hadamard", "latent_difference")
    pair_selectors = ("fixed_stencil", "causal_quantile_pairs")
    time_geometries = (
        "none", "mlp", "center", "span", "center_span",
        "span_only", "lag_only", "span_lag_2d", "age_2d",
    )

    def __init__(
        self, d_model: int, heads: int, dropout: float, carrier_mode: str,
        time_geometry: str,
        endpoint_offsets_seconds: tuple[tuple[float, float], ...],
        min_period_seconds: float,
        max_period_seconds: float, gate_init: float = 0.0,
        gate_scale: float = 1.0,
        pair_selector: str = "fixed_stencil", landmark_count: int = 6,
        source_scope: str = "target_only",
    ):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        if carrier_mode not in self.carrier_modes:
            raise ValueError(f"Unknown cross-order carrier: {carrier_mode}")
        if time_geometry not in self.time_geometries:
            raise ValueError(f"Unknown cross-order time geometry: {time_geometry}")
        if pair_selector not in self.pair_selectors:
            raise ValueError(f"Unknown cross-order pair selector: {pair_selector}")
        if source_scope not in {"target_only", "context_target"}:
            raise ValueError(f"Unknown cross-order source scope: {source_scope}")
        if min_period_seconds <= 0.0 or max_period_seconds < min_period_seconds:
            raise ValueError("Center/Span periods must satisfy 0 < min <= max")
        if gate_scale <= 0.0 or abs(gate_init) >= gate_scale:
            raise ValueError("cross-order route gate requires abs(init) < scale")
        self.d_model = int(d_model)
        self.heads = int(heads)
        self.head_dim = d_model // heads
        if self.head_dim < 4 or self.head_dim % 2:
            raise ValueError(
                "cross-order CT-RoPE requires an even head dimension of at least four"
            )
        self.scale = self.head_dim ** -0.5
        self.carrier_mode = str(carrier_mode)
        self.time_geometry = str(time_geometry)
        self.pair_selector = str(pair_selector)
        self.landmark_count = int(landmark_count)
        self.source_scope = str(source_scope)
        self.gate_scale = float(gate_scale)
        self.selector = (
            SparseCausalStencilSelector(endpoint_offsets_seconds)
            if self.pair_selector == "fixed_stencil"
            else CausalQuantilePairSelector(self.landmark_count)
        )
        self.pair_count = int(self.selector.edge_count)

        # Carrier alternatives are all instantiated so changing the carrier is
        # a runtime ablation with identical parameter keys and initialization.
        self.source_norm = nn.LayerNorm(d_model)
        self.pair_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.qk_logit_proj = nn.Linear(heads, d_model)
        self.qk_hadamard_proj = nn.Linear(d_model, d_model)
        self.latent_difference_proj = nn.Linear(d_model, d_model, bias=False)
        self.edge_norm = nn.LayerNorm(d_model)
        self.query_norm = nn.LayerNorm(d_model)
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        time_hidden = max(8, 2 * heads)
        self.time_bias_mlp = nn.Sequential(
            nn.Linear(2, time_hidden), nn.SiLU(), nn.Linear(time_hidden, heads)
        )
        self.dropout = nn.Dropout(dropout)
        raw_gate = gate_scale * math.atanh(float(gate_init) / gate_scale)
        self.route_gate = nn.Parameter(torch.full((), raw_gate))
        # Detached read-only diagnostics populated by the latest forward.
        self.last_edge_update_rms: torch.Tensor | None = None
        self.last_gated_update_rms: torch.Tensor | None = None
        self.last_attention_entropy: torch.Tensor | None = None
        self.last_valid_edge_fraction: torch.Tensor | None = None
        self.last_effective_gate: torch.Tensor | None = None

        first_dim = max(2, ((self.head_dim // 2) // 2) * 2)
        second_dim = self.head_dim - first_dim
        if second_dim < 2 or second_dim % 2:
            raise ValueError("head dimension cannot be split into two even subspaces")
        self.first_time_dim = first_dim
        self.second_time_dim = second_dim
        # Compatibility aliases for the original Center/Span geometry.
        self.center_dim = self.first_time_dim
        self.span_dim = self.second_time_dim
        periods = torch.logspace(
            math.log10(float(min_period_seconds)),
            math.log10(float(max_period_seconds)),
            steps=max(self.first_time_dim, self.second_time_dim) // 2,
            dtype=torch.float32,
        )
        self.register_buffer(
            "physical_frequencies", (2.0 * math.pi) / periods, persistent=False
        )

    @property
    def center_frequencies(self) -> torch.Tensor:
        return self.physical_frequencies[:self.center_dim // 2]

    @property
    def span_frequencies(self) -> torch.Tensor:
        return self.physical_frequencies[:self.span_dim // 2]

    def effective_gate(self) -> torch.Tensor:
        return self.gate_scale * torch.tanh(self.route_gate / self.gate_scale)

    def _split(self, value: torch.Tensor) -> torch.Tensor:
        # Works for both [B,Q,D] and [B,Q,K,D].
        return value.unflatten(-1, (self.heads, self.head_dim)).movedim(-2, 1)

    @staticmethod
    def _rotate_segment(
        value: torch.Tensor, times: torch.Tensor, start: int,
        frequencies: torch.Tensor,
    ) -> torch.Tensor:
        rotary_dim = frequencies.numel() * 2
        segment = value[..., start:start + rotary_dim]
        pairs = segment.reshape(*segment.shape[:-1], -1, 2)
        angles = (
            times.float()[:, None, ..., None]
            * frequencies.float().to(times.device)[None, None]
        )
        cosine = torch.cos(angles).to(value.dtype)
        sine = torch.sin(angles).to(value.dtype)
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2)
        return torch.cat(
            (value[..., :start], rotated, value[..., start + rotary_dim:]), dim=-1
        )

    def _time_geometry_rope(
        self, query: torch.Tensor, key: torch.Tensor,
        query_times: torch.Tensor, stencil: SparseCausalStencil,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_frequencies = self.physical_frequencies[:self.first_time_dim // 2]
        second_frequencies = self.physical_frequencies[:self.second_time_dim // 2]
        center = stencil.center
        half_span = stencil.half_span
        if self.time_geometry in {"center", "center_span"}:
            query = self._rotate_segment(
                query, query_times, 0, first_frequencies
            )
            key = self._rotate_segment(key, center, 0, first_frequencies)
        if self.time_geometry in {"span", "center_span"}:
            query = self._rotate_segment(
                query, torch.zeros_like(query_times), self.first_time_dim,
                second_frequencies,
            )
            key = self._rotate_segment(
                key, half_span, self.first_time_dim, second_frequencies
            )
        span = stencil.time_b - stencil.time_a
        if self.time_geometry in {"span_only", "span_lag_2d"}:
            # q_time - k_time = 0 - (-span) = span.
            query = self._rotate_segment(
                query, torch.zeros_like(query_times), 0, first_frequencies
            )
            key = self._rotate_segment(key, -span, 0, first_frequencies)
        if self.time_geometry in {"lag_only", "span_lag_2d"}:
            # q_time - k_time = tau - t2 = lag.
            query = self._rotate_segment(
                query, query_times, self.first_time_dim, second_frequencies
            )
            key = self._rotate_segment(
                key, stencil.time_b, self.first_time_dim, second_frequencies
            )
        if self.time_geometry == "age_2d":
            # The two bases carry the endpoint ages (tau-t1, tau-t2).
            query = self._rotate_segment(
                query, query_times, 0, first_frequencies
            )
            key = self._rotate_segment(key, stencil.time_a, 0, first_frequencies)
            query = self._rotate_segment(
                query, query_times, self.first_time_dim, second_frequencies
            )
            key = self._rotate_segment(
                key, stencil.time_b, self.first_time_dim, second_frequencies
            )
        return query, key

    # Retain the old helper name for downstream diagnostics and tests.
    def _center_span_rope(
        self, query: torch.Tensor, key: torch.Tensor,
        query_times: torch.Tensor, center: torch.Tensor,
        half_span: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(center, dtype=torch.long)
        stencil = SparseCausalStencil(
            zeros, zeros, center - half_span, center + half_span,
            center, half_span, center + half_span,
            torch.ones_like(center, dtype=torch.bool),
        )
        return self._time_geometry_rope(query, key, query_times, stencil)

    def _carrier(
        self, source_state: torch.Tensor, source_q: torch.Tensor,
        source_k: torch.Tensor, stencil: SparseCausalStencil,
    ) -> torch.Tensor:
        normalized = self.source_norm(source_state)
        state_a = _gather_sparse_sequence(normalized, stencil.index_a)
        state_b = _gather_sparse_sequence(normalized, stencil.index_b)
        if self.carrier_mode == "pair":
            edge = self.pair_proj(torch.cat((state_a, state_b), dim=-1))
        elif self.carrier_mode == "latent_difference":
            delta_time = (stencil.time_b - stencil.time_a).clamp_min(1.0e-6)
            # This is a literal finite-difference carrier. In particular, do
            # not apply scale-invariant normalization after dividing by dt.
            derivative = (
                self.latent_difference_proj(state_b)
                - self.latent_difference_proj(state_a)
            ) / delta_time[:, :, :, None].to(state_b.dtype)
            return derivative * stencil.valid[:, :, :, None].to(derivative.dtype)
        else:
            # Cached tensors are [B,H,N,Dh]; gather on their sequence axis.
            q_by_token = source_q.movedim(1, 2)
            k_by_token = source_k.movedim(1, 2)
            q_b = _gather_sparse_sequence(q_by_token, stencil.index_b)
            k_a = _gather_sparse_sequence(k_by_token, stencil.index_a)
            product = q_b * k_a
            if self.carrier_mode == "qk_logit":
                edge = self.qk_logit_proj(
                    product.sum(dim=-1) * (self.head_dim ** -0.5)
                )
            else:
                edge = self.qk_hadamard_proj(product.flatten(-2))
        edge = self.edge_norm(edge)
        return edge * stencil.valid[:, :, :, None].to(edge.dtype)

    def forward(
        self, target_state: torch.Tensor, target_times: torch.Tensor,
        target_valid: torch.Tensor, source_state: torch.Tensor,
        source_q: torch.Tensor, source_k: torch.Tensor,
        source_times: torch.Tensor, source_valid: torch.Tensor,
    ) -> torch.Tensor:
        stencil = self.selector(
            source_times, target_times, source_valid, target_valid
        )
        edge = self._carrier(source_state, source_q, source_k, stencil)
        query = self._split(self.query_proj(self.query_norm(target_state)))
        key = self._split(self.key_proj(edge))
        value = self._split(self.value_proj(edge))
        query, key = self._time_geometry_rope(
            query, key, target_times, stencil
        )
        logits = torch.einsum("bhqd,bhqkd->bhqk", query, key) * self.scale
        if self.time_geometry == "mlp":
            relative_geometry = torch.stack(
                (
                    stencil.center - target_times[:, :, None],
                    stencil.half_span,
                ),
                dim=-1,
            ).to(edge.dtype)
            time_bias = self.time_bias_mlp(relative_geometry).movedim(-1, 1)
            logits = logits + time_bias.to(logits.dtype)
        allowed = (
            stencil.valid
            & (stencil.availability <= target_times[:, :, None] + 1.0e-7)
            & target_valid[:, :, None]
        )
        masked = logits.masked_fill(
            ~allowed[:, None], torch.finfo(logits.dtype).min
        )
        weights = torch.softmax(masked, dim=-1)
        weights = weights * allowed[:, None].to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        attention_weights = weights
        update = torch.einsum(
            "bhqk,bhqkd->bhqd", self.dropout(attention_weights), value
        )
        update = update.movedim(1, 2).flatten(-2)
        update = self.output_proj(update)
        has_edge = allowed.any(dim=-1)
        update = update * (target_valid & has_edge)[:, :, None].to(update.dtype)
        gate = self.effective_gate().to(update.dtype)
        gated_update = gate * update
        with torch.no_grad():
            self.last_edge_update_rms = update.detach().float().square().mean().sqrt()
            self.last_gated_update_rms = (
                gated_update.detach().float().square().mean().sqrt()
            )
            self.last_valid_edge_fraction = allowed.detach().float().mean()
            valid_queries = allowed.any(dim=-1)
            entropy = -(
                attention_weights.detach().float().clamp_min(1.0e-12).log()
                * attention_weights.detach().float()
            ).sum(dim=-1).mean(dim=1)
            self.last_attention_entropy = (
                entropy[valid_queries].mean()
                if valid_queries.any()
                else torch.zeros((), device=entropy.device)
            )
            self.last_effective_gate = gate.detach().float()
        return gated_update


# All possible adjacent-order routes are instantiated in every model.  The
# conservative default excludes angular-rate -> linear-acceleration edges;
# those remain available as explicit ablations without changing state keys.
CROSS_ORDER_POTENTIAL_ROUTES = {
    "imu_first": ("pose_state",),
    "imu_second": ("imu_first", "pose_first"),
    "pose_state": (),
    "pose_first": ("pose_state",),
    "pose_second": ("imu_first", "pose_first"),
}
CROSS_ORDER_DEFAULT_ROUTES = {
    "imu_first": ("pose_state",),
    "imu_second": ("pose_first",),
    "pose_state": (),
    "pose_first": ("pose_state",),
    "pose_second": ("pose_first",),
}


class CrossOrderCTRoPEBlock(nn.Module):
    """Sum the enabled sparse routes entering one target tower."""

    def __init__(
        self, target_name: str, d_model: int, heads: int, dropout: float,
        carrier_mode: str, time_geometry: str,
        endpoint_offsets_seconds: tuple[tuple[float, float], ...],
        min_period_seconds: float, max_period_seconds: float,
        gate_init: float, gate_scale: float,
        pair_selector: str = "fixed_stencil", landmark_count: int = 6,
        source_scope: str = "target_only",
    ):
        super().__init__()
        self.target_name = target_name
        self.routes = nn.ModuleDict({
            source: CrossOrderCTRoPERoute(
                d_model, heads, dropout, carrier_mode, time_geometry,
                endpoint_offsets_seconds,
                min_period_seconds, max_period_seconds, gate_init, gate_scale,
                pair_selector, landmark_count,
                source_scope,
            )
            for source in CROSS_ORDER_POTENTIAL_ROUTES[target_name]
        })

    def forward(
        self, target_state: torch.Tensor, target_times: torch.Tensor,
        target_valid: torch.Tensor, enabled_sources: tuple[str, ...],
        source_states: dict[str, torch.Tensor],
        source_q: dict[str, torch.Tensor], source_k: dict[str, torch.Tensor],
        source_times: dict[str, torch.Tensor],
        source_valid: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        result = torch.zeros_like(target_state)
        for source in enabled_sources:
            result = result + self.routes[source](
                target_state, target_times, target_valid,
                source_states[source], source_q[source], source_k[source],
                source_times[source], source_valid[source],
            )
        return result


class GenerationLayer(nn.Module):
    def __init__(
        self, d_model: int, heads: int, ffn: int, dropout: float,
        cross_stream_operator: str = "qkv",
        integral_sources: tuple[str, ...] = (),
        source_dt: dict[str, float] | None = None,
        integral_gate_init: float = 1.0e-3,
        integral_gate_type: str = "scalar_shared",
        integral_post_norm: str = "none",
        integral_gate_scale: float = 0.1,
        integral_gate_parameterization: str = "scaled_tanh",
        collect_branch_telemetry: bool = False,
        use_continuous_time_rope: bool = False,
        time_unit_seconds: float = 0.01,
        use_direct_integral: bool | None = None,
        target_seconds: float = 2.0,
        normalize_integral_dt: bool = False,
        rope_options: dict[str, Any] | None = None,
        use_ordinary_cross_qkv: bool | None = None,
    ):
        super().__init__()
        if cross_stream_operator not in {
            "qkv", "integral", "directed_dt_integral", "hybrid_directed_dt_integral",
            "gated_dt_integral_kv",
        }:
            raise ValueError(f"Unknown cross_stream_operator: {cross_stream_operator}")
        self.cross_stream_operator = cross_stream_operator
        self.collect_branch_telemetry = bool(collect_branch_telemetry)
        self.use_direct_integral = (
            cross_stream_operator in {"directed_dt_integral", "hybrid_directed_dt_integral"}
            if use_direct_integral is None else bool(use_direct_integral)
        )
        self.use_ordinary_cross_qkv = (
            cross_stream_operator in {
                "qkv", "hybrid_directed_dt_integral", "gated_dt_integral_kv",
            }
            if use_ordinary_cross_qkv is None else bool(use_ordinary_cross_qkv)
        )
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attn = ContinuousTimeAttention(
            d_model, heads, dropout, use_continuous_time_rope, time_unit_seconds,
            **(rope_options or {}),
        )
        self.context_q = nn.LayerNorm(d_model)
        self.context_kv = nn.LayerNorm(d_model)
        self.context_attn = ContinuousTimeAttention(
            d_model, heads, dropout, use_continuous_time_rope, time_unit_seconds,
            **(rope_options or {}),
        )
        self.cross_q = nn.LayerNorm(d_model)
        self.cross_kv = nn.LayerNorm(d_model)
        self.kv_integral = None
        if cross_stream_operator in {
            "qkv", "hybrid_directed_dt_integral", "gated_dt_integral_kv",
        }:
            self.cross_attn = ContinuousTimeAttention(
                d_model, heads, dropout, use_continuous_time_rope, time_unit_seconds,
                **(rope_options or {}),
            )
            self.integral = None
            self.time_integral = (
                DirectedTimeIntegralOperator(
                    d_model, dropout, integral_sources, source_dt or {}, integral_gate_init,
                    integral_gate_type, integral_post_norm, integral_gate_scale,
                    integral_gate_parameterization, target_seconds, normalize_integral_dt,
                )
                if cross_stream_operator == "hybrid_directed_dt_integral" and integral_sources else None
            )
            self.kv_integral = (
                GatedTimeIntegralKVInput(
                    integral_sources, source_dt or {}, integral_gate_init, integral_gate_scale,
                )
                if cross_stream_operator == "gated_dt_integral_kv" and integral_sources else None
            )
        elif cross_stream_operator == "integral":
            self.cross_attn = None
            self.integral = CausalIntegralOperator(d_model, dropout)
            self.time_integral = None
        else:
            self.cross_attn = None
            self.integral = None
            self.time_integral = (
                DirectedTimeIntegralOperator(
                    d_model, dropout, integral_sources, source_dt or {}, integral_gate_init,
                    integral_gate_type, integral_post_norm, integral_gate_scale,
                    integral_gate_parameterization, target_seconds, normalize_integral_dt,
                )
                if integral_sources else None
            )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d_model))
        # Detached diagnostics only; these values never participate in forward
        # computation and are read by the training logger.
        self.last_cross_update_rms: torch.Tensor | None = None
        self.last_integral_update_rms: torch.Tensor | None = None

    def prepare_self_context(
        self, value: torch.Tensor, context: torch.Tensor,
        query_time: torch.Tensor | None = None,
        query_valid: torch.Tensor | None = None,
        context_time: torch.Tensor | None = None,
        context_valid: torch.Tensor | None = None,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run same-tower stages and expose their exact projected self Q/K."""
        normalized = self.self_norm(value)
        self_result = self.self_attn(
            normalized, normalized, normalized,
            query_time, query_time, query_valid, query_valid, causal=True,
            rope_log_scale=rope_log_scale, rope_phase_gate=rope_phase_gate,
            return_qk=True,
        )
        update, self_q, self_k = self_result
        value = value + update
        update = self.context_attn(
            self.context_q(value), self.context_kv(context), self.context_kv(context),
            query_time, context_time, query_valid, context_valid, causal=True,
            rope_log_scale=rope_log_scale, rope_phase_gate=rope_phase_gate,
        )
        value = value + update
        return value, self_q, self_k

    def finish_cross_ffn(
        self, value: torch.Tensor, others: dict[str, torch.Tensor],
        query_time: torch.Tensor | None = None,
        other_times: dict[str, torch.Tensor] | None = None,
        query_valid: torch.Tensor | None = None,
        other_valid: dict[str, torch.Tensor] | None = None,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
        cross_order_update: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run ordinary cross-stream paths, optional sparse bridge, and FFN."""
        if others:
            normalized_others = {name: self.cross_kv(item) for name, item in others.items()}
            if self.cross_attn is not None and self.use_ordinary_cross_qkv:
                attention_sources = normalized_others
                if self.kv_integral is not None:
                    if other_times is None:
                        raise ValueError("gated_dt_integral_kv requires physical source times")
                    attention_sources = self.kv_integral(normalized_others, other_times)
                source = torch.cat(list(attention_sources.values()), dim=1)
                source_times = (
                    torch.cat([other_times[name] for name in attention_sources], dim=1)
                    if other_times is not None else None
                )
                source_valid = (
                    torch.cat([other_valid[name] for name in attention_sources], dim=1)
                    if other_valid is not None else None
                )
                update = self.cross_attn(
                    self.cross_q(value), source, source, query_time, source_times,
                    query_valid, source_valid, causal=True,
                    rope_log_scale=rope_log_scale,
                    rope_phase_gate=rope_phase_gate,
                )
                if self.collect_branch_telemetry:
                    self.last_cross_update_rms = (
                        update.detach().float().square().mean().sqrt()
                    )
                value = value + update
            if self.integral is not None:
                value = value + self.integral(value.shape[1], list(normalized_others.values()))
            if self.time_integral is not None and self.use_direct_integral:
                if query_time is None or other_times is None:
                    raise ValueError("directed_dt_integral requires physical target times")
                selected = {name: normalized_others[name] for name in self.time_integral.source_names}
                integral_update = self.time_integral(
                    query_time, selected, other_times, query_valid, other_valid
                )
                if self.collect_branch_telemetry:
                    self.last_integral_update_rms = (
                        integral_update.detach().float().square().mean().sqrt()
                    )
                value = value + integral_update
        if cross_order_update is not None:
            value = value + cross_order_update
        result = value + self.ffn(self.ffn_norm(value))
        if query_valid is not None:
            result = result * query_valid[:, :, None].to(result.dtype)
        return result

    def forward(
        self, value: torch.Tensor, context: torch.Tensor, others: dict[str, torch.Tensor],
        query_time: torch.Tensor | None = None,
        other_times: dict[str, torch.Tensor] | None = None,
        query_valid: torch.Tensor | None = None,
        context_time: torch.Tensor | None = None,
        context_valid: torch.Tensor | None = None,
        other_valid: dict[str, torch.Tensor] | None = None,
        rope_log_scale: torch.Tensor | None = None,
        rope_phase_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value, _, _ = self.prepare_self_context(
            value, context, query_time, query_valid, context_time, context_valid,
            rope_log_scale, rope_phase_gate,
        )
        return self.finish_cross_ffn(
            value, others, query_time, other_times, query_valid, other_valid,
            rope_log_scale, rope_phase_gate,
        )


class IMUPoseMoT(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model = config["model"]
        data = config["data"]
        d_model = int(model["d_model"])
        blocks = int(model["num_blocks"])
        heads = int(model["num_heads"])
        ffn = int(model["ffn_dim"])
        dropout = float(model["dropout"])
        self.cross_stream_operator = str(model.get("cross_stream_operator", "qkv"))
        self.integral_gate_type = str(model.get("integral_gate_type", "scalar_shared"))
        self.integral_post_norm = str(model.get("integral_post_norm", "none"))
        self.integral_gate_scale = float(model.get("integral_gate_scale", 0.1))
        self.integral_gate_parameterization = str(
            model.get("integral_gate_parameterization", "scaled_tanh")
        )
        self.collect_branch_telemetry = bool(model.get("collect_branch_telemetry", False))
        self.use_continuous_time_rope = bool(model.get("use_continuous_time_rope", False))
        self.continuous_time_rope_use_index = bool(
            model.get("continuous_time_rope_use_index", False)
        )
        self.continuous_time_rope_learned_scale = bool(
            model.get("continuous_time_rope_learned_scale", False)
        )
        self.continuous_time_rope_phase_gate = bool(
            model.get("continuous_time_rope_phase_gate", False)
        )
        self.ct_rope_log_scale = nn.Parameter(torch.zeros(()))
        self.ct_rope_phase_gate = nn.Parameter(torch.zeros(()))
        rope_options = {
            "rope_phase_precision": str(
                model.get("continuous_time_rope_phase_precision", "input")
            ),
            "rope_frequency_mode": str(
                model.get("continuous_time_rope_frequency_mode", "legacy")
            ),
            "rope_base": float(model.get("continuous_time_rope_base", 10000.0)),
            "rope_min_period_seconds": float(
                model.get("continuous_time_rope_min_period_seconds", 0.1)
            ),
            "rope_max_period_seconds": float(
                model.get("continuous_time_rope_max_period_seconds", 8.0)
            ),
            "rope_use_learned_scale": self.continuous_time_rope_learned_scale,
            "rope_use_phase_gate": self.continuous_time_rope_phase_gate,
        }
        self.use_relative_time_features = bool(
            model.get("use_relative_time_features", False)
        )
        if self.use_continuous_time_rope and self.use_relative_time_features:
            raise ValueError(
                "continuous-time RoPE and relative-time features are mutually exclusive"
            )
        self.relative_time_feature_scale = float(
            model.get("relative_time_feature_scale", 0.1)
        )
        self.relative_time_window_seconds = float(
            data["context_seconds"]
        ) + float(data["target_seconds"])
        self.use_direct_integral = bool(
            model.get(
                "use_direct_integral",
                self.cross_stream_operator in {
                    "directed_dt_integral", "hybrid_directed_dt_integral",
                },
            )
        )
        self.use_ordinary_cross_qkv = bool(model.get(
            "use_ordinary_cross_qkv",
            self.cross_stream_operator in {
                "qkv", "hybrid_directed_dt_integral", "gated_dt_integral_kv",
            },
        ))
        self.use_continuous_tower_flow = bool(
            model.get("use_continuous_tower_flow", False)
        )
        self.time_unit_seconds = float(model.get("time_unit_seconds", 0.01))
        self.use_cross_order_ct_rope = bool(
            model.get("use_cross_order_ct_rope", False)
        )
        self.cross_order_carrier = str(
            model.get("cross_order_carrier", "qk_logit")
        )
        if self.cross_order_carrier not in CrossOrderCTRoPERoute.carrier_modes:
            raise ValueError(
                f"Unknown cross-order carrier: {self.cross_order_carrier}"
            )
        self.cross_order_time_geometry = str(
            model.get("cross_order_time_geometry", "center_span")
        )
        if self.cross_order_time_geometry not in CrossOrderCTRoPERoute.time_geometries:
            raise ValueError(
                f"Unknown cross-order time geometry: "
                f"{self.cross_order_time_geometry}"
            )
        self.cross_order_pair_selector = str(
            model.get("cross_order_pair_selector", "fixed_stencil")
        )
        if self.cross_order_pair_selector not in CrossOrderCTRoPERoute.pair_selectors:
            raise ValueError(
                f"Unknown cross-order pair selector: {self.cross_order_pair_selector}"
            )
        self.cross_order_landmark_count = int(
            model.get("cross_order_landmark_count", 6)
        )
        if self.cross_order_landmark_count < 2:
            raise ValueError("cross_order_landmark_count must be at least two")
        self.cross_order_pair_count = (
            SparseCausalStencilSelector.edge_count
            if self.cross_order_pair_selector == "fixed_stencil"
            else self.cross_order_landmark_count
            * (self.cross_order_landmark_count - 1) // 2
        )
        self.cross_order_source_scope = str(
            model.get("cross_order_source_scope", "target_only")
        )
        if self.cross_order_source_scope not in {"target_only", "context_target"}:
            raise ValueError(
                "cross_order_source_scope must be target_only or context_target"
            )
        raw_offsets = tuple(
            tuple(float(value) for value in pair)
            for pair in model.get(
                "cross_order_stencil_offsets_seconds",
                (
                    (0.02, 0.0), (0.04, 0.02),
                    (0.08, 0.0), (0.12, 0.04),
                    (0.32, 0.0), (0.40, 0.08),
                ),
            )
        )
        if (
            len(raw_offsets) != SparseCausalStencilSelector.edge_count
            or any(
                len(pair) != 2 or pair[0] <= pair[1] or pair[1] < 0.0
                for pair in raw_offsets
            )
        ):
            raise ValueError(
                "cross_order_stencil_offsets_seconds requires six [a,b] pairs "
                "with a > b >= 0"
            )
        self.cross_order_stencil_offsets_seconds = raw_offsets
        self.cross_order_edge_dropout = float(
            model.get("cross_order_edge_dropout", 0.0)
        )
        if not 0.0 <= self.cross_order_edge_dropout < 1.0:
            raise ValueError("cross_order_edge_dropout must be in [0,1)")
        self.cross_order_min_period_seconds = float(model.get(
            "cross_order_ct_rope_min_period_seconds",
            model.get("continuous_time_rope_min_period_seconds", 0.1),
        ))
        self.cross_order_max_period_seconds = float(model.get(
            "cross_order_ct_rope_max_period_seconds",
            model.get("continuous_time_rope_max_period_seconds", 8.0),
        ))
        self.cross_order_route_gate_init = float(
            model.get("cross_order_route_gate_init", 0.0)
        )
        self.cross_order_route_gate_scale = float(
            model.get("cross_order_route_gate_scale", 1.0)
        )
        configured_cross_order_routes = model.get(
            "cross_order_routes", CROSS_ORDER_DEFAULT_ROUTES
        )
        unknown_targets = set(configured_cross_order_routes) - set(STREAMS)
        if unknown_targets:
            raise ValueError(
                f"Unknown cross-order route targets: {sorted(unknown_targets)}"
            )
        self.cross_order_routes = {
            target: tuple(configured_cross_order_routes.get(target, ()))
            for target in STREAMS
        }
        for target, sources in self.cross_order_routes.items():
            invalid_sources = set(sources) - set(CROSS_ORDER_POTENTIAL_ROUTES[target])
            if invalid_sources:
                raise ValueError(
                    f"Invalid non-adjacent cross-order routes for {target}: "
                    f"{sorted(invalid_sources)}"
                )
        default_routes = {
            "pose_first": ("imu_second", "pose_second"),
            "pose_state": ("imu_first", "pose_first"),
        }
        configured_routes = model.get("integral_routes", default_routes)
        self.integral_routes = {
            target: tuple(configured_routes.get(target, ())) for target in STREAMS
        }
        self.rates = {
            name: int(data["imu_rate_hz"] if name in IMU_STREAMS else data["pose_rate_hz"])
            for name in STREAMS
        }
        source_dt = {name: 1.0 / rate for name, rate in self.rates.items()}
        self.lengths = {
            name: round(float(data["target_seconds"]) * int(data["imu_rate_hz"] if name in IMU_STREAMS else data["pose_rate_hz"]))
            for name in STREAMS
        }
        self.context_lengths = {
            name: round(float(data["context_seconds"]) * int(data["imu_rate_hz"] if name in IMU_STREAMS else data["pose_rate_hz"]))
            for name in STREAMS
        }
        maximum = int(model.get(
            "maximum_tokens_per_stream",
            max(max(self.lengths.values()), max(self.context_lengths.values())) * 2,
        ))
        self.input = nn.ModuleDict({name: nn.Linear(STREAM_DIMS[name], d_model) for name in STREAMS})
        self.output = nn.ModuleDict({name: nn.Linear(d_model, STREAM_DIMS[name]) for name in STREAMS})
        self.position = nn.ModuleDict({name: nn.Embedding(maximum, d_model) for name in STREAMS})
        self.modality = nn.ParameterDict({name: nn.Parameter(torch.randn(d_model) * 0.02) for name in STREAMS})
        self.sigma = SigmaEmbedding(d_model)
        self.tower_flow = nn.ModuleDict({
            name: EventConditionedTowerFlow(d_model, self.time_unit_seconds)
            for name in STREAMS
        })
        self.context_layers = nn.ModuleDict(
            {
                name: nn.ModuleList([
                    ContextLayer(
                        d_model, heads, ffn, dropout, self.use_continuous_time_rope,
                        self.time_unit_seconds, rope_options,
                    )
                    for _ in range(blocks)
                ])
                for name in STREAMS
            }
        )
        self.generation_layers = nn.ModuleDict(
            {
                name: nn.ModuleList([
                    GenerationLayer(
                        d_model, heads, ffn, dropout, self.cross_stream_operator,
                        self.integral_routes[name], source_dt,
                        float(model.get("integral_gate_init", 1.0e-3)),
                        self.integral_gate_type, self.integral_post_norm,
                        self.integral_gate_scale, self.integral_gate_parameterization,
                        self.collect_branch_telemetry,
                        self.use_continuous_time_rope, self.time_unit_seconds,
                        self.use_direct_integral, float(data["target_seconds"]),
                        bool(model.get("normalize_integral_dt", False)),
                        rope_options,
                        self.use_ordinary_cross_qkv,
                    )
                    for _ in range(blocks)
                ])
                for name in STREAMS
            }
        )
        # Construct after every pre-existing module so enabling this branch
        # cannot perturb the initialization of the original model path.
        self.cross_order_bridges = nn.ModuleDict({
            name: nn.ModuleList([
                CrossOrderCTRoPEBlock(
                    name, d_model, heads, self.cross_order_edge_dropout,
                    self.cross_order_carrier,
                    self.cross_order_time_geometry,
                    self.cross_order_stencil_offsets_seconds,
                    self.cross_order_min_period_seconds,
                    self.cross_order_max_period_seconds,
                    self.cross_order_route_gate_init,
                    self.cross_order_route_gate_scale,
                    self.cross_order_pair_selector,
                    self.cross_order_landmark_count,
                    self.cross_order_source_scope,
                )
                for _ in range(blocks)
            ])
            for name in STREAMS
        })
        self.num_blocks = blocks

    def _embed(
        self, name: str, value: torch.Tensor, times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = torch.arange(value.shape[1], device=value.device)
        if value.shape[1] > self.position[name].num_embeddings:
            raise ValueError(
                f"{name} has {value.shape[1]} tokens, exceeding configured "
                f"maximum {self.position[name].num_embeddings}"
            )
        if self.use_relative_time_features:
            if times is None:
                raise ValueError("relative-time features require physical timestamps")
            positional = _relative_time_features(
                times, self.input[name].out_features,
                self.relative_time_window_seconds,
                scale=self.relative_time_feature_scale,
            ).to(value.dtype)
        elif (
            self.use_continuous_time_rope
            and not self.continuous_time_rope_use_index
        ):
            positional = 0.0
        else:
            positional = self.position[name](positions)[None]
        return self.input[name](value) + positional + self.modality[name][None, None]

    def encode_context(
        self, context: dict[str, torch.Tensor],
        context_times: dict[str, torch.Tensor] | None = None,
        context_masks: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        if context_times is None:
            context_times = {
                name: (
                    torch.arange(
                        context[name].shape[1], device=context[name].device,
                        dtype=torch.float32,
                    ) / self.rates[name] - float(context[name].shape[1]) / self.rates[name]
                )[None].expand(context[name].shape[0], -1)
                for name in STREAMS
            }
        if context_masks is None:
            context_masks = {
                name: torch.ones(
                    context[name].shape[:2], dtype=torch.bool, device=context[name].device
                )
                for name in STREAMS
            }
        hidden = {
            name: self._embed(name, context[name], context_times[name])
            for name in STREAMS
        }
        if self.use_continuous_tower_flow:
            hidden = {
                name: self.tower_flow[name](
                    hidden[name], context_times[name], context_masks[name]
                )
                for name in STREAMS
            }
        layers = {name: [] for name in STREAMS}
        for block in range(self.num_blocks):
            for name in STREAMS:
                hidden[name] = self.context_layers[name][block](
                    hidden[name], context_times[name], context_masks[name],
                    self.ct_rope_log_scale, self.ct_rope_phase_gate,
                )
                layers[name].append(hidden[name])
        return layers

    def forward(
        self, noisy_target: dict[str, torch.Tensor], sigma: torch.Tensor,
        clean_context: dict[str, torch.Tensor] | None = None,
        context_cache: dict[str, list[torch.Tensor]] | None = None,
        target_times: dict[str, torch.Tensor] | None = None,
        context_times: dict[str, torch.Tensor] | None = None,
        target_masks: dict[str, torch.Tensor] | None = None,
        context_masks: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if context_cache is None:
            if clean_context is None:
                raise ValueError("clean_context or context_cache is required")
            context_cache = self.encode_context(
                clean_context, context_times=context_times, context_masks=context_masks
            )
        sigma_embedding = self.sigma(sigma)
        if target_times is None:
            target_times = {
                name: (
                    torch.arange(
                        noisy_target[name].shape[1],
                        device=noisy_target[name].device,
                        dtype=torch.float32,
                    )
                    / self.rates[name]
                )[None].expand(noisy_target[name].shape[0], -1)
                for name in STREAMS
            }
        if target_masks is None:
            target_masks = {
                name: torch.ones(
                    noisy_target[name].shape[:2],
                    dtype=torch.bool, device=noisy_target[name].device,
                )
                for name in STREAMS
            }
        if context_masks is None:
            context_masks = {
                name: torch.ones(
                    context_cache[name][0].shape[:2],
                    dtype=torch.bool, device=context_cache[name][0].device,
                )
                for name in STREAMS
            }
        if context_times is None:
            context_times = {
                name: (
                    torch.arange(
                        context_cache[name][0].shape[1],
                        device=context_cache[name][0].device,
                        dtype=torch.float32,
                    ) / self.rates[name]
                    - float(context_cache[name][0].shape[1]) / self.rates[name]
                )[None].expand(context_cache[name][0].shape[0], -1)
                for name in STREAMS
            }
        hidden = {
            name: self._embed(name, noisy_target[name], target_times[name])
            + sigma_embedding[:, None].to(noisy_target[name].dtype)
            for name in STREAMS
        }
        if self.use_continuous_tower_flow:
            hidden = {
                name: self.tower_flow[name](
                    hidden[name], target_times[name], target_masks[name]
                )
                for name in STREAMS
            }
        for block in range(self.num_blocks):
            previous = hidden
            # Stage A is parallel in semantics: every tower completes its own
            # same-order/context update and exposes exact self-attention Q/K.
            staged: dict[str, torch.Tensor] = {}
            self_q: dict[str, torch.Tensor] = {}
            self_k: dict[str, torch.Tensor] = {}
            for name in STREAMS:
                staged[name], self_q[name], self_k[name] = (
                    self.generation_layers[name][block].prepare_self_context(
                        previous[name], context_cache[name][block],
                        target_times[name], target_masks[name],
                        context_times[name], context_masks[name],
                        self.ct_rope_log_scale, self.ct_rope_phase_gate,
                    )
                )

            cross_order_source_states = staged
            cross_order_source_q = self_q
            cross_order_source_k = self_k
            cross_order_source_times = target_times
            cross_order_source_valid = target_masks
            if (
                self.use_cross_order_ct_rope
                and self.cross_order_source_scope == "context_target"
            ):
                cross_order_source_states = {
                    source: torch.cat(
                        (context_cache[source][block], staged[source]), dim=1
                    )
                    for source in STREAMS
                }
                cross_order_source_times = {
                    source: torch.cat(
                        (context_times[source], target_times[source]), dim=1
                    )
                    for source in STREAMS
                }
                cross_order_source_valid = {
                    source: torch.cat(
                        (context_masks[source], target_masks[source]), dim=1
                    )
                    for source in STREAMS
                }
                # The pair carrier consumes the encoded context states
                # directly.  Same-order Q/K are only cached for target tokens;
                # context slots are explicitly zero-filled so all carrier
                # supernet branches retain a common tensor/state_dict shape.
                cross_order_source_q = {}
                cross_order_source_k = {}
                for source in STREAMS:
                    context_length = context_cache[source][block].shape[1]
                    q_padding = self_q[source].new_zeros(
                        self_q[source].shape[0], self_q[source].shape[1],
                        context_length, self_q[source].shape[-1],
                    )
                    k_padding = self_k[source].new_zeros(
                        self_k[source].shape[0], self_k[source].shape[1],
                        context_length, self_k[source].shape[-1],
                    )
                    cross_order_source_q[source] = torch.cat(
                        (q_padding, self_q[source]), dim=2
                    )
                    cross_order_source_k[source] = torch.cat(
                        (k_padding, self_k[source]), dim=2
                    )

            # Stage B keeps the original cross-stream source snapshots
            # (`previous`) and adds the sparse adjacent-order bridge before FFN.
            hidden = {}
            for name in STREAMS:
                cross_order_update = None
                if self.use_cross_order_ct_rope and self.cross_order_routes[name]:
                    cross_order_update = self.cross_order_bridges[name][block](
                        staged[name], target_times[name], target_masks[name],
                        self.cross_order_routes[name], cross_order_source_states,
                        cross_order_source_q, cross_order_source_k,
                        cross_order_source_times, cross_order_source_valid,
                    )
                hidden[name] = self.generation_layers[name][block].finish_cross_ffn(
                    staged[name],
                    {other: previous[other] for other in STREAMS if other != name},
                    target_times[name],
                    {other: target_times[other] for other in STREAMS if other != name},
                    target_masks[name],
                    {other: target_masks[other] for other in STREAMS if other != name},
                    self.ct_rope_log_scale, self.ct_rope_phase_gate,
                    cross_order_update,
                )
        return {
            name: self.output[name](hidden[name])
            * target_masks[name][:, :, None].to(hidden[name].dtype)
            for name in STREAMS
        }
