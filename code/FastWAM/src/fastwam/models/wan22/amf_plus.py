"""Carrier-projected aligned differential attention for FastWAMJoint.

AMF-plus reuses the VideoDiT Q/K/V tensors that the current MoT layer has
already projected and rotated.  For every strict late-to-early latent-frame
pair it computes the ordinary head-wise VideoDiT attention operation

    aligned_early = softmax(Q_late K_early^T / sqrt(d)) V_early

For the compute-matched WC paper arm, ``source_mode=\"late_self\"`` keeps the
same nominal strict-pair layout and every downstream operation, but gathers
K/V from the late endpoint itself.  This removes cross-frame carrier content
without changing the number or shape of either attention stage.

The Table-4 direction arms use the same strict pairs (0,1), (1,2), (0,2):

* forward: Q_late retrieves K/V_early and uses (+span, late-anchor);
* reverse: Q_early retrieves K/V_late and uses (-span, early-anchor);
* bidirectional: builds both banks with shared Pair K/V projections, then
  exposes them to two independent action softmaxes and two independent gates.

The three legal ratio-4 frame blocks are packed into one SDPA call.  A fused
carrier projection produces dedicated Pair K/V, initialized from the matching
VideoDiT Joint K/V projections.  Pair K receives factorized
span/anchor/spatial del-RoPE while Pair V remains unrotated.  Action reuses its
existing projected query and output projection.  A zero-initialized per-head
gate still makes construction exactly equivalent to the released Joint model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_video_dit import RMSNorm


@dataclass(frozen=True)
class AMFPlusBank:
    """Compact aligned-difference Pair bank produced by one MoT layer."""

    carrier: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    action_mask: torch.Tensor
    endpoints: torch.Tensor
    early_frames: torch.Tensor
    query_frames: torch.Tensor
    source_frames: torch.Tensor
    lags: torch.Tensor
    pair_spans: torch.Tensor
    anchor_times: torch.Tensor
    late_indices: torch.Tensor
    query_indices: torch.Tensor
    direction: str


class AMFPlusLayer(nn.Module):
    """One carrier-projected AMF-plus layer."""

    def __init__(
        self,
        *,
        attn_dim: int,
        num_heads: int,
        lags: Iterable[int] = (1, 2),
        max_position: int = 1024,
        source_mode: str = "early",
        direction: str = "forward",
    ) -> None:
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.num_heads = int(num_heads)
        self.lags = tuple(dict.fromkeys(int(lag) for lag in lags))
        self.max_position = int(max_position)
        self.source_mode = str(source_mode).strip().lower()
        self.direction = str(direction).strip().lower()

        if self.attn_dim <= 0 or self.attn_dim % self.num_heads:
            raise ValueError("`attn_dim` must be positive and divisible by `num_heads`.")
        if not self.lags or any(lag <= 0 for lag in self.lags):
            raise ValueError("AMF-plus lags must be non-empty positive integers.")
        if self.max_position <= 0:
            raise ValueError("`max_position` must be positive.")
        if self.source_mode not in {"early", "late_self"}:
            raise ValueError(
                "AMF-plus source_mode must be 'early' or 'late_self', got "
                f"{self.source_mode!r}."
            )
        if self.direction not in {"forward", "reverse", "bidirectional"}:
            raise ValueError(
                "AMF-plus direction must be forward, reverse, or bidirectional, "
                f"got {self.direction!r}."
            )
        if self.direction != "forward" and self.source_mode != "early":
            raise ValueError(
                "Reverse/bidirectional direction arms require source_mode='early'; "
                "late_self is the separate same-frame control."
            )

        self.head_dim = self.attn_dim // self.num_heads
        self.y_dim = self.x_dim = 2 * (self.head_dim // 6)
        self.time_dim = self.head_dim - self.y_dim - self.x_dim
        if self.time_dim % 4:
            raise ValueError(
                "Wan temporal RoPE channels must split into two even axes; "
                f"got head_dim={self.head_dim}, time_dim={self.time_dim}."
            )
        self.span_dim = self.anchor_dim = self.time_dim // 2

        # One fused GEMM implements two logically independent projections:
        # rows [0:D] are Pair K and rows [D:2D] are Pair V.  Parameters are
        # allocated without random initialization because MoT immediately
        # copies the corresponding pretrained VideoDiT Joint K/V weights.
        self.pair_kv_weight = nn.Parameter(
            torch.empty(2 * self.attn_dim, self.attn_dim)
        )
        self.pair_kv_bias = nn.Parameter(torch.empty(2 * self.attn_dim))
        self.pair_norm_k = RMSNorm(self.attn_dim, eps=1e-6)

        self.register_buffer(
            "_span_inverse_frequency",
            torch.pow(
                10000.0,
                -torch.arange(0, self.span_dim, 2, dtype=torch.float32)
                / float(self.span_dim),
            ),
            persistent=False,
        )
        self.register_buffer(
            "_anchor_inverse_frequency",
            torch.pow(
                10000.0,
                -torch.arange(0, self.anchor_dim, 2, dtype=torch.float32)
                / float(self.anchor_dim),
            ),
            persistent=False,
        )

        # One scalar per attention head controls the residual. Pair K/V and
        # Pair K-Norm above are also trainable AMF-plus parameters. Zero gate
        # initialization preserves the official Joint forward exactly while
        # still giving the gate a non-zero first-step gradient.
        self.head_gate = nn.Parameter(torch.zeros(self.num_heads))
        if self.direction == "bidirectional":
            # Pair K/V and K-Norm remain shared.  This is the only parameter
            # increment over a one-bank direction arm: H scalars per layer.
            self.reverse_head_gate = nn.Parameter(torch.zeros(self.num_heads))
        self._latest_stats: dict[str, torch.Tensor] = {}
        self._latest_stats_by_direction: dict[str, dict[str, torch.Tensor]] = {}
        self._layout_cache_signature = None
        self._layout_cache = None
        self._temporal_frequency_cache: dict[tuple, torch.Tensor] = {}
        self._full_frequency_cache: dict[tuple, torch.Tensor] = {}
        self._action_position_cache: dict[tuple, torch.Tensor] = {}
        self._pair_spatial_cache_signature = None
        self._pair_spatial_cache = None

    @property
    def parameters_added(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @staticmethod
    def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
        """Return the mutation counter, or None for inference tensors."""

        try:
            return int(tensor._version)
        except RuntimeError:
            # Tensors created inside torch.inference_mode intentionally do not
            # track a version counter. Their geometry/frequency is immutable
            # for the lifetime of the synchronized denoising call.
            return None

    @torch.no_grad()
    def initialize_from_video_block(self, video_block) -> None:
        """Copy pretrained Joint K/V and K-Norm into the dedicated Pair path."""

        source = video_block.self_attn
        expected_weight = (self.attn_dim, self.attn_dim)
        expected_bias = (self.attn_dim,)
        for name, projection in (("k", source.k), ("v", source.v)):
            if tuple(projection.weight.shape) != expected_weight:
                raise ValueError(
                    f"Video {name.upper()} weight {tuple(projection.weight.shape)} "
                    f"does not match Pair projection {expected_weight}."
                )
            if projection.bias is None or tuple(projection.bias.shape) != expected_bias:
                raise ValueError(
                    f"Video {name.upper()} must provide bias shape {expected_bias}."
                )
        if tuple(source.norm_k.weight.shape) != expected_bias:
            raise ValueError("Video K RMSNorm is incompatible with Pair K RMSNorm.")

        self.pair_kv_weight[: self.attn_dim].copy_(source.k.weight)
        self.pair_kv_weight[self.attn_dim :].copy_(source.v.weight)
        self.pair_kv_bias[: self.attn_dim].copy_(source.k.bias)
        self.pair_kv_bias[self.attn_dim :].copy_(source.v.bias)
        self.pair_norm_k.weight.copy_(source.norm_k.weight)
        self.pair_norm_k.eps = float(source.norm_k.eps)

    def _factorized_rope(
        self,
        x: torch.Tensor,
        *,
        pair_span: torch.Tensor,
        anchor_time: torch.Tensor,
        spatial_freqs: torch.Tensor | None = None,
        cache_key: tuple | None = None,
    ) -> torch.Tensor:
        pair_span = pair_span.to(device=x.device, dtype=torch.long)
        anchor_time = anchor_time.to(device=x.device, dtype=torch.long)
        if pair_span.shape != anchor_time.shape:
            raise ValueError("`pair_span` and `anchor_time` must have identical shapes.")
        if pair_span.ndim == 1:
            pair_span = pair_span.unsqueeze(0).expand(x.shape[0], -1)
            anchor_time = anchor_time.unsqueeze(0).expand(x.shape[0], -1)
        if pair_span.shape != x.shape[:2]:
            raise ValueError(
                "AMF-plus positions must match [batch, sequence]: "
                f"positions={tuple(pair_span.shape)} x={tuple(x.shape)}."
            )

        frequency_signature = None
        temporal_frequency = None
        if cache_key is not None:
            frequency_signature = (
                *cache_key,
                x.device.type,
                x.device.index,
                tuple(pair_span.shape),
            )
            temporal_frequency = self._temporal_frequency_cache.get(
                frequency_signature
            )
        if temporal_frequency is None:
            span_angle = (
                pair_span.float().unsqueeze(-1)
                * self._span_inverse_frequency.to(device=x.device)
            )
            anchor_angle = (
                anchor_time.float().unsqueeze(-1)
                * self._anchor_inverse_frequency.to(device=x.device)
            )
            span_frequency = torch.polar(torch.ones_like(span_angle), span_angle)
            anchor_frequency = torch.polar(
                torch.ones_like(anchor_angle), anchor_angle
            )
            temporal_frequency = torch.cat(
                (span_frequency, anchor_frequency), dim=-1
            ).unsqueeze(2)
            if frequency_signature is not None:
                # Positions are frozen integer layout metadata.  Keeping their
                # complex factors does not retain an autograd graph.
                self._temporal_frequency_cache[frequency_signature] = (
                    temporal_frequency.detach()
                )

        # All three axes are ordinary pairwise complex rotations.  Geometry is
        # invariant across denoising steps, so cache the concatenated factor;
        # otherwise every layer/step launches an unnecessary ones/cat path.
        # Include the spatial tensor identity/version so independent callers
        # with the same shape but different frequencies cannot reuse stale
        # values.
        full_frequency_signature = None
        frequency = None
        if frequency_signature is not None:
            spatial_signature = (
                None
                if spatial_freqs is None
                else (
                    int(spatial_freqs.data_ptr()),
                    self._safe_tensor_version(spatial_freqs),
                )
            )
            full_frequency_signature = (
                *frequency_signature,
                "full",
                spatial_signature,
            )
            frequency = self._full_frequency_cache.get(full_frequency_signature)
        if frequency is None:
            spatial_complex_dim = (self.y_dim + self.x_dim) // 2
            if spatial_freqs is None:
                spatial_frequency = torch.ones(
                    (*pair_span.shape, spatial_complex_dim),
                    device=x.device,
                    dtype=torch.complex64,
                )
            else:
                if spatial_freqs.shape[:2] != pair_span.shape:
                    raise ValueError(
                        "Spatial RoPE rows must match AMF-plus positions: "
                        f"spatial={tuple(spatial_freqs.shape)} "
                        f"positions={tuple(pair_span.shape)}."
                    )
                spatial_frequency = spatial_freqs[
                    ..., 0, self.time_dim // 2 :
                ].to(device=x.device, dtype=torch.complex64)
            # The channel order is unchanged: span, anchor, y, x.
            frequency = torch.cat(
                (temporal_frequency, spatial_frequency.unsqueeze(2)), dim=-1
            )
            if full_frequency_signature is not None:
                self._full_frequency_cache[full_frequency_signature] = frequency.detach()
        heads = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
        heads_complex = torch.view_as_complex(
            heads.float().reshape(
                x.shape[0], x.shape[1], self.num_heads, self.head_dim // 2, 2
            )
        )
        rotated = torch.view_as_real(heads_complex * frequency).reshape_as(heads)
        return rotated.to(dtype=x.dtype).flatten(2)

    def action_query(self, action_query_pre_rope: torch.Tensor) -> torch.Tensor:
        if (
            action_query_pre_rope.ndim != 3
            or action_query_pre_rope.shape[-1] != self.attn_dim
        ):
            raise ValueError(
                "Action AMF-plus Q must be [B,A,Dattn], got "
                f"{tuple(action_query_pre_rope.shape)}."
            )
        if action_query_pre_rope.shape[1] >= self.max_position:
            raise ValueError(
                "Action AMF-plus positions exceed the RoPE cache: "
                f"sequence={action_query_pre_rope.shape[1]}, max={self.max_position}."
            )
        position_signature = (
            action_query_pre_rope.device.type,
            action_query_pre_rope.device.index,
            action_query_pre_rope.shape[1],
        )
        positions = self._action_position_cache.get(position_signature)
        if positions is None:
            positions = torch.arange(
                1,
                action_query_pre_rope.shape[1] + 1,
                device=action_query_pre_rope.device,
                dtype=torch.long,
            )
            self._action_position_cache[position_signature] = positions
        return self._factorized_rope(
            action_query_pre_rope,
            pair_span=torch.zeros_like(positions),
            anchor_time=positions,
            cache_key=("action", action_query_pre_rope.shape[1]),
        )

    def _pair_layout(
        self,
        *,
        num_frames: int,
        spatial: int,
        action_sequence: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor | int]:
        signature = (
            int(num_frames),
            int(spatial),
            int(action_sequence),
            device.type,
            device.index,
        )
        if self._layout_cache_signature == signature:
            assert self._layout_cache is not None
            return self._layout_cache

        endpoints: list[int] = []
        early_frames: list[int] = []
        for endpoint in range(1, num_frames):
            for lag in self.lags:
                if lag <= endpoint:
                    endpoints.append(endpoint)
                    early_frames.append(endpoint - lag)
        if not endpoints:
            raise ValueError("Configured AMF-plus lags produced no strict pairs.")

        endpoint_tensor = torch.tensor(endpoints, device=device, dtype=torch.long)
        early_frame_tensor = torch.tensor(
            early_frames, device=device, dtype=torch.long
        )
        lag_tensor = endpoint_tensor - early_frame_tensor
        spatial_index = torch.arange(spatial, device=device, dtype=torch.long)
        repeated_endpoints = endpoint_tensor[:, None].expand(-1, spatial).reshape(-1)
        repeated_early_frames = (
            early_frame_tensor[:, None].expand(-1, spatial).reshape(-1)
        )
        repeated_lags = lag_tensor[:, None].expand(-1, spatial).reshape(-1)
        actions_per_transition = action_sequence // (num_frames - 1)
        pair_span = repeated_lags * actions_per_transition
        anchor_time = repeated_endpoints * actions_per_transition
        max_pair_span = min(max(self.lags), num_frames - 1) * actions_per_transition
        max_anchor_time = (num_frames - 1) * actions_per_transition
        if max(max_pair_span, max_anchor_time) >= self.max_position:
            raise ValueError(
                "AMF-plus Pair positions exceed the RoPE cache: "
                f"span={max_pair_span}, anchor={max_anchor_time}, "
                f"max={self.max_position}."
            )
        candidates = len(endpoints) * spatial
        layout = {
            "endpoints": endpoint_tensor,
            "early_frames": early_frame_tensor,
            "endpoint_frame_indices": tuple(endpoints),
            "early_frame_indices": tuple(early_frames),
            "repeated_endpoints": repeated_endpoints,
            "repeated_early_frames": repeated_early_frames,
            "repeated_lags": repeated_lags,
            "pair_span": pair_span,
            "anchor_time": anchor_time,
            "spatial_index": spatial_index,
            "late_flat": (
                endpoint_tensor[:, None] * spatial + spatial_index[None, :]
            ).reshape(-1),
            "action_mask": torch.ones(
                action_sequence, candidates, device=device, dtype=torch.bool
            ),
            "num_blocks": len(endpoints),
        }
        self._layout_cache_signature = signature
        self._layout_cache = layout
        return layout

    @staticmethod
    def _gather_spatial_freqs(
        video_freqs: torch.Tensor,
        flat_indices: torch.Tensor,
        batch: int,
    ) -> torch.Tensor:
        if video_freqs.ndim != 3 or video_freqs.shape[1] != 1:
            raise ValueError(
                f"Expected VideoDiT frequencies [Sv,1,C], got {tuple(video_freqs.shape)}."
            )
        gathered = video_freqs.index_select(0, flat_indices.to(video_freqs.device))
        return gathered.unsqueeze(0).expand(batch, -1, -1, -1)

    def build_bank(
        self,
        *,
        video_query: torch.Tensor,
        video_key: torch.Tensor,
        video_value: torch.Tensor,
        video_freqs: torch.Tensor,
        video_tokens_per_frame: int,
        action_sequence: int,
        video_attention_mask: torch.Tensor | None = None,
        collect_stats: bool = True,
        validate_mask: bool = True,
        bank_direction: str | None = None,
    ) -> AMFPlusBank:
        """Build dense-softmax Pair tokens under the frozen source contract."""

        if bank_direction is None:
            if self.direction == "bidirectional":
                raise ValueError(
                    "Bidirectional AMF-plus requires an explicit forward or reverse bank."
                )
            bank_direction = self.direction
        bank_direction = str(bank_direction).strip().lower()
        if bank_direction not in {"forward", "reverse"}:
            raise ValueError(
                "AMF-plus bank_direction must be forward or reverse, got "
                f"{bank_direction!r}."
            )
        if self.direction != "bidirectional" and bank_direction != self.direction:
            raise ValueError(
                f"Configured direction {self.direction!r} cannot build "
                f"{bank_direction!r} bank."
            )

        if video_query.ndim != 3:
            raise ValueError("Video Q/K/V must be [B,Sv,Dattn].")
        batch, video_sequence, hidden = video_query.shape
        if hidden != self.attn_dim:
            raise ValueError(f"Video attention dim {hidden} != configured {self.attn_dim}.")
        for name, tensor in (
            ("video_key", video_key),
            ("video_value", video_value),
        ):
            if tensor.shape != video_query.shape:
                raise ValueError(f"{name} must have shape {tuple(video_query.shape)}.")

        spatial = int(video_tokens_per_frame)
        if spatial <= 0 or video_sequence % spatial:
            raise ValueError(
                "Video sequence must divide into frames: "
                f"sequence={video_sequence}, tokens_per_frame={spatial}."
            )
        num_frames = video_sequence // spatial
        transitions = num_frames - 1
        if transitions <= 0:
            raise ValueError("AMF-plus requires at least two video latent endpoints.")
        if action_sequence <= 0 or action_sequence % transitions:
            raise ValueError(
                "Action horizon must divide evenly across video transitions: "
                f"actions={action_sequence}, transitions={transitions}."
            )

        layout = self._pair_layout(
            num_frames=num_frames,
            spatial=spatial,
            action_sequence=action_sequence,
            device=video_query.device,
        )
        endpoint_tensor = layout["endpoints"]
        early_frame_tensor = layout["early_frames"]
        if bank_direction == "forward":
            query_frame_tensor = endpoint_tensor
            source_frame_tensor = (
                early_frame_tensor
                if self.source_mode == "early"
                else endpoint_tensor
            )
            directed_pair_span = layout["pair_span"]
            directed_anchor_time = layout["anchor_time"]
        else:
            query_frame_tensor = early_frame_tensor
            source_frame_tensor = endpoint_tensor
            directed_pair_span = -layout["pair_span"]
            actions_per_transition = action_sequence // (num_frames - 1)
            directed_anchor_time = (
                early_frame_tensor[:, None]
                .expand(-1, spatial)
                .reshape(-1)
                * actions_per_transition
            )
        repeated_endpoints = layout["repeated_endpoints"]
        repeated_early_frames = layout["repeated_early_frames"]
        repeated_source_frames = (
            source_frame_tensor[:, None].expand(-1, spatial).reshape(-1)
        )
        repeated_query_frames = (
            query_frame_tensor[:, None].expand(-1, spatial).reshape(-1)
        )
        repeated_lags = layout["repeated_lags"]
        pair_span = directed_pair_span
        anchor_time = directed_anchor_time
        spatial_index = layout["spatial_index"]
        query_flat = (
            query_frame_tensor[:, None] * spatial + spatial_index[None, :]
        ).reshape(-1)
        num_blocks = int(layout["num_blocks"])

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                batch, num_frames, spatial, self.num_heads, self.head_dim
            )

        # Keep the accepted reference gather. The previously benchmarked
        # slice+cat candidate improved forward-only timing but regressed
        # forward+backward and is therefore excluded from the paper branch.
        query_blocks = split_heads(video_query).index_select(1, query_frame_tensor)
        key_blocks = split_heads(video_key).index_select(1, source_frame_tensor)
        value_frames = split_heads(video_value)
        value_blocks = value_frames.index_select(1, source_frame_tensor)
        query_values = (
            value_frames.index_select(1, query_frame_tensor)
            if collect_stats
            else None
        )

        # Pack [batch, pair-block] into one SDPA batch.  This executes the
        # exact VideoDiT per-head softmax without materializing attention
        # probabilities or a [B,H,P,S,S] score tensor.
        def pack_blocks(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.permute(0, 1, 3, 2, 4).reshape(
                batch * num_blocks, self.num_heads, spatial, self.head_dim
            )

        packed_mask = None
        if video_attention_mask is not None:
            if video_attention_mask.shape != (video_sequence, video_sequence):
                raise ValueError(
                    "Video attention mask must be [Sv,Sv], got "
                    f"{tuple(video_attention_mask.shape)}."
                )
            spatial_index = torch.arange(spatial, device=video_query.device)
            rows = query_frame_tensor[:, None] * spatial + spatial_index[None, :]
            cols = source_frame_tensor[:, None] * spatial + spatial_index[None, :]
            block_mask = video_attention_mask.to(
                device=video_query.device, dtype=torch.bool
            )[rows[:, :, None], cols[:, None, :]]
            if (
                validate_mask
                and bank_direction == "forward"
                and not block_mask.any(dim=-1).all()
            ):
                raise ValueError("At least one AMF-plus query has no legal early key.")
            # Table 4 specifies full-pair visibility for the relation path.
            # Forward blocks are legal under the native mask; reverse blocks
            # intentionally extend relation-path access beyond it.  The native
            # backbone mask passed to the base MoT attention is unchanged.
            if bank_direction == "forward" and not block_mask.all():
                packed_mask = (
                    block_mask.unsqueeze(0)
                    .expand(batch, -1, -1, -1)
                    .reshape(batch * num_blocks, 1, spatial, spatial)
                )

        if validate_mask:
            for name, tensor in (
                ("query", query_blocks),
                ("key", key_blocks),
                ("value", value_blocks),
            ):
                if not torch.isfinite(tensor).all():
                    raise FloatingPointError(
                        f"AMF-plus {name} is non-finite before aligned attention."
                    )

        aligned_early = F.scaled_dot_product_attention(
            pack_blocks(query_blocks),
            pack_blocks(key_blocks),
            pack_blocks(value_blocks),
            attn_mask=packed_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        aligned_early = aligned_early.reshape(
            batch, num_blocks, self.num_heads, spatial, self.head_dim
        ).permute(0, 1, 3, 2, 4)
        carrier_value = aligned_early.reshape(
            batch, num_blocks * spatial, self.attn_dim
        )

        # Project the aligned carrier itself into dedicated Pair K/V.  The two
        # logical matrices are fused into one GEMM to read C once and keep the
        # large projection efficient.  Only K is normalized and rotated.
        pair_kv = F.linear(
            carrier_value,
            self.pair_kv_weight,
            self.pair_kv_bias,
        )
        candidate_key_pre_rope, pair_value = pair_kv.chunk(2, dim=-1)
        candidate_key = self.pair_norm_k(candidate_key_pre_rope)

        late_indices = spatial_index.view(1, 1, spatial).expand(batch, num_blocks, -1)
        spatial_cache_signature = (
            video_freqs.device.type,
            video_freqs.device.index,
            int(video_freqs.data_ptr()),
            self._safe_tensor_version(video_freqs),
            batch,
            num_frames,
            spatial,
            action_sequence,
            bank_direction,
            tuple(query_flat.shape),
        )
        if self._pair_spatial_cache_signature == spatial_cache_signature:
            pair_spatial_freqs = self._pair_spatial_cache
            assert pair_spatial_freqs is not None
        else:
            pair_spatial_freqs = self._gather_spatial_freqs(
                video_freqs, query_flat, batch
            ).detach()
            self._pair_spatial_cache_signature = spatial_cache_signature
            self._pair_spatial_cache = pair_spatial_freqs

        candidate_key = self._factorized_rope(
            candidate_key,
            pair_span=pair_span,
            anchor_time=anchor_time,
            spatial_freqs=pair_spatial_freqs,
            cache_key=("pair", bank_direction, num_frames, spatial, action_sequence),
        )

        candidates = candidate_key.shape[1]
        if collect_stats:
            aligned_flat = aligned_early.detach().float()
            assert query_values is not None
            query_flat_values = query_values.detach().float()
            carrier_flat = carrier_value.detach().float()
            gate_parameter = (
                self.reverse_head_gate
                if self.direction == "bidirectional" and bank_direction == "reverse"
                else self.head_gate
            )
            gate = torch.tanh(gate_parameter.detach().float())
            expected_sign = 1 if bank_direction == "forward" else -1
            self._latest_stats = {
                "blocks": candidate_key.new_tensor(float(num_blocks), dtype=torch.float32),
                "candidates": candidate_key.new_tensor(float(candidates), dtype=torch.float32),
                "pairs_per_query": candidate_key.new_tensor(float(spatial), dtype=torch.float32),
                "direction_violations": (
                    torch.sign(pair_span) != expected_sign
                ).float().sum(),
                "source_same_frame_fraction": (
                    repeated_source_frames == repeated_query_frames
                ).float().mean(),
                "aligned_early_rms": aligned_flat.square().mean().sqrt(),
                "late_value_rms": query_flat_values.square().mean().sqrt(),
                "query_value_rms": query_flat_values.square().mean().sqrt(),
                "directed_span_mean": pair_span.float().mean(),
                "carrier_rms": carrier_flat.square().mean().sqrt(),
                "pair_key_rms": candidate_key.detach().float().square().mean().sqrt(),
                "pair_value_rms": pair_value.detach().float().square().mean().sqrt(),
                "gate_abs_mean": gate.abs().mean(),
                "gate_abs_max": gate.abs().max(),
            }
            self._latest_stats_by_direction[bank_direction] = dict(
                self._latest_stats
            )
        else:
            self._latest_stats = {}
            self._latest_stats_by_direction.pop(bank_direction, None)

        return AMFPlusBank(
            carrier=carrier_value,
            key=candidate_key,
            value=pair_value,
            action_mask=layout["action_mask"],
            endpoints=repeated_endpoints,
            early_frames=repeated_early_frames,
            query_frames=repeated_query_frames,
            source_frames=repeated_source_frames,
            lags=repeated_lags,
            pair_spans=pair_span,
            anchor_times=anchor_time,
            late_indices=late_indices.reshape(batch, -1),
            query_indices=query_flat.unsqueeze(0).expand(batch, -1),
            direction=bank_direction,
        )

    def gated_residual(
        self, attended: torch.Tensor, *, bank_direction: str | None = None
    ) -> torch.Tensor:
        """Apply the zero-initialized per-head residual gate before shared O."""

        if attended.ndim != 3 or attended.shape[-1] != self.attn_dim:
            raise ValueError(
                "AMF-plus attended output must be [B,A,Dattn], got "
                f"{tuple(attended.shape)}."
            )
        if bank_direction is None:
            if self.direction == "bidirectional":
                raise ValueError(
                    "Bidirectional AMF-plus requires an explicit gated bank direction."
                )
            bank_direction = self.direction
        bank_direction = str(bank_direction).strip().lower()
        if bank_direction not in {"forward", "reverse"}:
            raise ValueError(f"Invalid gated bank direction: {bank_direction!r}.")
        if self.direction != "bidirectional" and bank_direction != self.direction:
            raise ValueError(
                f"Configured direction {self.direction!r} cannot gate "
                f"{bank_direction!r} bank."
            )
        heads = attended.reshape(
            attended.shape[0], attended.shape[1], self.num_heads, self.head_dim
        )
        gate_parameter = (
            self.reverse_head_gate
            if self.direction == "bidirectional" and bank_direction == "reverse"
            else self.head_gate
        )
        gate = torch.tanh(gate_parameter).to(
            device=attended.device, dtype=attended.dtype
        )
        return (heads * gate.view(1, 1, self.num_heads, 1)).flatten(2)

    def latest_stats(self) -> dict[str, torch.Tensor]:
        if self.direction != "bidirectional":
            return dict(self._latest_stats)
        result: dict[str, torch.Tensor] = {}
        for direction in ("forward", "reverse"):
            for name, value in self._latest_stats_by_direction.get(
                direction, {}
            ).items():
                result[f"{direction}_{name}"] = value
        return result
