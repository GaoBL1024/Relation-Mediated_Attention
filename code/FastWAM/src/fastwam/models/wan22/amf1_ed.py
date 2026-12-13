"""Minimal AMF-1 action/video bridge for FastWAM.

The implementation intentionally supports one mechanism only: for every
strict late-to-early latent-frame pair, each late spatial query selects the
single early spatial key with the largest DiTFlow AMF score.  With K=1, the
selected-mass carrier is exactly the selected Video attention value.  The
carrier is mapped into an independent Pair K/V bank and read by Action queries
through an independent softmax and output projection.

No Top-K variants, learned routers, 4D supervision, or legacy ratio-1
compatibility live in this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn

from .wan_video_dit import RMSNorm


@dataclass(frozen=True)
class AMF1Bank:
    """Compact Pair K/V bank produced by one MoT layer."""

    key: torch.Tensor
    value: torch.Tensor
    action_mask: torch.Tensor
    endpoints: torch.Tensor
    lags: torch.Tensor
    late_indices: torch.Tensor
    early_indices: torch.Tensor


class AMF1EDLayer(nn.Module):
    """One layer of fixed-allocation DiTFlow AMF-1 Pair attention."""

    def __init__(
        self,
        *,
        attn_dim: int,
        action_hidden_dim: int,
        num_heads: int,
        lags: Iterable[int] = (1, 2),
        max_position: int = 1024,
    ) -> None:
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.action_hidden_dim = int(action_hidden_dim)
        self.num_heads = int(num_heads)
        self.lags = tuple(dict.fromkeys(int(lag) for lag in lags))
        self.max_position = int(max_position)

        if self.attn_dim <= 0 or self.attn_dim % self.num_heads:
            raise ValueError("`attn_dim` must be positive and divisible by `num_heads`.")
        if self.action_hidden_dim <= 0:
            raise ValueError("`action_hidden_dim` must be positive.")
        if not self.lags or any(lag <= 0 for lag in self.lags):
            raise ValueError("AMF-1 lags must be non-empty positive integers.")
        if self.max_position <= 0:
            raise ValueError("`max_position` must be positive.")

        self.head_dim = self.attn_dim // self.num_heads
        self.y_dim = self.x_dim = 2 * (self.head_dim // 6)
        self.time_dim = self.head_dim - self.y_dim - self.x_dim
        if self.time_dim % 4:
            raise ValueError(
                "Wan temporal RoPE channels must split into two even axes; "
                f"got head_dim={self.head_dim}, time_dim={self.time_dim}."
            )
        self.span_dim = self.anchor_dim = self.time_dim // 2

        self.pair_k = nn.Linear(self.attn_dim, self.attn_dim, bias=True)
        self.pair_v = nn.Linear(self.attn_dim, self.attn_dim, bias=True)
        self.pair_norm_k = RMSNorm(self.attn_dim, eps=1e-6)
        self.o_ed = nn.Linear(self.attn_dim, self.action_hidden_dim, bias=True)
        self._latest_stats: dict[str, torch.Tensor] = {}
        self._layout_cache_signature = None
        self._layout_cache = None
        self._rope_axis_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}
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
            return None

    @torch.no_grad()
    def initialize_from_blocks(self, video_block, action_block) -> None:
        """Copy official Joint projections into independent trainable storage."""

        video_attn = video_block.self_attn
        action_o = action_block.self_attn.o
        sources = {
            "pair_k": video_attn.k,
            "pair_v": video_attn.v,
            "o_ed": action_o,
        }
        for target_name, source in sources.items():
            target = getattr(self, target_name)
            if target.weight.shape != source.weight.shape:
                raise ValueError(
                    f"Cannot initialize {target_name}: target={tuple(target.weight.shape)} "
                    f"source={tuple(source.weight.shape)}."
                )
            target.weight.copy_(source.weight)
            if target.bias is not None:
                if source.bias is None:
                    target.bias.zero_()
                elif target.bias.shape != source.bias.shape:
                    raise ValueError(
                        f"Cannot initialize {target_name} bias: "
                        f"target={tuple(target.bias.shape)} source={tuple(source.bias.shape)}."
                    )
                else:
                    target.bias.copy_(source.bias)

        source_norm = video_attn.norm_k
        if self.pair_norm_k.weight.shape != source_norm.weight.shape:
            raise ValueError("Video K RMSNorm shape is incompatible with Pair K RMSNorm.")
        self.pair_norm_k.weight.copy_(source_norm.weight)
        if hasattr(source_norm, "eps"):
            self.pair_norm_k.eps = float(source_norm.eps)

    @staticmethod
    def _rotate_real(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[-1] == 0:
            return x
        original_shape = x.shape
        paired = x.float().reshape(*original_shape[:-1], -1, 2)
        real, imag = paired.unbind(dim=-1)
        rotated = torch.stack(
            (real * cos - imag * sin, real * sin + imag * cos),
            dim=-1,
        )
        return rotated.reshape(original_shape).to(dtype=x.dtype)

    def _factorized_rope(
        self,
        x: torch.Tensor,
        *,
        pair_span: torch.Tensor,
        anchor_time: torch.Tensor,
        spatial_freqs: torch.Tensor | None = None,
        cache_key: tuple | None = None,
    ) -> torch.Tensor:
        # Callers derive these positions from already-validated Python sequence
        # geometry. Avoid GPU min/max `.item()` checks in every transformer
        # layer, which would otherwise serialize the full training pipeline.
        pair_span = pair_span.to(device=x.device, dtype=torch.long)
        anchor_time = anchor_time.to(device=x.device, dtype=torch.long)
        if pair_span.shape != anchor_time.shape:
            raise ValueError("`pair_span` and `anchor_time` must have identical shapes.")
        if pair_span.ndim == 1:
            pair_span = pair_span.unsqueeze(0).expand(x.shape[0], -1)
            anchor_time = anchor_time.unsqueeze(0).expand(x.shape[0], -1)
        if pair_span.shape != x.shape[:2]:
            raise ValueError(
                "AMF-1 positions must match [batch, sequence]: "
                f"positions={tuple(pair_span.shape)} x={tuple(x.shape)}."
            )

        heads = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim)

        axis_signature = None
        axis_values = None
        if cache_key is not None:
            axis_signature = (
                *cache_key,
                x.device.type,
                x.device.index,
                tuple(pair_span.shape),
            )
            axis_values = self._rope_axis_cache.get(axis_signature)
        if axis_values is None:

            def angles(positions: torch.Tensor, dim: int) -> torch.Tensor:
                inverse = torch.pow(
                    10000.0,
                    -torch.arange(
                        0, dim, 2, device=x.device, dtype=torch.float32
                    )
                    / float(dim),
                )
                return positions.float().unsqueeze(-1) * inverse

            span_angle = angles(pair_span, self.span_dim).unsqueeze(2)
            anchor_angle = angles(anchor_time, self.anchor_dim).unsqueeze(2)
            axis_values = (
                span_angle.cos(),
                span_angle.sin(),
                anchor_angle.cos(),
                anchor_angle.sin(),
            )
            if axis_signature is not None:
                self._rope_axis_cache[axis_signature] = tuple(
                    value.detach() for value in axis_values
                )
        span_cos, span_sin, anchor_cos, anchor_sin = axis_values
        span_x, anchor_x, spatial_x = torch.split(
            heads,
            (self.span_dim, self.anchor_dim, self.y_dim + self.x_dim),
            dim=-1,
        )
        span_x = self._rotate_real(span_x, span_cos, span_sin)
        anchor_x = self._rotate_real(anchor_x, anchor_cos, anchor_sin)

        if spatial_freqs is None:
            spatial_rotated = spatial_x
        else:
            if spatial_freqs.shape[:2] != pair_span.shape:
                raise ValueError(
                    "Spatial RoPE rows must match AMF-1 positions: "
                    f"spatial={tuple(spatial_freqs.shape)} positions={tuple(pair_span.shape)}."
                )
            spatial = spatial_freqs[..., 0, self.time_dim // 2 :].to(device=x.device)
            spatial_rotated = self._rotate_real(
                spatial_x,
                spatial.real.float().unsqueeze(2),
                spatial.imag.float().unsqueeze(2),
            )
        return torch.cat((span_x, anchor_x, spatial_rotated), dim=-1).flatten(2)

    def action_query(self, action_query_pre_rope: torch.Tensor) -> torch.Tensor:
        if action_query_pre_rope.ndim != 3 or action_query_pre_rope.shape[-1] != self.attn_dim:
            raise ValueError(
                "Action AMF-1 Q must be [B,A,Dattn], got "
                f"{tuple(action_query_pre_rope.shape)}."
            )
        if action_query_pre_rope.shape[1] >= self.max_position:
            raise ValueError(
                "Action AMF-1 positions exceed the RoPE cache: "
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
            raise ValueError("Configured AMF-1 lags produced no strict pairs.")

        endpoint_tensor = torch.tensor(endpoints, device=device, dtype=torch.long)
        early_frame_tensor = torch.tensor(
            early_frames, device=device, dtype=torch.long
        )
        lag_tensor = endpoint_tensor - early_frame_tensor
        spatial_index = torch.arange(spatial, device=device, dtype=torch.long)
        repeated_endpoints = endpoint_tensor[:, None].expand(-1, spatial).reshape(-1)
        repeated_lags = lag_tensor[:, None].expand(-1, spatial).reshape(-1)
        actions_per_transition = action_sequence // (num_frames - 1)
        pair_span = repeated_lags * actions_per_transition
        anchor_time = repeated_endpoints * actions_per_transition
        max_pair_span = min(max(self.lags), num_frames - 1) * actions_per_transition
        max_anchor_time = (num_frames - 1) * actions_per_transition
        if max(max_pair_span, max_anchor_time) >= self.max_position:
            raise ValueError(
                "AMF-1 Pair positions exceed the RoPE cache: "
                f"span={max_pair_span}, anchor={max_anchor_time}, "
                f"max={self.max_position}."
            )
        candidates = len(endpoints) * spatial
        layout = {
            "endpoints": endpoint_tensor,
            "early_frames": early_frame_tensor,
            "repeated_endpoints": repeated_endpoints,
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
    ) -> AMF1Bank:
        """Select one early spatial correspondence per late query/frame pair."""

        if video_query.ndim != 3:
            raise ValueError("Video Q/K/V must be [B,Sv,Dattn].")
        batch, video_sequence, hidden = video_query.shape
        if hidden != self.attn_dim:
            raise ValueError(f"Video attention dim {hidden} != configured {self.attn_dim}.")
        if video_key.shape != video_query.shape or video_value.shape != video_query.shape:
            raise ValueError("Video Q/K/V must have identical shapes.")

        spatial = int(video_tokens_per_frame)
        if spatial <= 0 or video_sequence % spatial:
            raise ValueError(
                "Video sequence must divide into frames: "
                f"sequence={video_sequence}, tokens_per_frame={spatial}."
            )
        num_frames = video_sequence // spatial
        transitions = num_frames - 1
        if transitions <= 0:
            raise ValueError("AMF-1 requires at least two video latent endpoints.")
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
        num_blocks = int(layout["num_blocks"])

        query = video_query.reshape(
            batch, num_frames, spatial, self.num_heads, self.head_dim
        )
        key = video_key.reshape_as(query)
        query_blocks = query.index_select(1, endpoint_tensor)
        key_blocks = key.index_select(1, early_frame_tensor)
        logits = torch.einsum("bpshd,bpthd->bhpst", query_blocks, key_blocks)
        logits = logits.float() * (self.head_dim**-0.5)
        if validate_mask and not torch.isfinite(logits).all():
            raise FloatingPointError(
                "AMF-1 selection logits are non-finite before masking; "
                "the Video Q/K state is already numerically invalid."
            )

        if video_attention_mask is not None:
            if video_attention_mask.shape != (video_sequence, video_sequence):
                raise ValueError(
                    "Video attention mask must be [Sv,Sv], got "
                    f"{tuple(video_attention_mask.shape)}."
                )
            spatial_index = torch.arange(spatial, device=video_query.device)
            rows = endpoint_tensor[:, None] * spatial + spatial_index[None, :]
            cols = early_frame_tensor[:, None] * spatial + spatial_index[None, :]
            block_mask = video_attention_mask.to(device=video_query.device, dtype=torch.bool)[
                rows[:, :, None], cols[:, None, :]
            ]
            if validate_mask and not block_mask.any(dim=-1).all():
                raise ValueError("At least one AMF-1 query has no legal early-frame key.")
            logits = logits.masked_fill(~block_mask.view(1, 1, num_blocks, spatial, spatial), float("-inf"))

        # Released DiTFlow averages per-head QK logits before its positive-
        # temperature spatial softmax. Softmax is monotone, so AMF-1 support is
        # exactly the mean-logit argmax and does not require materializing it.
        mean_logits = logits.mean(dim=1)
        early_indices = mean_logits.argmax(dim=-1)

        selected_early_flat = (
            early_frame_tensor.view(1, num_blocks, 1) * spatial + early_indices
        )
        flattened_value = video_value.reshape(batch, video_sequence, self.attn_dim)
        gather_index = selected_early_flat.reshape(batch, -1).unsqueeze(-1).expand(
            -1, -1, self.attn_dim
        )
        carrier = torch.gather(flattened_value, 1, gather_index)

        candidate_key = self.pair_norm_k(self.pair_k(carrier))
        candidate_value = self.pair_v(carrier)

        spatial_index = layout["spatial_index"]
        late_indices = spatial_index.view(1, 1, spatial).expand(
            batch, num_blocks, -1
        )
        late_flat = layout["late_flat"]
        repeated_endpoints = layout["repeated_endpoints"]
        repeated_lags = layout["repeated_lags"]
        pair_span = layout["pair_span"]
        anchor_time = layout["anchor_time"]
        spatial_cache_signature = (
            video_freqs.device.type,
            video_freqs.device.index,
            int(video_freqs.data_ptr()),
            self._safe_tensor_version(video_freqs),
            batch,
            num_frames,
            spatial,
            action_sequence,
        )
        if self._pair_spatial_cache_signature == spatial_cache_signature:
            pair_spatial_freqs = self._pair_spatial_cache
            assert pair_spatial_freqs is not None
        else:
            pair_spatial_freqs = self._gather_spatial_freqs(
                video_freqs, late_flat, batch=batch
            ).detach()
            self._pair_spatial_cache_signature = spatial_cache_signature
            self._pair_spatial_cache = pair_spatial_freqs
        candidate_key = self._factorized_rope(
            candidate_key,
            pair_span=pair_span,
            anchor_time=anchor_time,
            spatial_freqs=pair_spatial_freqs,
            cache_key=("pair", num_frames, spatial, action_sequence),
        )

        candidates = candidate_key.shape[1]
        if collect_stats:
            self._latest_stats = {
                "blocks": candidate_key.new_tensor(float(num_blocks), dtype=torch.float32),
                "candidates": candidate_key.new_tensor(float(candidates), dtype=torch.float32),
                "pairs_per_query": candidate_key.new_tensor(1.0, dtype=torch.float32),
                "direction_violations": (repeated_lags <= 0).float().sum(),
                "selected_score_mean": torch.gather(
                    mean_logits, -1, early_indices.unsqueeze(-1)
                ).detach().float().mean(),
                "carrier_rms": carrier.detach().float().square().mean().sqrt(),
                "pair_key_rms": candidate_key.detach().float().square().mean().sqrt(),
                "pair_value_rms": candidate_value.detach().float().square().mean().sqrt(),
            }
        else:
            self._latest_stats = {}

        return AMF1Bank(
            key=candidate_key,
            value=candidate_value,
            action_mask=layout["action_mask"],
            endpoints=repeated_endpoints,
            lags=repeated_lags,
            late_indices=late_indices.reshape(batch, -1),
            early_indices=early_indices.reshape(batch, -1),
        )

    def project_output(self, attended: torch.Tensor) -> torch.Tensor:
        if attended.shape[-1] != self.attn_dim:
            raise ValueError(
                f"AMF-1 output width {attended.shape[-1]} != {self.attn_dim}."
            )
        return self.o_ed(attended)

    def latest_stats(self) -> dict[str, torch.Tensor]:
        return dict(self._latest_stats)
