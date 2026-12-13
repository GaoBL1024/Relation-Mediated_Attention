"""First-order flow aligned-motion fusion for FlowWAM.

This is the FlowWAM port of FastWAM's AMF-plus path.  Optical-flow tokens are
treated as a first-order world-state stream.  For every strict late-to-early
latent-frame pair, late flow keys query the corresponding early flow keys and
values.  The aligned early carrier is projected into a compact Pair K/V bank;
action queries attend that bank through a zero-initialized per-head residual
gate.

The implementation deliberately reuses the action/video cross-attention's
already projected flow K/V tensors.  This avoids another video_dim->action_dim
projection and keeps the baseline output identical while every AMF gate is
zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float() * torch.rsqrt(
            x.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return y.to(dtype=dtype) * self.weight


@dataclass(frozen=True)
class FirstOrderFlowBank:
    """Pair bank plus auditable strict temporal-pair metadata."""

    key: torch.Tensor
    value: torch.Tensor
    endpoints: torch.Tensor
    early_frames: torch.Tensor
    lags: torch.Tensor
    pair_spans: torch.Tensor
    anchor_times: torch.Tensor


class FirstOrderFlowAMF(nn.Module):
    """Late-conditioned early-flow Pair attention for an action block.

    Args:
        dim: Action attention width.
        num_heads: Number of action attention heads.
        lags: Strict positive latent-frame lags.  ``(1, 2)`` matches AMF-plus.
        max_position: Maximum action/span/anchor coordinate used by del-RoPE.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lags: Iterable[int] = (1, 2),
        max_position: int = 1024,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.lags = tuple(dict.fromkeys(int(lag) for lag in lags))
        self.max_position = int(max_position)

        if self.dim <= 0 or self.dim % self.num_heads:
            raise ValueError("dim must be positive and divisible by num_heads")
        if not self.lags or any(lag <= 0 for lag in self.lags):
            raise ValueError("AMF lags must be non-empty positive integers")

        # Preserve the Wan head layout: [time, y, x], and split time into
        # [pair span, late anchor].  Each rotary axis must contain even width.
        self.y_dim = self.x_dim = 2 * (self.head_dim // 6)
        time_dim = self.head_dim - self.y_dim - self.x_dim
        if min(self.x_dim, self.y_dim, time_dim) <= 0 or time_dim % 4:
            raise ValueError(
                "head_dim is incompatible with factorized span/anchor/y/x RoPE: "
                f"head_dim={self.head_dim}"
            )
        self.span_dim = self.anchor_dim = time_dim // 2

        # Fused Pair K/V GEMM.  Identity initialization keeps the aligned-flow
        # carrier meaningful before the zero gate learns to open.
        self.pair_kv = nn.Linear(self.dim, 2 * self.dim)
        self.pair_norm_k = _RMSNorm(self.dim, eps=eps)
        self.head_gate = nn.Parameter(torch.zeros(self.num_heads))
        with torch.no_grad():
            self.pair_kv.weight.zero_()
            eye = torch.eye(self.dim, dtype=self.pair_kv.weight.dtype)
            self.pair_kv.weight[: self.dim].copy_(eye)
            self.pair_kv.weight[self.dim :].copy_(eye)
            self.pair_kv.bias.zero_()

        for name, width in (
            ("span", self.span_dim),
            ("anchor", self.anchor_dim),
            ("y", self.y_dim),
            ("x", self.x_dim),
        ):
            inv = torch.pow(
                10000.0,
                -torch.arange(0, width, 2, dtype=torch.float32) / float(width),
            )
            self.register_buffer(f"_{name}_inv_freq", inv, persistent=False)

        self._layout_cache: dict[tuple, dict[str, torch.Tensor | int]] = {}
        self._rope_cache: dict[tuple, torch.Tensor] = {}
        self._latest_stats: dict[str, torch.Tensor] = {}

    @property
    def parameters_added(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _layout(
        self,
        flow_grid: Tuple[int, int, int],
        action_sequence: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor | int]:
        frames, height, width = (int(v) for v in flow_grid)
        if min(frames, height, width) <= 0:
            raise ValueError(f"flow_grid must be positive, got {flow_grid}")
        transitions = frames - 1
        if transitions <= 0:
            raise ValueError("first-order AMF requires at least two flow frames")
        if action_sequence <= 0 or action_sequence % transitions:
            raise ValueError(
                "predicted action horizon must divide evenly across flow transitions: "
                f"actions={action_sequence}, transitions={transitions}"
            )
        signature = (
            frames, height, width, int(action_sequence), device.type, device.index
        )
        cached = self._layout_cache.get(signature)
        if cached is not None:
            return cached

        endpoints: list[int] = []
        early_frames: list[int] = []
        for endpoint in range(1, frames):
            for lag in self.lags:
                if lag <= endpoint:
                    endpoints.append(endpoint)
                    early_frames.append(endpoint - lag)
        if not endpoints:
            raise ValueError("configured AMF lags produced no strict temporal pairs")

        endpoint = torch.tensor(endpoints, dtype=torch.long, device=device)
        early = torch.tensor(early_frames, dtype=torch.long, device=device)
        lag = endpoint - early
        spatial = height * width
        actions_per_transition = action_sequence // transitions
        y = torch.arange(height, dtype=torch.long, device=device)
        x = torch.arange(width, dtype=torch.long, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        yy = yy.reshape(-1)
        xx = xx.reshape(-1)
        repeated_endpoint = endpoint[:, None].expand(-1, spatial).reshape(-1)
        repeated_early = early[:, None].expand(-1, spatial).reshape(-1)
        repeated_lag = lag[:, None].expand(-1, spatial).reshape(-1)
        pair_span = repeated_lag * actions_per_transition
        anchor_time = repeated_endpoint * actions_per_transition
        if max(int(pair_span.max()), int(anchor_time.max())) >= self.max_position:
            raise ValueError(
                "AMF Pair positions exceed max_position: "
                f"span={int(pair_span.max())}, anchor={int(anchor_time.max())}, "
                f"max={self.max_position}"
            )
        layout: dict[str, torch.Tensor | int] = {
            "endpoints": endpoint,
            "early_frames": early,
            "lags": repeated_lag,
            "pair_spans": pair_span,
            "anchor_times": anchor_time,
            "y": yy.repeat(len(endpoints)),
            "x": xx.repeat(len(endpoints)),
            "num_blocks": len(endpoints),
            "spatial": spatial,
        }
        self._layout_cache[signature] = layout
        return layout

    def _rope_frequency(
        self,
        span: torch.Tensor,
        anchor: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        cache_key: tuple,
    ) -> torch.Tensor:
        key = (*cache_key, span.device.type, span.device.index)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached

        factors = []
        for positions, inv in (
            (span, self._span_inv_freq),
            (anchor, self._anchor_inv_freq),
            (y, self._y_inv_freq),
            (x, self._x_inv_freq),
        ):
            angles = positions.float().unsqueeze(-1) * inv.to(device=span.device)
            factors.append(torch.polar(torch.ones_like(angles), angles))
        frequency = torch.cat(factors, dim=-1)
        self._rope_cache[key] = frequency
        return frequency

    def _apply_factorized_rope(
        self,
        tensor: torch.Tensor,
        *,
        span: torch.Tensor,
        anchor: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        cache_key: tuple,
    ) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[-1] != self.dim:
            raise ValueError(f"RoPE input must be [B,S,{self.dim}], got {tensor.shape}")
        sequence = tensor.shape[1]
        for name, positions in (
            ("span", span), ("anchor", anchor), ("y", y), ("x", x)
        ):
            if positions.ndim != 1 or positions.numel() != sequence:
                raise ValueError(f"{name} positions do not match sequence={sequence}")
        frequency = self._rope_frequency(span, anchor, y, x, cache_key)
        heads = tensor.reshape(
            tensor.shape[0], sequence, self.num_heads, self.head_dim
        )
        heads_complex = torch.view_as_complex(
            heads.float().reshape(
                tensor.shape[0], sequence, self.num_heads, self.head_dim // 2, 2
            )
        )
        rotated = torch.view_as_real(
            heads_complex * frequency.view(1, sequence, 1, -1)
        ).reshape_as(heads)
        return rotated.to(dtype=tensor.dtype).flatten(2)

    def build_bank(
        self,
        *,
        flow_query: torch.Tensor,
        flow_key: torch.Tensor,
        flow_value: torch.Tensor,
        flow_grid: Tuple[int, int, int],
        action_sequence: int,
    ) -> FirstOrderFlowBank:
        """Build packed late->early aligned-flow Pair K/V tokens."""

        if flow_query.ndim != 3 or flow_query.shape[-1] != self.dim:
            raise ValueError(
                f"flow Q/K/V must be [B,S,{self.dim}], got {flow_query.shape}"
            )
        if flow_key.shape != flow_query.shape or flow_value.shape != flow_query.shape:
            raise ValueError("flow Q/K/V shapes must match")
        batch, sequence, _ = flow_query.shape
        frames, height, width = (int(v) for v in flow_grid)
        spatial = height * width
        if sequence != frames * spatial:
            raise ValueError(
                "flow token sequence does not match flow_grid: "
                f"sequence={sequence}, grid={flow_grid}"
            )
        layout = self._layout(flow_grid, action_sequence, flow_query.device)
        endpoint = layout["endpoints"]
        early = layout["early_frames"]
        num_blocks = int(layout["num_blocks"])

        def frames_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                batch, frames, spatial, self.num_heads, self.head_dim
            )

        query_blocks = frames_heads(flow_query).index_select(1, endpoint)
        key_blocks = frames_heads(flow_key).index_select(1, early)
        value_blocks = frames_heads(flow_value).index_select(1, early)

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.permute(0, 1, 3, 2, 4).reshape(
                batch * num_blocks, self.num_heads, spatial, self.head_dim
            )

        # All pairs are strict whole-frame pairs, so mask-free SDPA can select
        # the fused FlashAttention kernel without materializing score tensors.
        aligned_early = F.scaled_dot_product_attention(
            pack(query_blocks), pack(key_blocks), pack(value_blocks),
            dropout_p=0.0, is_causal=False,
        )
        carrier = aligned_early.reshape(
            batch, num_blocks, self.num_heads, spatial, self.head_dim
        ).permute(0, 1, 3, 2, 4).reshape(batch, num_blocks * spatial, self.dim)

        pair_key, pair_value = self.pair_kv(carrier).chunk(2, dim=-1)
        pair_key = self.pair_norm_k(pair_key)
        pair_key = self._apply_factorized_rope(
            pair_key,
            span=layout["pair_spans"],
            anchor=layout["anchor_times"],
            y=layout["y"],
            x=layout["x"],
            cache_key=("pair", frames, height, width, action_sequence),
        )

        self._latest_stats = {
            "blocks": pair_key.new_tensor(float(num_blocks), dtype=torch.float32),
            "candidates": pair_key.new_tensor(float(pair_key.shape[1]), dtype=torch.float32),
            "direction_violations": (layout["lags"] <= 0).float().sum(),
            "gate_abs_mean": torch.tanh(self.head_gate.detach().float()).abs().mean(),
        }
        return FirstOrderFlowBank(
            key=pair_key,
            value=pair_value,
            endpoints=layout["endpoints"],
            early_frames=layout["early_frames"],
            lags=layout["lags"],
            pair_spans=layout["pair_spans"],
            anchor_times=layout["anchor_times"],
        )

    def forward(
        self,
        *,
        action_query: torch.Tensor,
        flow_query: torch.Tensor,
        flow_key: torch.Tensor,
        flow_value: torch.Tensor,
        flow_grid: Tuple[int, int, int],
        query_start: int = 1,
    ) -> torch.Tensor:
        """Return a gated residual aligned to the complete action sequence.

        ``query_start`` excludes non-predicted tokens (the action anchor, and an
        optional prepended proprio token) from AMF while returning zeros at
        those positions.
        """

        if action_query.ndim != 3 or action_query.shape[-1] != self.dim:
            raise ValueError(
                f"action_query must be [B,S,{self.dim}], got {action_query.shape}"
            )
        if not 0 <= query_start < action_query.shape[1]:
            raise ValueError(f"invalid AMF query_start={query_start}")
        predicted_query = action_query[:, query_start:]
        action_sequence = predicted_query.shape[1]
        bank = self.build_bank(
            flow_query=flow_query,
            flow_key=flow_key,
            flow_value=flow_value,
            flow_grid=flow_grid,
            action_sequence=action_sequence,
        )
        return self.attend_bank(
            action_query=action_query,
            bank=bank,
            query_start=query_start,
        )

    def attend_bank(
        self,
        *,
        action_query: torch.Tensor,
        bank: FirstOrderFlowBank,
        query_start: int = 1,
    ) -> torch.Tensor:
        """Attend a precomputed Pair bank.

        Inference calls this for every action-denoising step while building the
        fixed flow bank only once per replan. Training normally uses
        :meth:`forward`, preserving gradients through bank construction.
        """

        if action_query.ndim != 3 or action_query.shape[-1] != self.dim:
            raise ValueError(
                f"action_query must be [B,S,{self.dim}], got {action_query.shape}"
            )
        if not 0 <= query_start < action_query.shape[1]:
            raise ValueError(f"invalid AMF query_start={query_start}")
        if bank.key.ndim != 3 or bank.key.shape != bank.value.shape:
            raise ValueError("AMF Pair bank K/V must be matching [B,S,D] tensors")
        if bank.key.shape[0] != action_query.shape[0] or bank.key.shape[2] != self.dim:
            raise ValueError("AMF Pair bank batch/dim does not match action query")

        predicted_query = action_query[:, query_start:]
        action_sequence = predicted_query.shape[1]
        positions = torch.arange(
            1, action_sequence + 1,
            dtype=torch.long,
            device=action_query.device,
        )
        zeros = torch.zeros_like(positions)
        query = self._apply_factorized_rope(
            predicted_query,
            span=zeros,
            anchor=positions,
            y=zeros,
            x=zeros,
            cache_key=("action", action_sequence),
        )

        def heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                tensor.shape[0], tensor.shape[1], self.num_heads, self.head_dim
            ).permute(0, 2, 1, 3)

        attended = F.scaled_dot_product_attention(
            heads(query), heads(bank.key), heads(bank.value),
            dropout_p=0.0, is_causal=False,
        ).permute(0, 2, 1, 3)
        gate = torch.tanh(self.head_gate).to(
            device=attended.device, dtype=attended.dtype
        )
        residual = (attended * gate.view(1, 1, self.num_heads, 1)).flatten(2)
        if query_start:
            residual = torch.cat(
                [torch.zeros_like(action_query[:, :query_start]), residual], dim=1
            )
        return residual

    def latest_stats(self) -> dict[str, torch.Tensor]:
        return dict(self._latest_stats)
