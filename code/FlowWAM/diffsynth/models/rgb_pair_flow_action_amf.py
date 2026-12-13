"""FastWAM-compatible RGB Pair attention for FlowWAM.

RGB tokens are zeroth-order states.  Strict early-to-late (reverse) RGB attention builds
one shared Pair carrier for every valid ``t_a < t_b`` pair.  The carrier has
two target-width views:

* Flow queries read a video-width Pair K/V bank.
* Action queries read an action-width Pair K/V bank.

Both Pair keys and both query types use factorized del-RoPE with channel order
``[span, anchor, y, x]``.  Pair values remain unrotated.  Flow and action
queries have ``span=0`` because they are treated as primitive first-order
observations rather than another quantity to difference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


Grid = Tuple[int, int, int]


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float() * torch.rsqrt(
            x.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        # DiffSynth's inference VRAM manager recursively wraps Linear layers,
        # while this lightweight norm intentionally remains a plain module.
        # Materialize its tiny scale on the active device so an offloaded Pair
        # module works without pinning the large Pair projections in VRAM.
        weight = self.weight.to(device=x.device, dtype=dtype)
        return y.to(dtype=dtype) * weight


@dataclass(frozen=True)
class RGBPairLayout:
    endpoints: torch.Tensor
    early_frames: torch.Tensor
    repeated_lags: torch.Tensor
    pair_spans: torch.Tensor
    anchor_times: torch.Tensor
    y: torch.Tensor
    x: torch.Tensor
    num_blocks: int
    spatial: int
    actions_per_transition: int


@dataclass(frozen=True)
class RGBPairCarrier:
    tensor: torch.Tensor
    rgb_grid: Grid
    action_sequence: int


@dataclass(frozen=True)
class RGBPairBank:
    key: torch.Tensor
    value: torch.Tensor
    rgb_grid: Grid
    action_sequence: int


class _LayoutFactory:
    """Cached strict RGB pair and query layouts.

    An empty lag tuple means every valid lag ``1..T-1``.  Explicit lags are
    retained for controlled ablations but invalid/non-positive values fail
    closed.
    """

    def __init__(self, lags: Iterable[int] = ()) -> None:
        values = tuple(dict.fromkeys(int(lag) for lag in lags))
        if any(lag <= 0 for lag in values):
            raise ValueError("RGB Pair lags must be positive")
        self.configured_lags = values
        self._pair_cache: dict[tuple, RGBPairLayout] = {}
        self._flow_query_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}

    def pair(
        self,
        rgb_grid: Grid,
        action_sequence: int,
        device: torch.device,
    ) -> RGBPairLayout:
        frames, height, width = (int(v) for v in rgb_grid)
        if min(frames, height, width) <= 0:
            raise ValueError(f"rgb_grid must be positive, got {rgb_grid}")
        transitions = frames - 1
        if transitions <= 0:
            raise ValueError("RGB Pair attention requires at least two frames")
        if action_sequence <= 0 or action_sequence % transitions:
            raise ValueError(
                "predicted action horizon must divide evenly across RGB "
                f"transitions: actions={action_sequence}, transitions={transitions}"
            )
        signature = (
            frames,
            height,
            width,
            int(action_sequence),
            self.configured_lags,
            device.type,
            device.index,
        )
        cached = self._pair_cache.get(signature)
        if cached is not None:
            return cached

        lags = self.configured_lags or tuple(range(1, frames))
        endpoints: list[int] = []
        early_frames: list[int] = []
        for lag in sorted(lags):
            for early_frame in range(frames - lag):
                endpoints.append(early_frame + lag)
                early_frames.append(early_frame)
        if not endpoints:
            raise ValueError("configured RGB Pair lags produced no strict pairs")

        endpoint = torch.tensor(endpoints, dtype=torch.long, device=device)
        early = torch.tensor(early_frames, dtype=torch.long, device=device)
        lag = endpoint - early
        if not bool((lag > 0).all()):
            raise ValueError("RGB Pair layout contains a non-strict direction")

        spatial = height * width
        actions_per_transition = int(action_sequence) // transitions
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=torch.long, device=device),
            torch.arange(width, dtype=torch.long, device=device),
            indexing="ij",
        )
        yy = yy.reshape(-1)
        xx = xx.reshape(-1)
        repeated_lags = lag[:, None].expand(-1, spatial).reshape(-1)
        repeated_endpoints = early[:, None].expand(-1, spatial).reshape(-1)
        layout = RGBPairLayout(
            endpoints=endpoint,
            early_frames=early,
            repeated_lags=repeated_lags,
            pair_spans=-repeated_lags * actions_per_transition,
            anchor_times=repeated_endpoints * actions_per_transition,
            y=yy.repeat(len(endpoints)),
            x=xx.repeat(len(endpoints)),
            num_blocks=len(endpoints),
            spatial=spatial,
            actions_per_transition=actions_per_transition,
        )
        self._pair_cache[signature] = layout
        return layout

    def flow_query(
        self,
        flow_grid: Grid,
        action_sequence: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        frames, height, width = (int(v) for v in flow_grid)
        if min(frames, height, width) <= 0:
            raise ValueError(f"flow_grid must be positive, got {flow_grid}")
        transitions = frames - 1
        if transitions <= 0:
            raise ValueError("Flow query layout requires at least two frames")
        if action_sequence <= 0 or action_sequence % transitions:
            raise ValueError(
                "predicted action horizon must divide evenly across Flow "
                f"transitions: actions={action_sequence}, transitions={transitions}"
            )
        signature = (
            frames,
            height,
            width,
            int(action_sequence),
            device.type,
            device.index,
        )
        cached = self._flow_query_cache.get(signature)
        if cached is not None:
            return cached  # type: ignore[return-value]

        spatial = height * width
        actions_per_transition = int(action_sequence) // transitions
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=torch.long, device=device),
            torch.arange(width, dtype=torch.long, device=device),
            indexing="ij",
        )
        yy = yy.reshape(-1).repeat(frames)
        xx = xx.reshape(-1).repeat(frames)
        anchors = (
            torch.arange(frames, dtype=torch.long, device=device)
            .repeat_interleave(spatial)
            * actions_per_transition
        )
        spans = torch.zeros_like(anchors)
        result = (spans, anchors, yy, xx, spatial)
        self._flow_query_cache[signature] = result
        return result


class FactorizedDelRoPE(nn.Module):
    """Factorized ``[span, anchor, y, x]`` rotary embedding."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        max_position: int = 1024,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        if self.dim <= 0 or self.dim % self.num_heads:
            raise ValueError("dim must be positive and divisible by num_heads")
        self.head_dim = self.dim // self.num_heads
        self.max_position = int(max_position)

        # Preserve Wan's [time, y, x] proportions and split time equally into
        # [span, anchor], matching the accepted FastWAM AMF-plus implementation.
        self.y_dim = self.x_dim = 2 * (self.head_dim // 6)
        time_dim = self.head_dim - self.y_dim - self.x_dim
        if min(self.y_dim, self.x_dim, time_dim) <= 0 or time_dim % 4:
            raise ValueError(
                "head_dim is incompatible with span/anchor/y/x del-RoPE: "
                f"head_dim={self.head_dim}"
            )
        self.span_dim = self.anchor_dim = time_dim // 2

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
        self._frequency_cache: dict[tuple, torch.Tensor] = {}

    def _frequency(
        self,
        span: torch.Tensor,
        anchor: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        cache_key: Optional[tuple],
    ) -> torch.Tensor:
        key = None
        if cache_key is not None:
            key = (*cache_key, span.device.type, span.device.index)
            cached = self._frequency_cache.get(key)
            if cached is not None:
                return cached

        for name, positions in (
            ("span", span),
            ("anchor", anchor),
            ("y", y),
            ("x", x),
        ):
            if positions.ndim != 1:
                raise ValueError(f"{name} positions must be one-dimensional")
            if positions.numel() and (
                (int(positions.min()) <= -self.max_position if name == "span" else int(positions.min()) < 0)
                or int(positions.max()) >= self.max_position
            ):
                raise ValueError(
                    f"{name} positions exceed supported bounds (signed span; nonnegative anchor/y/x, max={self.max_position}): "
                    f"min={int(positions.min())}, max={int(positions.max())}"
                )

        factors = []
        for positions, inv in (
            (span, self._span_inv_freq),
            (anchor, self._anchor_inv_freq),
            (y, self._y_inv_freq),
            (x, self._x_inv_freq),
        ):
            angle = positions.float().unsqueeze(-1) * inv.to(span.device)
            factors.append(torch.polar(torch.ones_like(angle), angle))
        frequency = torch.cat(factors, dim=-1)
        if key is not None:
            self._frequency_cache[key] = frequency.detach()
        return frequency

    def forward(
        self,
        tensor: torch.Tensor,
        *,
        span: torch.Tensor,
        anchor: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        cache_key: Optional[tuple] = None,
    ) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[-1] != self.dim:
            raise ValueError(
                f"del-RoPE input must be [B,S,{self.dim}], got {tensor.shape}"
            )
        sequence = tensor.shape[1]
        for name, positions in (
            ("span", span),
            ("anchor", anchor),
            ("y", y),
            ("x", x),
        ):
            if positions.numel() != sequence:
                raise ValueError(
                    f"{name} positions={positions.numel()} != sequence={sequence}"
                )
        frequency = self._frequency(span, anchor, y, x, cache_key)
        heads = tensor.reshape(
            tensor.shape[0], sequence, self.num_heads, self.head_dim
        )
        complex_heads = torch.view_as_complex(
            heads.float().reshape(
                tensor.shape[0], sequence, self.num_heads,
                self.head_dim // 2, 2,
            )
        )
        rotated = torch.view_as_real(
            complex_heads * frequency.view(1, sequence, 1, -1)
        ).reshape_as(heads)
        return rotated.to(dtype=tensor.dtype).flatten(2)


def _heads(tensor: torch.Tensor, num_heads: int) -> torch.Tensor:
    return tensor.reshape(
        tensor.shape[0], tensor.shape[1], num_heads,
        tensor.shape[-1] // num_heads,
    ).permute(0, 2, 1, 3)


class RGBPairFlowAMF(nn.Module):
    """Build an RGB Pair carrier and inject it into original Flow queries."""

    schema_version = 2
    direction = "reverse"

    def __init__(
        self,
        dim: int,
        num_heads: int,
        lags: Iterable[int] = (),
        max_position: int = 1024,
        eps: float = 1e-6,
        record_stats: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.layout_factory = _LayoutFactory(lags)
        self.rope = FactorizedDelRoPE(dim, num_heads, max_position=max_position)
        self.pair_kv = nn.Linear(dim, 2 * dim)
        self.pair_norm_k = _RMSNorm(dim, eps=eps)
        self.head_gate = nn.Parameter(torch.zeros(num_heads))
        self.record_stats = bool(record_stats)
        self._latest_stats: dict[str, torch.Tensor] = {}
        self.register_buffer(
            "identity",
            torch.tensor([self.schema_version, 0, -1], dtype=torch.int64),
            persistent=True,
        )

    @torch.no_grad()
    def initialize_from_self_attention(self, source: nn.Module) -> None:
        if self.pair_kv.weight.shape != (2 * self.dim, self.dim):
            raise ValueError("unexpected Flow Pair K/V projection shape")
        self.pair_kv.weight[: self.dim].copy_(source.k.weight)
        self.pair_kv.weight[self.dim :].copy_(source.v.weight)
        self.pair_kv.bias[: self.dim].copy_(source.k.bias)
        self.pair_kv.bias[self.dim :].copy_(source.v.bias)
        self.pair_norm_k.weight.copy_(source.norm_k.weight)
        self.pair_norm_k.eps = float(source.norm_k.eps)

    def build_carrier(
        self,
        *,
        rgb_query_rope: torch.Tensor,
        rgb_key_rope: torch.Tensor,
        rgb_value: torch.Tensor,
        rgb_grid: Grid,
        action_sequence: int,
    ) -> RGBPairCarrier:
        if rgb_query_rope.ndim != 3 or rgb_query_rope.shape[-1] != self.dim:
            raise ValueError(
                f"RGB Q must be [B,S,{self.dim}], got {rgb_query_rope.shape}"
            )
        if rgb_key_rope.shape != rgb_query_rope.shape:
            raise ValueError("RGB K shape must match RGB Q")
        if rgb_value.shape != rgb_query_rope.shape:
            raise ValueError("RGB V shape must match RGB Q")
        batch, sequence, _ = rgb_query_rope.shape
        frames, height, width = (int(v) for v in rgb_grid)
        spatial = height * width
        if sequence != frames * spatial:
            raise ValueError(
                f"RGB sequence={sequence} does not match grid={rgb_grid}"
            )
        layout = self.layout_factory.pair(
            rgb_grid, int(action_sequence), rgb_query_rope.device
        )

        def frames_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                batch, frames, spatial, self.num_heads,
                self.dim // self.num_heads,
            )

        query_blocks = frames_heads(rgb_query_rope).index_select(
            1, layout.early_frames
        )
        key_blocks = frames_heads(rgb_key_rope).index_select(
            1, layout.endpoints
        )
        value_blocks = frames_heads(rgb_value).index_select(
            1, layout.endpoints
        )

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.permute(0, 1, 3, 2, 4).reshape(
                batch * layout.num_blocks,
                self.num_heads,
                spatial,
                self.dim // self.num_heads,
            )

        aligned_late = F.scaled_dot_product_attention(
            pack(query_blocks),
            pack(key_blocks),
            pack(value_blocks),
            dropout_p=0.0,
            is_causal=False,
        )
        carrier = aligned_late.reshape(
            batch,
            layout.num_blocks,
            self.num_heads,
            spatial,
            self.dim // self.num_heads,
        ).permute(0, 1, 3, 2, 4).reshape(
            batch, layout.num_blocks * spatial, self.dim
        )
        return RGBPairCarrier(
            tensor=carrier,
            rgb_grid=tuple(int(v) for v in rgb_grid),
            action_sequence=int(action_sequence),
        )

    def build_bank(self, carrier: RGBPairCarrier) -> RGBPairBank:
        layout = self.layout_factory.pair(
            carrier.rgb_grid, carrier.action_sequence, carrier.tensor.device
        )
        expected = layout.num_blocks * layout.spatial
        if carrier.tensor.shape[1:] != (expected, self.dim):
            raise ValueError(
                "RGB Pair carrier shape mismatch: "
                f"got={carrier.tensor.shape}, expected=[B,{expected},{self.dim}]"
            )
        pair_key, pair_value = self.pair_kv(carrier.tensor).chunk(2, dim=-1)
        pair_key = self.pair_norm_k(pair_key)
        pair_key = self.rope(
            pair_key,
            span=layout.pair_spans,
            anchor=layout.anchor_times,
            y=layout.y,
            x=layout.x,
            cache_key=("flow-pair", *carrier.rgb_grid, carrier.action_sequence),
        )
        return RGBPairBank(
            key=pair_key,
            value=pair_value,
            rgb_grid=carrier.rgb_grid,
            action_sequence=carrier.action_sequence,
        )

    def attend_flow(
        self,
        *,
        flow_query_pre_rope: torch.Tensor,
        flow_grid: Grid,
        bank: RGBPairBank,
    ) -> torch.Tensor:
        if flow_query_pre_rope.ndim != 3 or flow_query_pre_rope.shape[-1] != self.dim:
            raise ValueError(
                f"Flow Q must be [B,S,{self.dim}], got {flow_query_pre_rope.shape}"
            )
        spans, anchors, y, x, spatial = self.layout_factory.flow_query(
            flow_grid, bank.action_sequence, flow_query_pre_rope.device
        )
        if flow_query_pre_rope.shape[1] != spans.numel():
            raise ValueError("Flow Q sequence does not match flow_grid")
        query = self.rope(
            flow_query_pre_rope,
            span=spans,
            anchor=anchors,
            y=y,
            x=x,
            cache_key=("flow-query", *flow_grid, bank.action_sequence),
        )
        attended = F.scaled_dot_product_attention(
            _heads(query, self.num_heads),
            _heads(bank.key, self.num_heads),
            _heads(bank.value, self.num_heads),
            dropout_p=0.0,
            is_causal=False,
        ).permute(0, 2, 1, 3)
        gate = torch.tanh(self.head_gate).to(
            device=attended.device, dtype=attended.dtype
        )
        residual = (attended * gate.view(1, 1, self.num_heads, 1)).flatten(2)
        # Flow latent frame zero is a zero-flow sentinel, not a valid first-order
        # observation.  Its AMF residual is exactly zero.
        residual = torch.cat(
            [torch.zeros_like(residual[:, :spatial]), residual[:, spatial:]], dim=1
        )
        if self.record_stats:
            base = flow_query_pre_rope.detach().float()
            res = residual.detach().float()
            self._latest_stats = {
                "pair_blocks": res.new_tensor(float(bank.key.shape[1] // spatial)),
                "pair_candidates": res.new_tensor(float(bank.key.shape[1])),
                "gate_abs_mean": torch.tanh(self.head_gate.detach().float()).abs().mean(),
                "gate_abs_max": torch.tanh(self.head_gate.detach().float()).abs().max(),
                "query_rms": base.square().mean().sqrt(),
                "residual_rms": res.square().mean().sqrt(),
            }
        return residual

    def forward(
        self,
        *,
        rgb_query_rope: torch.Tensor,
        rgb_key_rope: torch.Tensor,
        rgb_value: torch.Tensor,
        flow_query_pre_rope: torch.Tensor,
        rgb_grid: Grid,
        flow_grid: Grid,
        action_sequence: int,
    ) -> tuple[torch.Tensor, RGBPairCarrier]:
        carrier = self.build_carrier(
            rgb_query_rope=rgb_query_rope,
            rgb_key_rope=rgb_key_rope,
            rgb_value=rgb_value,
            rgb_grid=rgb_grid,
            action_sequence=action_sequence,
        )
        bank = self.build_bank(carrier)
        residual = self.attend_flow(
            flow_query_pre_rope=flow_query_pre_rope,
            flow_grid=flow_grid,
            bank=bank,
        )
        return residual, carrier

    def latest_stats(self) -> dict[str, torch.Tensor]:
        return dict(self._latest_stats)


class RGBPairActionAMF(nn.Module):
    """Action-width view of a shared RGB Pair carrier."""

    schema_version = 2
    direction = "reverse"

    def __init__(
        self,
        input_dim: int,
        dim: int,
        num_heads: int,
        lags: Iterable[int] = (),
        max_position: int = 1024,
        eps: float = 1e-6,
        record_stats: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.layout_factory = _LayoutFactory(lags)
        self.rope = FactorizedDelRoPE(dim, num_heads, max_position=max_position)
        self.pair_kv = nn.Linear(input_dim, 2 * dim)
        self.pair_norm_k = _RMSNorm(dim, eps=eps)
        self.head_gate = nn.Parameter(torch.zeros(num_heads))
        self.record_stats = bool(record_stats)
        self._latest_stats: dict[str, torch.Tensor] = {}
        self.register_buffer(
            "identity",
            torch.tensor([self.schema_version, 1, -1], dtype=torch.int64),
            persistent=True,
        )

    @torch.no_grad()
    def initialize_from_cross_attention(self, source: nn.Module) -> None:
        if self.pair_kv.weight.shape != (2 * self.dim, self.input_dim):
            raise ValueError("unexpected Action Pair K/V projection shape")
        self.pair_kv.weight[: self.dim].copy_(source.k.weight)
        self.pair_kv.weight[self.dim :].copy_(source.v.weight)
        self.pair_kv.bias[: self.dim].copy_(source.k.bias)
        self.pair_kv.bias[self.dim :].copy_(source.v.bias)
        self.pair_norm_k.weight.copy_(source.norm_k.weight)
        self.pair_norm_k.eps = float(source.norm_k.eps)

    def build_bank(self, carrier: RGBPairCarrier) -> RGBPairBank:
        layout = self.layout_factory.pair(
            carrier.rgb_grid, carrier.action_sequence, carrier.tensor.device
        )
        expected = layout.num_blocks * layout.spatial
        if carrier.tensor.shape[1:] != (expected, self.input_dim):
            raise ValueError(
                "Action RGB Pair carrier shape mismatch: "
                f"got={carrier.tensor.shape}, expected=[B,{expected},{self.input_dim}]"
            )
        pair_key, pair_value = self.pair_kv(carrier.tensor).chunk(2, dim=-1)
        pair_key = self.pair_norm_k(pair_key)
        pair_key = self.rope(
            pair_key,
            span=layout.pair_spans,
            anchor=layout.anchor_times,
            y=layout.y,
            x=layout.x,
            cache_key=("action-pair", *carrier.rgb_grid, carrier.action_sequence),
        )
        return RGBPairBank(
            key=pair_key,
            value=pair_value,
            rgb_grid=carrier.rgb_grid,
            action_sequence=carrier.action_sequence,
        )

    def attend_bank(
        self,
        *,
        action_query_pre_rope: torch.Tensor,
        bank: RGBPairBank,
        query_start: int = 1,
    ) -> torch.Tensor:
        if action_query_pre_rope.ndim != 3 or action_query_pre_rope.shape[-1] != self.dim:
            raise ValueError(
                f"Action Q must be [B,S,{self.dim}], got {action_query_pre_rope.shape}"
            )
        if not 0 <= query_start < action_query_pre_rope.shape[1]:
            raise ValueError(f"invalid Action Pair query_start={query_start}")
        predicted = action_query_pre_rope[:, query_start:]
        if predicted.shape[1] != bank.action_sequence:
            raise ValueError(
                "Action Pair query horizon mismatch: "
                f"query={predicted.shape[1]}, bank={bank.action_sequence}"
            )
        positions = torch.arange(
            1,
            predicted.shape[1] + 1,
            dtype=torch.long,
            device=predicted.device,
        )
        zeros = torch.zeros_like(positions)
        query = self.rope(
            predicted,
            span=zeros,
            anchor=positions,
            y=zeros,
            x=zeros,
            cache_key=("action-query", predicted.shape[1]),
        )
        attended = F.scaled_dot_product_attention(
            _heads(query, self.num_heads),
            _heads(bank.key, self.num_heads),
            _heads(bank.value, self.num_heads),
            dropout_p=0.0,
            is_causal=False,
        ).permute(0, 2, 1, 3)
        gate = torch.tanh(self.head_gate).to(
            device=attended.device, dtype=attended.dtype
        )
        residual = (attended * gate.view(1, 1, self.num_heads, 1)).flatten(2)
        if query_start:
            residual = torch.cat(
                [
                    torch.zeros_like(action_query_pre_rope[:, :query_start]),
                    residual,
                ],
                dim=1,
            )
        if self.record_stats:
            query_raw = predicted.detach().float()
            res = residual[:, query_start:].detach().float()
            self._latest_stats = {
                "pair_blocks": res.new_tensor(
                    float(bank.key.shape[1] // (bank.rgb_grid[1] * bank.rgb_grid[2]))
                ),
                "pair_candidates": res.new_tensor(float(bank.key.shape[1])),
                "gate_abs_mean": torch.tanh(self.head_gate.detach().float()).abs().mean(),
                "gate_abs_max": torch.tanh(self.head_gate.detach().float()).abs().max(),
                "query_rms": query_raw.square().mean().sqrt(),
                "residual_rms": res.square().mean().sqrt(),
            }
        return residual

    def forward(
        self,
        *,
        action_query_pre_rope: torch.Tensor,
        carrier: RGBPairCarrier,
        query_start: int = 1,
    ) -> torch.Tensor:
        return self.attend_bank(
            action_query_pre_rope=action_query_pre_rope,
            bank=self.build_bank(carrier),
            query_start=query_start,
        )

    def latest_stats(self) -> dict[str, torch.Tensor]:
        return dict(self._latest_stats)


def attach_rgb_pair_flow_amf(
    dit: nn.Module,
    *,
    lags: Iterable[int] = (),
    record_stats_layers: Iterable[int] = (0,),
) -> None:
    """Attach one initialized Flow AMF module to every VideoDiT block."""

    blocks = list(dit.blocks)
    stats_layers = {
        index if index >= 0 else len(blocks) + index
        for index in record_stats_layers
    }
    for index, block in enumerate(blocks):
        existing = getattr(block, "rgb_pair_flow_amf", None)
        if existing is not None:
            if not isinstance(existing, RGBPairFlowAMF):
                raise TypeError("block.rgb_pair_flow_amf has an unexpected type")
            continue
        source = block.self_attn
        # Adapter construction must not advance the global RNG.  Otherwise an
        # AMF arm built from Wan-base would start its subsequently-created
        # Action Expert from different random weights than the matched
        # baseline, despite using the same experiment seed.
        with torch.random.fork_rng(devices=[]):
            module = RGBPairFlowAMF(
                dim=int(source.dim),
                num_heads=int(source.num_heads),
                lags=lags,
                eps=float(source.norm_k.eps),
                record_stats=index in stats_layers,
            ).to(device=source.k.weight.device, dtype=source.k.weight.dtype)
        module.initialize_from_self_attention(source)
        block.add_module("rgb_pair_flow_amf", module)


def has_rgb_pair_flow_amf(dit: nn.Module) -> bool:
    blocks = list(dit.blocks)
    return bool(blocks) and all(
        isinstance(getattr(block, "rgb_pair_flow_amf", None), RGBPairFlowAMF)
        for block in blocks
    )
