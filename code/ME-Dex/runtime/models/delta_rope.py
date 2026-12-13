"""Forward physical-time relations with an optional tactile-to-vision bridge.

Geometry is prepared once per joint model evaluation, outside layer checkpoint
closures. Temporal phases are stored per pair, not repeated over its slots.
Disabling the bridge preserves the v1.14 parameter layout and computation.
Enabling it adds zero-gated tactile relation refinement before the original
action readout. The original carrier budget and joint softmax remain intact.
No persistent cache depends on tensor addresses or shapes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

import torch
from torch import nn
from torch.nn import functional as F
from .interval_bridge import IntervalTactileVisionBridge
try:
    from torch.nn.attention.flex_attention import flex_attention
except ImportError:
    flex_attention = None


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def _phase(position, width):
    inv = 10000.0 ** (-torch.arange(0, width, 2, device=position.device, dtype=torch.float32) / width)
    angle = position[..., None] * inv
    return angle.cos(), angle.sin()


def _rotate_part(part, phase):
    if phase is None:
        return part  # Known zero coordinate: preserve the identity subspace.
    cos, sin = phase
    a, b = part.float().unflatten(-1, (-1, 2)).unbind(-1)
    # Cast each axis before concatenation; do not retain a full FP32 bank.
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(part.dtype)


def rotate_coordinates(x, coordinates, splits=(24, 24, 40, 40)):
    """Compatibility helper for arbitrary [B,H,L,D] coordinate rotations."""
    if (len(splits) != 4 or any(w <= 0 or w % 2 for w in splits)
            or sum(splits) != x.shape[-1] or coordinates.dtype != torch.float32
            or coordinates.shape != (x.shape[0], x.shape[2], 4)):
        raise ValueError("Invalid RoPE dimensions or non-FP32 coordinates")
    return torch.cat([
        _rotate_part(part, _phase(position[:, None], width))
        for part, position, width in zip(x.split(splits, -1), coordinates.unbind(-1), splits)
    ], -1)


@dataclass(frozen=True)
class RelationGeometry:
    batch: int
    grid: tuple[int, int, int]
    tactile_frames: int
    heads: int
    splits: tuple[int, ...]
    direction: str
    reference_seconds: float
    vi: torch.Tensor
    vj: torch.Tensor
    ti: torch.Tensor
    tj: torch.Tensor
    visual_phases: tuple
    tactile_phases: tuple
    query_phases: tuple
    bias: torch.Tensor
    bf16_bias: torch.Tensor
    bridge: object = None


class DeltaRelationAttention(nn.Module):
    def __init__(self, native_attention, direction, *, reference_seconds=0.18,
                 seed=420420, splits=(24, 24, 40, 40), execution_mode=None,
                 interval_bridge=None):
        super().__init__()
        if direction not in ("forward", "reverse"):
            raise ValueError(direction)
        self.direction = direction
        self.heads = native_attention.num_heads
        self.head_dim = native_attention.head_dim
        self.dim = self.heads * self.head_dim
        self.splits = tuple(splits)
        self.reference_seconds = float(reference_seconds)
        self.execution_mode = execution_mode or os.environ.get("MEDEX_DELTA_EXECUTION", "auto")
        if self.execution_mode not in ("auto", "eager", "compiled_sdpa", "compiled_flex"):
            raise ValueError("Unknown Delta execution mode")
        if (len(splits) != 4 or any(w <= 0 or w % 2 for w in splits)
                or sum(splits) != self.head_dim):
            raise ValueError("Four positive even axis widths must sum to head dimension")
        if not math.isfinite(self.reference_seconds) or self.reference_seconds <= 0:
            raise ValueError("reference_seconds must be finite and positive")
        # Preserve both parameter order and independent RNG of old checkpoints.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.visual_k = nn.Linear(self.dim, self.dim, bias=native_attention.k.bias is not None)
            self.visual_v = nn.Linear(self.dim, self.dim, bias=native_attention.v.bias is not None)
            self.visual_knorm = RMSNorm(self.dim, native_attention.eps)
            self.tactile_kv = nn.Linear(self.head_dim, 2 * self.dim)
            self.tactile_knorm = RMSNorm(self.head_dim)
            self.gamma = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.copy_visual_initialization(native_attention)
        self.relation_bridge = None
        if interval_bridge is not None:
            self.relation_bridge = IntervalTactileVisionBridge(
                self.dim, self.head_dim, config=interval_bridge, seed=seed+734000, direction=direction)
        self.last_audit = {}

    @torch.no_grad()
    def copy_visual_initialization(self, native_attention):
        self.visual_k.load_state_dict(native_attention.k.state_dict())
        self.visual_v.load_state_dict(native_attention.v.state_dict())
        self.visual_knorm.load_state_dict(native_attention.norm_k.state_dict())

    def _endpoints(self, length, device):
        # Keep v1.12's triu order for numerical/checkpoint continuation parity.
        early, late = torch.triu_indices(length, length, offset=1, device=device)
        return (late, early) if self.direction == "forward" else (early, late)

    def _pair_coordinates(self, times, valid, qi, ki):
        span = (times[:, qi] - times[:, ki]) / self.reference_seconds
        anchor = times[:, qi] / self.reference_seconds
        chronological = span if self.direction == "forward" else -span
        pair_valid = valid[:, qi] & valid[:, ki] & (chronological > 1e-7)
        return span, anchor, pair_valid

    def _coordinates(self, times, valid, qi, ki, slots, spatial=None):
        """Compatibility/diagnostic helper; the hot path uses compact phases."""
        span, anchor, pair_valid = self._pair_coordinates(times, valid, qi, ki)
        c = torch.stack((span, anchor, torch.zeros_like(span), torch.zeros_like(span)), -1)
        c = c[:, :, None, :].expand(-1, -1, slots, -1).clone()
        if spatial is not None:
            c[..., 2:] = spatial[None, None]
        return c.flatten(1, 2).float(), pair_valid.repeat_interleave(slots, 1)

    @torch.no_grad()
    def prepare_geometry(self, *, video_times, tactile_times, action_times,
                         tactile_valid, grid_sizes):
        """Validate once, then share immutable metadata across all MoT layers.

        Rebuild for each training evaluation or inference denoising sequence;
        no shape-only cache can silently
        reuse another sample's physical clock. Timestamps are metadata, not
        differentiable inputs. Non-finite clocks are rejected before RoPE.
        """
        times = (video_times, tactile_times, action_times)
        if any(t.dtype != torch.float32 or t.ndim != 2 or t.requires_grad for t in times):
            raise ValueError("Physical timestamps must be non-differentiable FP32 [B,T]")
        b = video_times.shape[0]
        device = video_times.device
        if (grid_sizes.shape != (b, 3) or b == 0
                or any(t.device != device or t.shape[0] != b for t in times)
                or tactile_valid.shape != tactile_times.shape or tactile_valid.device != device):
            raise ValueError("Time/grid batch, device or validity alignment mismatch")
        frames, rows, cols = map(int, grid_sizes[0].tolist())
        if (min(frames, rows, cols) < 1 or video_times.shape != (b, frames)
                or tactile_times.shape[1] < 1 or action_times.shape != (b, 16)):
            raise ValueError("Time/token alignment mismatch")
        # One validation synchronization, once per velocity evaluation.
        finite = torch.stack([torch.isfinite(t).all() for t in times]).all()
        uniform = (grid_sizes == grid_sizes[0:1]).all().to(device)
        if not (finite & uniform).item():
            raise ValueError("Physical timestamps must be finite and grids uniform")
        vi, vj = self._endpoints(frames, device)
        ti, tj = self._endpoints(tactile_times.shape[1], device)
        vs, va, vm = self._pair_coordinates(video_times, torch.ones_like(video_times, dtype=torch.bool), vi, vj)
        ts, ta, tm = self._pair_coordinates(tactile_times, tactile_valid.bool(), ti, tj)
        temporal = lambda span, anchor: (
            _phase(span[:, None, :, None], self.splits[0]),
            _phase(anchor[:, None, :, None], self.splits[1]),
        )
        yy, xx = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
        spatial = tuple(_phase(p.reshape(1, 1, 1, -1).float(), w)
                        for p, w in zip((yy, xx), self.splits[2:]))
        vm = vm.repeat_interleave(rows * cols, 1)
        tm = tm.repeat_interleave(2 * self.heads, 1)
        def count_bias(mask):
            return (-mask.sum(1, keepdim=True).clamp_min(1).float().log()).expand_as(mask).masked_fill(~mask, float("-inf"))
        bias = torch.cat((count_bias(vm), count_bias(tm)), 1)[:, None, None]
        bridge = None if self.relation_bridge is None else self.relation_bridge.prepare_geometry(
            video_times, tactile_times, tactile_valid, vi, vj, ti, tj,
            patches=rows*cols, slots=2*self.heads)
        return RelationGeometry(
            b, (frames, rows, cols), tactile_times.shape[1], self.heads,
            self.splits, self.direction, self.reference_seconds, vi, vj, ti, tj,
            temporal(vs, va) + spatial, temporal(ts, ta) + (None, None),
            (None, _phase((action_times / self.reference_seconds)[:, None], self.splits[1]), None, None),
            bias, bias[:, 0, 0].to(torch.bfloat16), bridge,
        )

    def _rotate_bank(self, x, phases, pairs, slots):
        x = x.unflatten(2, (pairs, slots))
        return torch.cat([_rotate_part(part, phase)
                          for part, phase in zip(x.split(self.splits, -1), phases)], -1).flatten(2, 3)

    def forward(self, vq, vk, vv, tq, tk, tv, aq, *, video_times, tactile_times,
                action_times, tactile_valid, grid_sizes, geometry=None):
        if geometry is None:
            geometry = self.prepare_geometry(
                video_times=video_times, tactile_times=tactile_times, action_times=action_times,
                tactile_valid=tactile_valid, grid_sizes=grid_sizes)
        g = geometry
        b, _, h, d = vq.shape
        frames, rows, cols = g.grid
        patches, slots = rows * cols, 2 * h
        if ((g.batch, g.heads, g.splits, g.direction, g.reference_seconds)
                != (b, self.heads, self.splits, self.direction, self.reference_seconds)
                or (h, d) != (self.heads, self.head_dim) or g.bias.device != aq.device
                or any(x.shape != (b, frames * patches, h, d) for x in (vq, vk, vv))
                or any(x.shape != (b, g.tactile_frames * 2, h, d) for x in (tq, tk, tv))
                or aq.shape != (b, 21, h, d)):
            raise ValueError("Prepared geometry does not match attention inputs")
        if ((self.relation_bridge is None) != (g.bridge is None)
                or (g.bridge is not None and (g.bridge.config != self.relation_bridge.config
                                             or g.bridge.direction != self.direction))):
            raise ValueError("Prepared bridge geometry does not match configuration")
        accelerated = vv.is_cuda and vv.dtype == torch.bfloat16 and d == 128
        mode = self.execution_mode
        if mode == "auto":
            mode = "compiled_flex" if accelerated and flex_attention is not None else "eager"
        if mode != "eager" and not accelerated:
            raise ValueError("Compiled Delta requires CUDA BF16 values and head_dim=128")
        if mode == "compiled_flex" and flex_attention is None:
            raise RuntimeError("FlexAttention is unavailable; select eager explicitly")
        self.last_audit = {
            "video_carriers": g.vi.numel() * patches, "tactile_carriers": g.ti.numel() * slots,
            "stage1_tactile_softmax_keys": slots, "direction": self.direction,
            "timestamp_dtype": str(video_times.dtype), "geometry": "shared_compact_phases",
            "execution_mode": mode,
            "interval_bridge": None if g.bridge is None else g.bridge.audit,
        }
        args = (self, vq, vk, vv, tq, tk, tv, aq, g, mode == "compiled_flex")
        if mode == "eager":
            return DeltaRelationAttention._forward_impl(*args)
        # A shared compiled function keeps the original nn.Module and parameter
        # names. There is no _orig_mod wrapper or extra optimizer parameter.
        return _compiled_relation(*args)

    def _forward_impl(self, vq, vk, vv, tq, tk, tv, aq, g, use_flex):
        b, _, h, d = vq.shape
        frames, rows, cols = g.grid
        patches, slots = rows * cols, 2 * h
        def vp(x, ids):
            return x.reshape(b, frames, patches, h, d)[:, ids].permute(0, 1, 3, 2, 4).flatten(0, 1)
        visual = F.scaled_dot_product_attention(vp(vq, g.vi).to(vv.dtype), vp(vk, g.vj).to(vv.dtype), vp(vv, g.vj))
        visual = visual.reshape(b, g.vi.numel(), h, patches, d).permute(0, 1, 3, 2, 4).flatten(1, 2).flatten(-2)
        vkeys = self.visual_knorm(self.visual_k(visual)).unflatten(-1, (h, d)).transpose(1, 2)
        vvalues = self.visual_v(visual).unflatten(-1, (h, d)).transpose(1, 2)
        def tp(x, ids):
            return x.reshape(b, g.tactile_frames, slots, d)[:, ids].flatten(0, 1).unsqueeze(1)
        tactile = F.scaled_dot_product_attention(tp(tq, g.ti).to(tv.dtype), tp(tk, g.tj).to(tv.dtype), tp(tv, g.tj))
        tactile = tactile.reshape(b, g.ti.numel() * slots, d)
        if self.relation_bridge is not None:
            tactile = self.relation_bridge(visual, tactile, g.bridge, use_flex=use_flex)
        tkeys, tvalues = self.tactile_kv(tactile).chunk(2, -1)
        tkeys = self.tactile_knorm(tkeys.unflatten(-1, (h, d))).transpose(1, 2)
        tvalues = tvalues.unflatten(-1, (h, d)).transpose(1, 2)
        keys = torch.cat((
            self._rotate_bank(vkeys, g.visual_phases, g.vi.numel(), patches),
            self._rotate_bank(tkeys, g.tactile_phases, g.ti.numel(), slots),
        ), 2)
        values = torch.cat((vvalues, tvalues), 2)
        query = torch.cat([
            _rotate_part(part, phase)
            for part, phase in zip(aq[:, 1:17].transpose(1, 2).split(self.splits, -1), g.query_phases)
        ], -1).to(values.dtype)
        # Exactly one joint softmax and the original per-modality count prior.
        # PyTorch SDPA returns zero for fully masked rows (covered by tests).
        if use_flex:
            # SDPA autocast rounds its additive mask to BF16 in the reference.
            # Prepare this small tensor outside compilation so fusion cannot
            # elide that rounding and shift the relative modality prior.
            bias = g.bf16_bias
            def score_mod(score, batch, head, qindex, kindex):
                return score + bias[batch, kindex]
            relation = flex_attention(query, keys.to(values.dtype), values, score_mod=score_mod)
        else:
            relation = F.scaled_dot_product_attention(query, keys.to(values.dtype), values, attn_mask=g.bias)
        gated = relation.transpose(1, 2) * self.gamma.float().tanh()[None, None, :, None]
        out = torch.cat((torch.zeros_like(aq[:, :1]), gated.to(aq.dtype), torch.zeros_like(aq[:, 17:])), 1)
        return out


# Lazy compilation: no GPU kernels or RNG are consumed at construction.
# Different batch/grad/dtype layouts specialize independently; layers reuse code.
_compiled_relation = torch.compile(
    DeltaRelationAttention._forward_impl, fullgraph=True, dynamic=False,
)
