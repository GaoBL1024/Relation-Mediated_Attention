"""Physical interval tactile-to-vision relation refinement.

Stage-1 carriers are reused, never recomputed here. Select temporal PAIRS before
expanding their spatial/head slots. A compact single-head bridge preserves the
128-D tactile carrier representation; the original 24-head action readout stays
unchanged. Only Q/K rotate, on separate span/end subspaces. No learned score or
success outcome participates in selection.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
try:
    from torch.nn.attention.flex_attention import flex_attention
except ImportError:
    flex_attention = None


@dataclass(frozen=True)
class BridgeConfig:
    span_window_seconds: float | None = 0.18
    end_window_seconds: float | None = 0.18
    reference_seconds: float = 0.18

    def __post_init__(self):
        for value in (self.span_window_seconds, self.end_window_seconds):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("Interval windows must be finite nonnegative seconds or None")
        if not math.isfinite(self.reference_seconds) or self.reference_seconds <= 0:
            raise ValueError("reference_seconds must be finite and positive")


@dataclass(frozen=True)
class BridgeGeometry:
    config: BridgeConfig
    direction: str
    batch: int
    visual_pairs: int
    tactile_pairs: int
    patches: int
    slots: int
    qids: torch.Tensor
    kids: torch.Tensor
    qvalid: torch.Tensor
    allowed: torch.Tensor
    qphase: tuple
    kphase: tuple
    audit: dict


def _phase(coords, width):
    frequency = 10000.0 ** (-torch.arange(0, width, 2, device=coords.device,
                                         dtype=torch.float32) / width)
    angle = coords[..., None] * frequency
    return angle.cos(), angle.sin()


def rotate_intervals(x, phases):
    """x [B,pairs,slots,D]; FP32 phases broadcast over slots, never values."""
    out = []
    for part, (cos, sin) in zip(x.chunk(2, -1), phases):
        a, b = part.float().unflatten(-1, (-1, 2)).unbind(-1)
        out.append(torch.stack((a*cos[:, :, None]-b*sin[:, :, None],
                                a*sin[:, :, None]+b*cos[:, :, None]), -1).flatten(-2).to(x.dtype))
    return torch.cat(out, -1)


def _pack_ids(mask, bucket=False, fixed=False):
    """Ascending IDs with bounded compile shapes, never truncated selections."""
    count = int(mask.sum(-1).max().item())
    if count:
        if fixed:
            count=mask.shape[1]
        elif bucket:
            count=min(mask.shape[1],max(16,2**(count-1).bit_length()))
    ids = torch.arange(mask.shape[1], device=mask.device)[None].expand_as(mask)
    packed = ids.masked_fill(~mask, mask.shape[1]).sort(-1).values[:, :count]
    valid = packed < mask.shape[1]
    return packed.clamp_max(max(0, mask.shape[1]-1)), valid


class IntervalTactileVisionBridge(nn.Module):
    def __init__(self, visual_dim, carrier_dim, *, config=None, seed=734000, direction="forward"):
        super().__init__()
        if direction not in ("forward", "reverse"):
            raise ValueError(direction)
        self.direction = direction
        self.config = BridgeConfig(**(config or {}))
        if carrier_dim % 4:
            raise ValueError("Carrier dimension must split into two even RoPE subspaces")
        self.carrier_dim = carrier_dim
        # A separate RNG stream: enabling the bridge cannot perturb base weights.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.q = nn.Linear(carrier_dim, carrier_dim, bias=False)
            self.kv = nn.Linear(visual_dim, 2*carrier_dim, bias=False)
            self.out = nn.Linear(carrier_dim, carrier_dim, bias=False)
            self.gamma = nn.Parameter(torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def prepare_geometry(self, video_times, tactile_times, tactile_valid, vi, vj, ti, tj,
                         *, patches, slots):
        cfg = self.config
        # Shared t0. Physical clocks only, no diffusion timestep or token index.
        origin = video_times[:, :1]
        vs = video_times[:, vi]-video_times[:, vj]
        ve = video_times[:, vi]-origin
        ts = tactile_times[:, ti]-tactile_times[:, tj]
        te = tactile_times[:, ti]-origin
        # Keep signed Q-minus-K spans and the Q endpoint in BOTH branches.
        # Reverse uses early Q / late K,V, so its valid spans are negative.
        orientation = 1 if self.direction == "forward" else -1
        vm = orientation*vs > 1e-7*cfg.reference_seconds
        tm = (orientation*ts > 1e-7*cfg.reference_seconds) & tactile_valid[:, ti].bool() & tactile_valid[:, tj].bool()
        match = tm[:, :, None] & vm[:, None, :]
        # Float32 timestamp arithmetic tolerance, in physical units.
        tol = 1e-5*cfg.reference_seconds  # 1.8 us at native scale, far below 4 ms physics ticks
        if cfg.span_window_seconds is not None:
            match &= (ts[:, :, None]-vs[:, None, :]).abs() <= cfg.span_window_seconds+tol
        if cfg.end_window_seconds is not None:
            match &= (te[:, :, None]-ve[:, None, :]).abs() <= cfg.end_window_seconds+tol
        qids, qvalid = _pack_ids(match.any(-1),bucket=True)
        kids, kvalid = _pack_ids(match.any(-2),fixed=True)
        batch = video_times.shape[0]
        batch_ids = torch.arange(batch, device=video_times.device)[:, None, None]
        allowed = match[batch_ids, qids[:, :, None], kids[:, None, :]]
        allowed &= qvalid[:, :, None] & kvalid[:, None, :]
        phases = lambda s, e, ids: tuple(_phase(x.gather(1, ids)/cfg.reference_seconds,
                                               self.carrier_dim//2) for x in (s, e))
        audit = dict(selected_tactile_pairs=qvalid.sum(-1).tolist(),
                     selected_visual_pairs=kvalid.sum(-1).tolist(),
                     matched_pair_edges=match.sum((1, 2)).tolist(),
                     total_tactile_pairs=ti.numel(), total_visual_pairs=vi.numel(),
                     query_tokens=qids.shape[1]*slots, key_tokens=kids.shape[1]*patches,
                     active_query_tokens=(qvalid.sum(-1)*slots).tolist(),
                     padded_query_pair_capacity=qids.shape[1],
                     span_window_seconds=cfg.span_window_seconds,
                     end_window_seconds=cfg.end_window_seconds,
                     selection="physical_signed_span_and_query_endpoint_seconds", bridge_heads=1,
                     direction=self.direction, span="t_Q-t_K", endpoint="t_Q-t0")
        return BridgeGeometry(cfg, self.direction, batch, vi.numel(), ti.numel(), patches, slots,
                              qids, kids, qvalid, allowed,
                              phases(ts, te, qids), phases(vs, ve, kids), audit)

    def forward(self, visual, tactile, geometry, use_flex=False):
        """Return refined [B,Pt*slots,D]; unselected carriers are unchanged."""
        g = geometry
        b, _, d = tactile.shape
        if g.qids.shape[1] == 0:
            # Keep all parameters in the graph for empty-case DDP batches.
            zero = sum(p.reshape(-1)[0].float()*0 for p in self.parameters())
            return tactile + zero.to(tactile.dtype)
        batch = torch.arange(b, device=tactile.device)[:, None]
        tc = tactile.reshape(b, g.tactile_pairs, g.slots, d)[batch, g.qids]
        vc = visual.reshape(b, g.visual_pairs, g.patches, -1)[batch, g.kids]
        q = rotate_intervals(self.q(tc), g.qphase)
        k, v = self.kv(vc).chunk(2, -1)
        k = rotate_intervals(k, g.kphase)  # V intentionally unchanged.
        query,key,value=(x.flatten(1,2)[:,None] for x in (q,k,v))
        if use_flex:
            allowed=g.allowed
            def score_mod(score,batch,head,qi,ki):
                return torch.where(allowed[batch,qi//g.slots,ki//g.patches],score,float('-inf'))
            h=flex_attention(query,key,value,score_mod=score_mod)[:,0]
        else:
            mask = g.allowed.repeat_interleave(g.slots, 1).repeat_interleave(g.patches, 2)
            h = F.scaled_dot_product_attention(query,key,value,attn_mask=mask[:, None])[:, 0]
        update = self.out(h).reshape(b, g.qids.shape[1], g.slots, d)
        update = update * self.gamma.float().tanh().to(update.dtype)
        update = update * g.qvalid[:, :, None, None]
        # Padded IDs may repeat, but their increments are exactly zero.
        dest = g.qids[:, :, None, None].expand_as(update)
        delta = torch.zeros_like(tactile).reshape(b, g.tactile_pairs, g.slots, d)
        delta = delta.scatter_add(1, dest, update)
        return tactile + delta.flatten(1, 2).to(tactile.dtype)
