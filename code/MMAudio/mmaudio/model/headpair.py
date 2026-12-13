"""Head-slot carriers; native MMAudio Stage-1 QKV, physical-time Stage-2 RoPE.

No head-index positional embedding. All seven carriers of a frame pair share
one interval. The original backbone attention and its RoPE are unchanged.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class HeadPairGeometry:
    early: torch.Tensor
    late: torch.Tensor
    span: torch.Tensor
    anchor: torch.Tensor
    query_time: torch.Tensor
    valid: torch.Tensor


def make_headpair_geometry(clip, clip_pts, audio_pts, video_valid, lags, reference_seconds):
    if clip_pts is None or audio_pts is None:
        raise ValueError('Head-pair attention requires measured video/audio timestamps')
    if clip_pts.shape != clip.shape[:2] or audio_pts.ndim != 2 or audio_pts.shape[0] != clip.shape[0]:
        raise ValueError('Timestamp dimensions disagree with features')
    if reference_seconds <= 0 or len(lags) != len(set(lags)):
        raise ValueError('Invalid physical time unit or duplicate lags')
    pairs = [(a, a + lag) for lag in lags for a in range(clip.shape[1] - lag)]
    if not pairs or any(lag <= 0 or lag >= clip.shape[1] for lag in lags):
        raise ValueError('Lags must lie strictly within the video sequence')
    early = torch.tensor([a for a, _ in pairs], device=clip.device)
    late = torch.tensor([b for _, b in pairs], device=clip.device)
    ta, tb = clip_pts.float()[:, early], clip_pts.float()[:, late]
    tc = audio_pts.float()
    valid = torch.isfinite(ta) & torch.isfinite(tb) & (tb > ta)
    valid = valid & torch.isfinite(tc).all(dim=1, keepdim=True)
    if video_valid is not None:
        valid = valid & video_valid.bool()[:, None]
    origin = tc[:, :1]
    # Invalid geometry must be finite BEFORE RoPE; masking NaN scores is too late.
    span = torch.where(valid, (tb - ta) / reference_seconds, 0.)
    anchor = torch.where(valid, (tb - origin) / reference_seconds, 0.)
    query_time = torch.nan_to_num((tc - origin) / reference_seconds)
    return HeadPairGeometry(early, late, span, anchor, query_time, valid)


def rotate(x, position, inv_freq):
    """Adjacent channel pairs; position already includes broadcast dimensions."""
    phase = position.float()[..., None] * inv_freq
    real, imag = x.float()[..., 0::2], x.float()[..., 1::2]
    cos, sin = phase.cos(), phase.sin()
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2).to(x.dtype)


class HeadPairAttention(nn.Module):
    def __init__(self, hidden_dim, heads, carrier_direction="forward"):
        if carrier_direction not in {"forward", "reverse"}:
            raise ValueError("carrier_direction must be forward or reverse")
        self.carrier_direction = carrier_direction
        super().__init__()
        self.heads, self.dim = heads, hidden_dim // heads
        if self.dim % 4:
            raise ValueError('Each of the two RoPE axes requires an even width')
        self.kv = nn.Linear(self.dim, 2 * hidden_dim, bias=True)
        self.k_norm = nn.RMSNorm(self.dim)
        self.head_gate = nn.Parameter(torch.zeros(heads))
        axis = self.dim // 2
        self.register_buffer('inv_freq', 10000. ** (-torch.arange(0, axis, 2).float() / axis), persistent=False)

    def carrier(self, video_qkv, geometry):
        # Input is EXACTLY the native clip Q/K after its RMSNorm+RoPE, and native V.
        # Head slots become the 7-token sequence; the computational head count is 1.
        q, k, v = video_qkv
        batch = q.shape[0]
        pairs = geometry.early.numel()
        def pack(x, indices):
            return x.index_select(2, indices).permute(0, 2, 1, 3).reshape(
                batch * pairs, 1, self.heads, self.dim).contiguous()
        query_endpoint, source_endpoint = geometry.late, geometry.early
        if self.carrier_direction == "reverse":
            query_endpoint, source_endpoint = source_endpoint, query_endpoint
        out = F.scaled_dot_product_attention(pack(q, query_endpoint),
                                            pack(k, source_endpoint),
                                            pack(v, source_endpoint), dropout_p=0., is_causal=False)
        return out.reshape(batch, pairs, self.heads, self.dim)

    def read(self, audio_query, carrier, geometry):
        batch, pairs, slots, _ = carrier.shape
        key, value = self.kv(carrier).chunk(2, -1)
        # Every audio head sees ALL carrier slots, not only its same-index slot.
        key = self.k_norm(key.reshape(batch, pairs, slots, self.heads, self.dim).permute(0, 3, 1, 2, 4))
        value = value.reshape(batch, pairs * slots, self.heads, self.dim).transpose(1, 2)
        ks, ke = key.chunk(2, -1)
        key = torch.cat((rotate(ks, geometry.span[:, None, :, None], self.inv_freq),
                         rotate(ke, geometry.anchor[:, None, :, None], self.inv_freq)), -1)
        key = key.flatten(2, 3)
        qs, qe = audio_query.chunk(2, -1)
        query = torch.cat((qs, rotate(qe, geometry.query_time[:, None], self.inv_freq)), -1)
        # One zero fallback only for entirely missing/dropped visual conditioning.
        key = torch.cat((key, torch.zeros_like(key[:, :, :1])), 2)
        value = torch.cat((value, torch.zeros_like(value[:, :, :1])), 2)
        mask = geometry.valid.repeat_interleave(slots, dim=1)
        mask = torch.cat((mask, ~mask.any(1, keepdim=True)), 1)
        result = F.scaled_dot_product_attention(query.contiguous(), key.contiguous(), value.contiguous(),
                                                attn_mask=mask[:, None, None], dropout_p=0., is_causal=False)
        result = result * self.head_gate.tanh().to(result.dtype)[None, :, None, None]
        return result.transpose(1, 2).flatten(2)

    def forward(self, audio_query, video_qkv, geometry):
        return self.read(audio_query, self.carrier(video_qkv, geometry), geometry)
