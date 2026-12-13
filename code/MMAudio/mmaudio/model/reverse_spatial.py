"""MMAudio adaptation of FastWAM's two-stage reverse carrier.

Version reverse-spatial-v1: 4x4 frozen CLIP regions per frame, 185 pairs,
12/12/20/20 head axes. This is an adaptation, not the LIBERO checkpoint.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mmaudio.model.delta_rope import rotate_axis


@dataclass
class SpatialRelations:
    features: torch.Tensor  # B,T,S,D, projected using the shared clip input stem
    clip_pts: torch.Tensor
    audio_pts: torch.Tensor
    valid: torch.Tensor
    reference_seconds: float = 0.032


class ReverseSpatialAttention(nn.Module):
    def __init__(self, hidden_dim, heads, lags=(1, 2, 4), grid=4):
        super().__init__()
        self.heads, self.dim, self.grid = heads, hidden_dim // heads, grid
        self.lags = tuple(lags)
        self.spatial_dim = 2 * (self.dim // 6)
        self.temporal_dim = self.dim - 2 * self.spatial_dim
        if self.temporal_dim % 4:
            raise ValueError('Temporal channels must split into two even axes')
        self.axis_dim = self.temporal_dim // 2
        self.kv = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        self.k_norm = nn.RMSNorm(self.dim)
        self.head_gate = nn.Parameter(torch.zeros(heads))

    @torch.no_grad()
    def initialize_from_clip(self, attention):
        # MMAudio interleaves Q,K,V per channel: [head, channel, qkv].
        w = attention.qkv.weight.reshape(self.heads, self.dim, 3, -1)
        b = attention.qkv.bias.reshape(self.heads, self.dim, 3)
        self.kv.weight.copy_(torch.cat((w[:, :, 1].flatten(0, 1),
                                       w[:, :, 2].flatten(0, 1)), 0))
        self.kv.bias.copy_(torch.cat((b[:, :, 1].flatten(), b[:, :, 2].flatten())))
        self.k_norm.load_state_dict(attention.k_norm.state_dict())
        self.k_norm.eps = attention.k_norm.eps

    def geometry(self, rel):
        batch, frames, spatial, _ = rel.features.shape
        if spatial != self.grid ** 2 or spatial <= 1:
            raise ValueError('Reverse carrier requires a non-degenerate spatial bank')
        pairs = [(a, a + lag) for lag in self.lags for a in range(frames - lag)]
        a = torch.tensor([p[0] for p in pairs], device=rel.features.device)
        b = torch.tensor([p[1] for p in pairs], device=rel.features.device)
        ta, tb = rel.clip_pts[:, a], rel.clip_pts[:, b]
        valid = torch.isfinite(ta) & torch.isfinite(tb) & (tb > ta) & rel.valid[:, None]
        origin = rel.audio_pts[:, :1]
        span = (ta - tb) / rel.reference_seconds
        anchor = (ta - origin) / rel.reference_seconds
        query_time = (rel.audio_pts - origin) / rel.reference_seconds
        yy, xx = torch.meshgrid(torch.arange(self.grid, device=a.device),
                                torch.arange(self.grid, device=a.device), indexing='ij')
        y = yy.flatten().float()[None].expand(batch, -1)
        x = xx.flatten().float()[None].expand(batch, -1)
        return a, b, span, anchor, query_time, valid, y, x

    def video_rope(self, value, time, y, x):
        tpart, ypart, xpart = value.split((self.temporal_dim, self.spatial_dim,
                                         self.spatial_dim), -1)
        return torch.cat((rotate_axis(tpart, time), rotate_axis(ypart, y),
                          rotate_axis(xpart, x)), -1)

    def forward(self, audio_query, video_qkv, rel):
        batch, frames, spatial, hidden = rel.features.shape
        a, b, span, anchor, query_time, valid, y, x = self.geometry(rel)
        pairs = a.numel()
        frame_time = ((rel.clip_pts - rel.audio_pts[:, :1]) / rel.reference_seconds)
        frame_time = frame_time.repeat_interleave(spatial, 1)
        vy, vx = y.repeat(1, frames), x.repeat(1, frames)
        q, k, v = video_qkv
        q, k = self.video_rope(q, frame_time, vy, vx), self.video_rope(k, frame_time, vy, vx)
        def pack(value, indices):
            return value.reshape(batch, self.heads, frames, spatial, self.dim)[:, :, indices].permute(
                0, 2, 1, 3, 4).reshape(batch * pairs, self.heads, spatial, self.dim).contiguous()
        # Early Q reads every spatial K/V in the paired late frame. No subtraction.
        carrier = F.scaled_dot_product_attention(pack(q, a), pack(k, b), pack(v, b))
        carrier = carrier.reshape(batch, pairs, self.heads, spatial, self.dim).permute(
            0, 1, 3, 2, 4).reshape(batch, pairs * spatial, hidden)
        key, value = self.kv(carrier).chunk(2, -1)
        key = self.k_norm(key.reshape(batch, -1, self.heads, self.dim).transpose(1, 2))
        value = value.reshape(batch, -1, self.heads, self.dim).transpose(1, 2)
        ks, ka, ky, kx = key.split((self.axis_dim, self.axis_dim,
                                    self.spatial_dim, self.spatial_dim), -1)
        key = torch.cat((rotate_axis(ks, span.repeat_interleave(spatial, 1)),
                         rotate_axis(ka, anchor.repeat_interleave(spatial, 1)),
                         rotate_axis(ky, y.repeat(1, pairs)),
                         rotate_axis(kx, x.repeat(1, pairs))), -1)
        qs, qa, qy, qx = audio_query.split((self.axis_dim, self.axis_dim,
                                           self.spatial_dim, self.spatial_dim), -1)
        query = torch.cat((qs, rotate_axis(qa, query_time), qy, qx), -1)
        key = torch.cat((key, torch.zeros_like(key[:, :, :1])), 2)
        value = torch.cat((value, torch.zeros_like(value[:, :, :1])), 2)
        mask = valid.repeat_interleave(spatial, 1)
        mask = torch.cat((mask, ~mask.any(1, keepdim=True)), 1)
        output = F.scaled_dot_product_attention(query.contiguous(), key.contiguous(),
                                                value.contiguous(), attn_mask=mask[:, None, None])
        # No private W_out: the caller merges before MMAudio's shared audio output projection.
        output = output * self.head_gate.tanh().to(output.dtype)[None, :, None, None]
        return output.transpose(1, 2).flatten(2)
