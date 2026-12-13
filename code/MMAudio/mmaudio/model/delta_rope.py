"""Video endpoint differences read by audio queries in common physical time."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Relations:
    features: torch.Tensor
    span: torch.Tensor
    endpoint: torch.Tensor
    query_time: torch.Tensor
    valid: torch.Tensor


def make_relations(clip, clip_pts, audio_pts, video_valid, lags, reference_seconds):
    if clip_pts is None or audio_pts is None:
        raise ValueError('Delta attention requires actual clip_pts and calibrated audio_pts')
    if clip_pts.shape != clip.shape[:2]:
        raise ValueError('clip_pts shape does not match visual features')
    starts, ends = [], []
    for lag in lags:
        if lag <= 0 or lag >= clip.shape[1]:
            raise ValueError(f'Invalid relation lag {lag}')
        starts.extend(range(clip.shape[1] - lag))
        ends.extend(range(lag, clip.shape[1]))
    a = torch.tensor(starts, device=clip.device)
    b = torch.tensor(ends, device=clip.device)
    ta, tb = clip_pts[:, a].float(), clip_pts[:, b].float()
    valid = torch.isfinite(ta) & torch.isfinite(tb) & (tb > ta)
    if video_valid is not None:
        valid = valid & video_valid[:, None].bool()
    # Subtract one common origin, never a separate origin for each modality.
    origin = audio_pts[:, :1].float()
    return Relations(clip[:, b] - clip[:, a], (tb - ta) / reference_seconds,
                     (tb - origin) / reference_seconds,
                     (audio_pts.float() - origin) / reference_seconds, valid)


def rotate_axis(x, position):
    """x: B,H,T,D; position: B,T, with adjacent real/imaginary pairs."""
    dim = x.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    phase = position.float()[:, None, :, None] * inv
    real, imag = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((real * phase.cos() - imag * phase.sin(),
                        real * phase.sin() + imag * phase.cos()), -1).flatten(-2).to(x.dtype)


class DeltaAttention(nn.Module):
    def __init__(self, clip_dim, hidden_dim, heads, mode='delta'):
        super().__init__()
        if mode not in ('delta', 'point') or hidden_dim // heads % 4:
            raise ValueError('Expected delta/point mode and head dimension divisible by four')
        self.heads, self.mode = heads, mode
        self.kv = nn.Linear(clip_dim, 2 * hidden_dim, bias=False)
        self.k_norm = nn.RMSNorm(hidden_dim // heads)
        self.out = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, query, relations):
        b, n, _ = relations.features.shape
        kv = self.kv(relations.features).view(b, n, self.heads, 2, -1)
        k, v = kv.unbind(3)
        k, v = self.k_norm(k.transpose(1, 2)), v.transpose(1, 2)
        q0, q1 = query.chunk(2, dim=-1)
        k0, k1 = k.chunk(2, dim=-1)
        span = relations.span if self.mode == 'delta' else torch.zeros_like(relations.span)
        q = torch.cat((q0, rotate_axis(q1, relations.query_time)), -1)
        k = torch.cat((rotate_axis(k0, span), rotate_axis(k1, relations.endpoint)), -1)
        # A masked zero-valued fallback avoids undefined all-masked attention.
        k = torch.cat((k, torch.zeros_like(k[:, :, :1])), 2)
        v = torch.cat((v, torch.zeros_like(v[:, :, :1])), 2)
        mask = torch.cat((relations.valid, ~relations.valid.any(1, keepdim=True)), 1)
        result = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                                               attn_mask=mask[:, None, None, :])
        result = result.transpose(1, 2).flatten(2)
        return self.gate.tanh() * self.out(result)
