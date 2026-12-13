"""
Action expert with per-layer video-feature conditioning (IDM).

Each action-DiT block cross-attends to one layer of the dual-stream video DiT's
hidden states (rgb + flow, concatenated along the token axis, dim = video hidden
dim). Those per-layer features are captured while the video is denoised, so the
action expert reads a full stack of video representations rather than a single
pooled latent.

Configurable heads:
    - pred_target="velocity": the head predicts the flow-matching velocity
      (noise - x0). "x0" makes the head predict the clean action and converts
      to velocity at inference.
    - use_rope=True: 1D rotary position embedding on the action self-attention.
      Set False for an additive learnable ``pos_embed``.
    - proprio_mode="text": the proprio (qpos) token is projected to the text
      dim and appended to the text context, entering through the text
      cross-attention. "state_token" prepends it to the action sequence.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from diffsynth.models.first_order_flow_amf import FirstOrderFlowAMF
from diffsynth.models.rgb_pair_flow_action_amf import (
    RGBPairActionAMF,
    RGBPairCarrier,
)


def sinusoidal_embedding_1d(dim, position):
    position = position.reshape(-1)
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64,
                          device=position.device).div(dim // 2),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_rope_1d(head_dim: int, max_len: int, theta: float = 10000.0):
    """1D rotary frequencies (complex), shape [max_len, head_dim // 2]."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x of shape [B, n_heads, S, head_dim].

    ``freqs_cis`` is complex, shape [S, head_dim // 2].
    """
    b, n, s, d = x.shape
    xc = torch.view_as_complex(x.float().reshape(b, n, s, d // 2, 2))
    fc = freqs_cis[:s].to(x.device).view(1, 1, s, d // 2)
    xo = torch.view_as_real(xc * fc).reshape(b, n, s, d)
    return xo.type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        normed = x.float() * torch.rsqrt(
            x.float().pow(2).mean(-1, keepdim=True) + self.eps
        )
        return normed.to(dtype) * self.weight


class ActionSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, rope: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = rearrange(self.norm_q(self.q(x)), "b s (n d) -> b n s d", n=self.num_heads)
        k = rearrange(self.norm_k(self.k(x)), "b s (n d) -> b n s d", n=self.num_heads)
        v = rearrange(self.v(x), "b s (n d) -> b n s d", n=self.num_heads)
        if rope is not None:
            q = apply_rotary(q, rope)
            k = apply_rotary(k, rope)
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b n s d -> b s (n d)")
        return self.o(out)


class ActionVideoCrossAttention(nn.Module):
    """Cross-attention from action tokens (dim) to video features (kv_dim)."""

    def __init__(
        self,
        dim: int,
        kv_dim: int,
        num_heads: int,
        eps: float = 1e-6,
        first_order_amf: bool = False,
        amf_lags=(1, 2),
        rgb_pair_action_amf: bool = False,
        rgb_pair_lags=(),
        rgb_pair_record_stats: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(kv_dim, dim)
        self.v = nn.Linear(kv_dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.first_order_amf = (
            FirstOrderFlowAMF(dim, num_heads, lags=amf_lags, eps=eps)
            if first_order_amf else None
        )
        self.rgb_pair_action_amf = None
        if rgb_pair_action_amf:
            # Preserve the base model's initialization stream.  The adapter is
            # initialized from this cross-attention immediately below, so its
            # throwaway Linear initialization must not shift the RNG seen by
            # later baseline Action blocks.
            with torch.random.fork_rng(devices=[]):
                self.rgb_pair_action_amf = RGBPairActionAMF(
                    input_dim=kv_dim,
                    dim=dim,
                    num_heads=num_heads,
                    lags=rgb_pair_lags,
                    eps=eps,
                    record_stats=rgb_pair_record_stats,
                )
        if self.rgb_pair_action_amf is not None:
            self.rgb_pair_action_amf.initialize_from_cross_attention(self)

    def project_context(
        self,
        ctx: torch.Tensor,
        *,
        flow_grid=None,
        action_sequence: Optional[int] = None,
        rgb_pair_carrier: Optional[RGBPairCarrier] = None,
    ) -> dict:
        """Project fixed visual conditioning once for iterative inference."""

        k_flat = self.norm_k(self.k(ctx))
        v_flat = self.v(ctx)
        cache = {
            "key": rearrange(
                k_flat, "b s (n d) -> b n s d", n=self.num_heads
            ),
            "value": rearrange(
                v_flat, "b s (n d) -> b n s d", n=self.num_heads
            ),
        }
        if self.first_order_amf is not None:
            if flow_grid is None or action_sequence is None:
                raise ValueError(
                    "flow_grid and action_sequence are required for AMF caching"
                )
            flow_tokens = int(flow_grid[0]) * int(flow_grid[1]) * int(flow_grid[2])
            if flow_tokens > ctx.shape[1]:
                raise ValueError(
                    f"flow_grid requires {flow_tokens} tokens, ctx has {ctx.shape[1]}"
                )
            flow_key = k_flat[:, -flow_tokens:]
            flow_value = v_flat[:, -flow_tokens:]
            cache["amf_bank"] = self.first_order_amf.build_bank(
                flow_query=flow_key,
                flow_key=flow_key,
                flow_value=flow_value,
                flow_grid=tuple(int(v) for v in flow_grid),
                action_sequence=int(action_sequence),
            )
        if self.rgb_pair_action_amf is not None:
            if rgb_pair_carrier is None:
                raise ValueError(
                    "rgb_pair_carrier is required for Action RGB Pair caching"
                )
            if action_sequence is None:
                raise ValueError(
                    "action_sequence is required for Action RGB Pair caching"
                )
            if int(action_sequence) != rgb_pair_carrier.action_sequence:
                raise ValueError(
                    "Action RGB Pair carrier horizon does not match cache horizon"
                )
            cache["rgb_pair_bank"] = self.rgb_pair_action_amf.build_bank(
                rgb_pair_carrier
            )
        return cache

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        flow_grid=None,
        amf_query_start: int = 1,
        conditioning_cache: Optional[dict] = None,
        rgb_pair_carrier: Optional[RGBPairCarrier] = None,
    ) -> torch.Tensor:
        q_flat = self.norm_q(self.q(x))
        q = rearrange(q_flat, "b s (n d) -> b n s d", n=self.num_heads)
        if conditioning_cache is None:
            if ctx is None:
                raise ValueError("ctx is required without a conditioning cache")
            k_flat = self.norm_k(self.k(ctx))
            v_flat = self.v(ctx)
            k = rearrange(k_flat, "b s (n d) -> b n s d", n=self.num_heads)
            v = rearrange(v_flat, "b s (n d) -> b n s d", n=self.num_heads)
        else:
            k = conditioning_cache["key"]
            v = conditioning_cache["value"]
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b n s d -> b s (n d)")

        if self.first_order_amf is not None:
            if conditioning_cache is not None:
                out = out + self.first_order_amf.attend_bank(
                    action_query=q_flat,
                    bank=conditioning_cache["amf_bank"],
                    query_start=amf_query_start,
                )
            else:
                if flow_grid is None:
                    raise ValueError(
                        "flow_grid is required when first-order AMF is enabled"
                    )
                flow_tokens = (
                    int(flow_grid[0]) * int(flow_grid[1]) * int(flow_grid[2])
                )
                if flow_tokens > ctx.shape[1]:
                    raise ValueError(
                        f"flow_grid requires {flow_tokens} tokens, ctx has {ctx.shape[1]}"
                    )
                # concat_layer_feats orders context as [RGB, flow]. Reuse the
                # base projected/normalized flow K as late Q and early K, and
                # the base V as values.
                flow_key = k_flat[:, -flow_tokens:]
                flow_value = v_flat[:, -flow_tokens:]
                out = out + self.first_order_amf(
                    action_query=q_flat,
                    flow_query=flow_key,
                    flow_key=flow_key,
                    flow_value=flow_value,
                    flow_grid=tuple(int(v) for v in flow_grid),
                    query_start=amf_query_start,
                )
        if self.rgb_pair_action_amf is not None:
            if conditioning_cache is not None:
                pair_residual = self.rgb_pair_action_amf.attend_bank(
                    action_query_pre_rope=q_flat,
                    bank=conditioning_cache["rgb_pair_bank"],
                    query_start=amf_query_start,
                )
            else:
                if rgb_pair_carrier is None:
                    raise ValueError(
                        "rgb_pair_carrier is required for Action RGB Pair AMF"
                    )
                pair_residual = self.rgb_pair_action_amf(
                    action_query_pre_rope=q_flat,
                    carrier=rgb_pair_carrier,
                    query_start=amf_query_start,
                )
            out = out + pair_residual
        # The baseline and AMF residual share the pretrained output projection.
        return self.o(out)


class ActionTextCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def project_context(self, ctx: torch.Tensor) -> dict:
        k = rearrange(
            self.norm_k(self.k(ctx)),
            "b s (n d) -> b n s d",
            n=self.num_heads,
        )
        v = rearrange(self.v(ctx), "b s (n d) -> b n s d", n=self.num_heads)
        return {"key": k, "value": v}

    def forward(
        self,
        x: torch.Tensor,
        ctx: Optional[torch.Tensor] = None,
        conditioning_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        q = rearrange(self.norm_q(self.q(x)), "b s (n d) -> b n s d", n=self.num_heads)
        if conditioning_cache is None:
            if ctx is None:
                raise ValueError("ctx is required without a conditioning cache")
            conditioning_cache = self.project_context(ctx)
        k = conditioning_cache["key"]
        v = conditioning_cache["value"]
        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b n s d -> b s (n d)")
        return self.o(out)


def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ActionDiTBlockIDM(nn.Module):
    """AdaLN self-attn (+RoPE) + cross-attn(video feats) + cross-attn(text) + FFN."""

    def __init__(
        self,
        dim: int,
        video_dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        first_order_amf: bool = False,
        amf_lags=(1, 2),
        rgb_pair_action_amf: bool = False,
        rgb_pair_lags=(),
        rgb_pair_record_stats: bool = False,
    ):
        super().__init__()
        self.self_attn = ActionSelfAttention(dim, num_heads, eps)
        self.cross_attn = ActionVideoCrossAttention(
            dim, video_dim, num_heads, eps,
            first_order_amf=first_order_amf, amf_lags=amf_lags,
            rgb_pair_action_amf=rgb_pair_action_amf,
            rgb_pair_lags=rgb_pair_lags,
            rgb_pair_record_stats=rgb_pair_record_stats,
        )
        self.cross_attn_text = ActionTextCrossAttention(dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.norm_text = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

    def forward(
        self,
        x: torch.Tensor,
        video_ctx: torch.Tensor,
        t_mod: torch.Tensor,
        text_ctx: torch.Tensor = None,
        rope: torch.Tensor = None,
        flow_grid=None,
        amf_query_start: int = 1,
        video_conditioning_cache: Optional[dict] = None,
        text_conditioning_cache: Optional[dict] = None,
        rgb_pair_carrier: Optional[RGBPairCarrier] = None,
    ) -> torch.Tensor:
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=1)

        h = _modulate(self.norm1(x), shift_sa, scale_sa)
        x = x + gate_sa * self.self_attn(h, rope=rope)
        x = x + self.cross_attn(
            self.norm3(x), video_ctx,
            flow_grid=flow_grid, amf_query_start=amf_query_start,
            conditioning_cache=video_conditioning_cache,
            rgb_pair_carrier=rgb_pair_carrier,
        )
        if text_ctx is not None or text_conditioning_cache is not None:
            x = x + self.cross_attn_text(
                self.norm_text(x), text_ctx,
                conditioning_cache=text_conditioning_cache,
            )
        h = _modulate(self.norm2(x), shift_ff, scale_ff)
        x = x + gate_ff * self.ffn(h)
        return x


class ActionHead(nn.Module):
    def __init__(self, dim: int, action_dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, action_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift, scale = (
            self.modulation.to(dtype=t_emb.dtype, device=t_emb.device) + t_emb
        ).chunk(2, dim=1)
        x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class ActionExpertIDM(nn.Module):
    """Action expert conditioned on the video DiT's per-layer features.

    Args:
        dim:               Action hidden dim.
        video_dim:         Video-DiT hidden dim (e.g. 3072 for Wan2.2-5B).
        num_heads:         Action attention heads.
        num_layers:        Action depth (each block cross-attends one video layer).
        ffn_dim:           FFN intermediate dim.
        freq_dim:          Sinusoidal embedding dim.
        action_dim:        Output action dim.
        max_action_len:    Max action sequence length.
        text_context_dim:  T5 text dim (4096). 0 disables text cross-attn.
        joint_state_dim:   Proprio (qpos) dim. 0 disables proprio.
        pred_target:       "velocity" or "x0".
        use_rope:          1D RoPE on action self-attn vs learnable additive
                           pos_embed.
        proprio_mode:      "text" (append proprio to text context) or
                           "state_token" (prepend to action sequence).
        eps:               LayerNorm epsilon.
    """

    def __init__(
        self,
        dim: int = 1024,
        video_dim: int = 3072,
        num_heads: int = 16,
        num_layers: int = 30,
        ffn_dim: int = 4096,
        freq_dim: int = 256,
        action_dim: int = 14,
        max_action_len: int = 49,
        text_context_dim: int = 0,
        joint_state_dim: int = 0,
        pred_target: str = "velocity",
        use_rope: bool = True,
        proprio_mode: str = "text",
        first_order_amf: bool = False,
        amf_lags=(1, 2),
        amf_layer_stride: int = 2,
        rgb_pair_action_amf: bool = False,
        rgb_pair_lags=(),
        eps: float = 1e-6,
    ):
        super().__init__()
        assert pred_target in ("velocity", "x0"), pred_target
        assert proprio_mode in ("text", "state_token"), proprio_mode
        self.dim = dim
        self.video_dim = video_dim
        self.num_heads = num_heads
        self.freq_dim = freq_dim
        self.action_dim = action_dim
        self.num_layers = num_layers
        self.max_action_len = max_action_len
        self.text_context_dim = text_context_dim
        self.joint_state_dim = joint_state_dim
        self.pred_target = pred_target
        self.use_rope = use_rope
        self.proprio_mode = proprio_mode
        self.first_order_amf = bool(first_order_amf)
        self.amf_lags = tuple(int(lag) for lag in amf_lags)
        self.amf_layer_stride = max(1, int(amf_layer_stride))
        self.rgb_pair_action_amf = bool(rgb_pair_action_amf)
        self.rgb_pair_lags = tuple(int(lag) for lag in rgb_pair_lags)
        if self.first_order_amf and self.rgb_pair_action_amf:
            raise ValueError(
                "legacy Flow-to-Flow AMF and RGB Pair Action AMF are "
                "mutually exclusive"
            )

        self.action_embed = nn.Linear(action_dim, dim)
        if use_rope:
            # The complex RoPE table is deliberately NOT stored as a buffer:
            # module.to(bfloat16) would cast complex->real and destroy the
            # rotary phases. It is (cheaply) recomputed on the fly in forward.
            self.pos_embed = None
            self.rope_head_dim = dim // num_heads
        else:
            self.pos_embed = nn.Parameter(torch.randn(1, max_action_len, dim) * 0.02)
            self.rope_head_dim = None

        # --- Proprio ---
        self.joint_state_encoder = None
        self.state_pos_embed = None
        self.proprio_to_text = None
        if joint_state_dim > 0:
            if proprio_mode == "text":
                assert text_context_dim > 0, (
                    "proprio_mode='text' requires text_context_dim > 0"
                )
                self.proprio_to_text = nn.Linear(joint_state_dim, text_context_dim)
            else:
                self.joint_state_encoder = nn.Linear(joint_state_dim, dim)
                self.state_pos_embed = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )

        # Cond noise-level embedding added to video features (zero-init).
        self.cond_ts_embedding = nn.Sequential(
            nn.Linear(freq_dim, video_dim),
            nn.SiLU(),
            nn.Linear(video_dim, video_dim),
        )
        nn.init.zeros_(self.cond_ts_embedding[-1].weight)
        nn.init.zeros_(self.cond_ts_embedding[-1].bias)

        if text_context_dim > 0:
            self.text_proj = nn.Sequential(
                nn.LayerNorm(text_context_dim),
                nn.Linear(text_context_dim, dim),
            )
        else:
            self.text_proj = None

        self.blocks = nn.ModuleList([
            ActionDiTBlockIDM(
                dim, video_dim, num_heads, ffn_dim, eps,
                first_order_amf=(
                    self.first_order_amf and i % self.amf_layer_stride == 0
                ),
                amf_lags=self.amf_lags,
                rgb_pair_action_amf=self.rgb_pair_action_amf,
                rgb_pair_lags=self.rgb_pair_lags,
                rgb_pair_record_stats=(
                    self.rgb_pair_action_amf and i == 0
                ),
            )
            for i in range(num_layers)
        ])

        self.head = ActionHead(dim, action_dim, eps)

    def _layer_map(self, num_video_layers: int) -> List[int]:
        if self.num_layers == 1:
            return [num_video_layers - 1]
        return [
            round(i * (num_video_layers - 1) / (self.num_layers - 1))
            for i in range(self.num_layers)
        ]

    @torch.no_grad()
    def prepare_conditioning_cache(
        self,
        *,
        video_layer_feats: List[torch.Tensor],
        action_sequence_length: int,
        text_context: torch.Tensor = None,
        joint_state: torch.Tensor = None,
        cond_timestep: torch.Tensor = None,
        flow_grid=None,
        rgb_pair_carriers: Optional[List[RGBPairCarrier]] = None,
    ) -> dict:
        """Precompute K/V and AMF Pair banks for iterative action sampling.

        The video/text/proprio condition is constant across all denoising steps
        in one replan. Caching removes 30 layers of repeated condition
        projections per step and, for AMF, constructs strict flow-pair banks
        only once.
        """

        if not video_layer_feats:
            raise ValueError("video_layer_feats must be non-empty")
        if action_sequence_length <= 1:
            raise ValueError("action_sequence_length must include anchor + prediction")
        batch = video_layer_feats[0].shape[0]
        layer_map = self._layer_map(len(video_layer_feats))
        if self.rgb_pair_action_amf:
            if not rgb_pair_carriers:
                raise ValueError(
                    "rgb_pair_carriers are required for Action RGB Pair AMF"
                )
            if len(rgb_pair_carriers) != len(video_layer_feats):
                raise ValueError(
                    "RGB Pair carrier depth must match video feature depth"
                )

        cs_emb = None
        if cond_timestep is not None:
            if cond_timestep.dim() == 0:
                cond_timestep = cond_timestep.expand(batch)
            cs_emb = self.cond_ts_embedding(
                sinusoidal_embedding_1d(self.freq_dim, cond_timestep).to(
                    video_layer_feats[0].dtype
                )
            )[:, None, :]

        text_ctx = None
        if text_context is not None and self.text_proj is not None:
            ctx = text_context
            if self.proprio_to_text is not None and joint_state is not None:
                proprio_tok = self.proprio_to_text(
                    joint_state.to(dtype=ctx.dtype)
                ).unsqueeze(1)
                ctx = torch.cat([ctx, proprio_tok], dim=1)
            text_ctx = self.text_proj(ctx)

        # The observed first action is an anchor in both proprio modes.
        predicted_action_sequence = int(action_sequence_length) - 1
        video_cache = []
        text_cache = []
        for i, block in enumerate(self.blocks):
            vfeat = video_layer_feats[layer_map[i]]
            if cs_emb is not None:
                vfeat = vfeat + cs_emb.to(dtype=vfeat.dtype)
            video_cache.append(
                block.cross_attn.project_context(
                    vfeat,
                    flow_grid=flow_grid,
                    action_sequence=predicted_action_sequence,
                    rgb_pair_carrier=(
                        rgb_pair_carriers[layer_map[i]]
                        if self.rgb_pair_action_amf else None
                    ),
                )
            )
            text_cache.append(
                block.cross_attn_text.project_context(text_ctx)
                if text_ctx is not None else None
            )
        return {
            "action_sequence_length": int(action_sequence_length),
            "batch_size": int(batch),
            "video": video_cache,
            "text": text_cache,
        }

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        video_layer_feats: List[torch.Tensor],
        text_context: torch.Tensor = None,
        joint_state: torch.Tensor = None,
        sigma: torch.Tensor = None,
        cond_timestep: torch.Tensor = None,
        return_x0: bool = False,
        flow_grid=None,
        rgb_pair_carriers: Optional[List[RGBPairCarrier]] = None,
        conditioning_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        """Returns velocity (pred_target='velocity'), or x0 (pred_target='x0'
        with return_x0=True) / velocity (x0 with return_x0=False).
        """
        N = noisy_actions.shape[1]
        if len(video_layer_feats) == 0:
            raise ValueError("video_layer_feats must be a non-empty list")
        Lv = len(video_layer_feats)
        layer_map = self._layer_map(Lv)
        B = noisy_actions.shape[0]
        if conditioning_cache is None and self.rgb_pair_action_amf:
            if not rgb_pair_carriers:
                raise ValueError(
                    "rgb_pair_carriers are required for Action RGB Pair AMF"
                )
            if len(rgb_pair_carriers) != Lv:
                raise ValueError(
                    "RGB Pair carrier depth must match video feature depth"
                )

        if conditioning_cache is not None:
            if conditioning_cache.get("action_sequence_length") != N:
                raise ValueError("conditioning cache action length mismatch")
            if conditioning_cache.get("batch_size") != B:
                raise ValueError("conditioning cache batch size mismatch")
            if len(conditioning_cache.get("video", ())) != self.num_layers:
                raise ValueError("conditioning cache video depth mismatch")

        # Cond noise-level embedding (added to every video feat token).
        cs_emb = None
        if conditioning_cache is None and cond_timestep is not None:
            if cond_timestep.dim() == 0:
                cond_timestep = cond_timestep.expand(B)
            cs_emb = self.cond_ts_embedding(
                sinusoidal_embedding_1d(self.freq_dim, cond_timestep).to(
                    video_layer_feats[0].dtype)
            )[:, None, :]

        # Text context (+ optional appended proprio token).
        text_ctx = None
        if (
            conditioning_cache is None
            and text_context is not None
            and self.text_proj is not None
        ):
            ctx = text_context
            if self.proprio_to_text is not None and joint_state is not None:
                proprio_tok = self.proprio_to_text(
                    joint_state.to(dtype=ctx.dtype)
                ).unsqueeze(1)  # (B, 1, text_dim)
                ctx = torch.cat([ctx, proprio_tok], dim=1)
            text_ctx = self.text_proj(ctx)

        x = self.action_embed(noisy_actions)
        if self.pos_embed is not None:
            x = x + self.pos_embed[:, :N]

        # Optional prepended proprio state token.
        has_state_token = False
        if self.joint_state_encoder is not None:
            assert joint_state is not None
            state_tok = self.joint_state_encoder(
                joint_state.to(dtype=x.dtype)).unsqueeze(1)
            state_tok = state_tok + self.state_pos_embed.to(dtype=x.dtype, device=x.device)
            x = torch.cat([state_tok, x], dim=1)
            has_state_token = True

        # Skip the optional proprio token and the observed action anchor.  AMF
        # therefore predicts exactly N-1 actions (32 in the RoboTwin recipe).
        amf_query_start = 2 if has_state_token else 1

        rope = None
        if self.use_rope:
            rope = precompute_rope_1d(self.rope_head_dim, x.shape[1]).to(x.device)

        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        t_head = t_mod[:, :2].reshape(t_mod.shape[0], 2, self.dim)

        for i, block in enumerate(self.blocks):
            video_conditioning_cache = None
            text_conditioning_cache = None
            if conditioning_cache is None:
                vfeat = video_layer_feats[layer_map[i]]
                if cs_emb is not None:
                    vfeat = vfeat + cs_emb.to(dtype=vfeat.dtype)
            else:
                vfeat = None
                video_conditioning_cache = conditioning_cache["video"][i]
                text_conditioning_cache = conditioning_cache["text"][i]
            x = block(
                x, vfeat, t_mod, text_ctx, rope=rope,
                flow_grid=flow_grid, amf_query_start=amf_query_start,
                video_conditioning_cache=video_conditioning_cache,
                text_conditioning_cache=text_conditioning_cache,
                rgb_pair_carrier=(
                    rgb_pair_carriers[layer_map[i]]
                    if conditioning_cache is None and self.rgb_pair_action_amf
                    else None
                ),
            )

        if has_state_token:
            x = x[:, 1:]

        head_out = self.head(x, t_head)

        if self.pred_target == "velocity":
            return head_out

        # pred_target == "x0"
        if return_x0:
            return head_out
        assert sigma is not None, "sigma required for x0->velocity conversion"
        sig = sigma.to(device=head_out.device, dtype=head_out.dtype)
        while sig.dim() < head_out.dim():
            sig = sig.unsqueeze(-1)
        sig = sig.clamp(min=1e-6)
        return (noisy_actions - head_out) / sig

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def latest_rgb_pair_stats(self) -> dict[str, torch.Tensor]:
        """Return the instrumented first Action RGB Pair layer statistics."""

        for block in self.blocks:
            module = block.cross_attn.rgb_pair_action_amf
            if module is not None and module.record_stats:
                return module.latest_stats()
        return {}


def build_action_expert_idm(
    action_dim: int = 14,
    num_frames: int = 49,
    video_dim: int = 3072,
    text_context_dim: int = 0,
    joint_state_dim: int = 0,
    num_layers: int = 30,
    dim: int = 1024,
    num_heads: int = 16,
    ffn_dim: int = 4096,
    pred_target: str = "velocity",
    use_rope: bool = True,
    proprio_mode: str = "text",
    first_order_amf: bool = False,
    amf_lags=(1, 2),
    amf_layer_stride: int = 2,
    rgb_pair_action_amf: bool = False,
    rgb_pair_lags=(),
) -> ActionExpertIDM:
    """Factory. Defaults: velocity head, RoPE, proprio appended to text."""
    model = ActionExpertIDM(
        dim=dim,
        video_dim=video_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_dim=ffn_dim,
        freq_dim=256,
        action_dim=action_dim,
        max_action_len=num_frames,
        text_context_dim=text_context_dim,
        joint_state_dim=joint_state_dim,
        pred_target=pred_target,
        use_rope=use_rope,
        proprio_mode=proprio_mode,
        first_order_amf=first_order_amf,
        amf_lags=amf_lags,
        amf_layer_stride=amf_layer_stride,
        rgb_pair_action_amf=rgb_pair_action_amf,
        rgb_pair_lags=rgb_pair_lags,
    )
    print(
        f"[ActionExpertIDM] Built: {model.param_count() / 1e6:.1f}M params, "
        f"dim={dim}, num_layers={num_layers}, video_dim={video_dim}, "
        f"action_dim={action_dim}, text_context_dim={text_context_dim}, "
        f"joint_state_dim={joint_state_dim}, max_action_len={num_frames}, "
        f"pred_target={pred_target}, use_rope={use_rope}, proprio_mode={proprio_mode}, "
        f"first_order_amf={first_order_amf}, amf_lags={tuple(amf_lags)}, "
        f"amf_layer_stride={amf_layer_stride}, "
        f"rgb_pair_action_amf={rgb_pair_action_amf}, "
        f"rgb_pair_lags={tuple(rgb_pair_lags) or 'all'}"
    )
    return model
