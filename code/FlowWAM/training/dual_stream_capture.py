"""
Dual-stream video forward that captures per-layer hidden states.

Reuses ``_dual_stream_block_fn`` from diffsynth so the block math matches the
training/inference forward (``model_fn_wan_video_dual_stream``). After every DiT
block it collects the (rgb_tokens, flow_tokens) pair so the action expert can
cross-attend to per-layer video features. The setup section (timestep embedding
with per-token fuse, patchify, RoPE, stream embed) mirrors
``model_fn_wan_video_dual_stream``.
"""

import torch
import torch.utils.checkpoint
from einops import rearrange

from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
from diffsynth.models.rgb_pair_flow_action_amf import RGBPairCarrier
from diffsynth.pipelines.wan_video_dual_stream import _dual_stream_block_fn


def capture_video_layer_features(
    dit,
    flow_stream,
    latents,
    flow_latents,
    timestep,
    context,
    fuse_vae_embedding_in_latents=True,
    use_gradient_checkpointing=False,
    return_flow_grid=False,
    return_rgb_pair_carriers=False,
    amf_action_sequence=None,
):
    """Run the dual-stream video DiT and return per-layer [rgb, flow] tokens.

    Args mirror ``model_fn_wan_video_dual_stream``:
        dit:            WanModel (video expert).
        flow_stream:    FlowStreamModule.
        latents:        (B, C, T, H_r, W_r) RGB latents (noisy or clean cond).
        flow_latents:   (B, C, T, H_f, W_f) Flow latents.
        timestep:       (B,) diffusion timestep of the visual condition.
        context:        (B, S, text_dim) raw T5 embeddings.
        fuse_vae_embedding_in_latents: per-token timestep with first frame=0.

    Returns:
        feats: list of length ``len(dit.blocks)``. Each entry is a tuple
               ``(rgb_tokens, flow_tokens)`` with shape
               (B, S_rgb, dim) / (B, S_flow, dim) -- the block OUTPUT hidden
               states at that layer (dim = dit.dim).
    """
    B = latents.shape[0]

    # ---- Timestep (identical to model_fn_wan_video_dual_stream) ----
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        rgb_spatial = latents.shape[3] * latents.shape[4] // 4
        rgb_temporal = latents.shape[2]
        flow_spatial = flow_latents.shape[3] * flow_latents.shape[4] // 4
        flow_temporal = flow_latents.shape[2]

        t_per_token_list = []
        for b in range(B):
            ts_b = (
                timestep[b]
                if timestep.dim() >= 1 and timestep.shape[0] > 1
                else timestep
            )
            rgb_tpt = torch.cat([
                torch.zeros(1, rgb_spatial, dtype=latents.dtype,
                            device=latents.device),
                torch.ones(rgb_temporal - 1, rgb_spatial, dtype=latents.dtype,
                           device=latents.device) * ts_b,
            ]).flatten()
            flow_tpt = torch.cat([
                torch.zeros(1, flow_spatial, dtype=latents.dtype,
                            device=latents.device),
                torch.ones(flow_temporal - 1, flow_spatial, dtype=latents.dtype,
                           device=latents.device) * ts_b,
            ]).flatten()
            t_per_token_list.append(torch.cat([rgb_tpt, flow_tpt]))

        t_per_token = torch.stack(t_per_token_list, dim=0)
        t = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, t_per_token.reshape(-1))
            .reshape(B, -1, dit.freq_dim)
        )
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, timestep).to(latents.dtype)
        )
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    # ---- Context ----
    context = dit.text_embedding(context)

    # ---- Patchify ----
    rgb_5d = dit.patchify(latents)
    f_r, h_r, w_r = rgb_5d.shape[2:]
    rgb_tokens = rearrange(rgb_5d, 'b c f h w -> b (f h w) c').contiguous()
    n_rgb = rgb_tokens.shape[1]

    flow_5d = flow_stream.patchify(flow_latents)
    f_f, h_f, w_f = flow_5d.shape[2:]
    flow_tokens = rearrange(flow_5d, 'b c f h w -> b (f h w) c').contiguous()

    flow_tokens = flow_tokens + flow_stream.stream_embed.to(
        dtype=flow_tokens.dtype, device=flow_tokens.device)

    rgb_pair_enabled = any(
        getattr(block, "rgb_pair_flow_amf", None) is not None
        for block in dit.blocks
    )
    if rgb_pair_enabled and amf_action_sequence is None:
        raise ValueError(
            "amf_action_sequence is required when RGB Pair AMF is enabled"
        )
    if return_rgb_pair_carriers and not rgb_pair_enabled:
        raise ValueError(
            "return_rgb_pair_carriers=True requires RGB Pair AMF"
        )

    # ---- RoPE ----
    rgb_freqs = torch.cat([
        dit.freqs[0][:f_r].view(f_r, 1, 1, -1).expand(f_r, h_r, w_r, -1),
        dit.freqs[1][:h_r].view(1, h_r, 1, -1).expand(f_r, h_r, w_r, -1),
        dit.freqs[2][:w_r].view(1, 1, w_r, -1).expand(f_r, h_r, w_r, -1),
    ], dim=-1).reshape(f_r * h_r * w_r, 1, -1).to(rgb_tokens.device)

    flow_freqs = torch.cat([
        dit.freqs[0][:f_f].view(f_f, 1, 1, -1).expand(f_f, h_f, w_f, -1),
        dit.freqs[1][:h_f].view(1, h_f, 1, -1).expand(f_f, h_f, w_f, -1),
        dit.freqs[2][:w_f].view(1, 1, w_f, -1).expand(f_f, h_f, w_f, -1),
    ], dim=-1).reshape(f_f * h_f * w_f, 1, -1).to(flow_tokens.device)

    # ---- Block loop with per-layer capture ----
    feats = []
    pair_carriers = []
    ckpt = use_gradient_checkpointing and torch.is_grad_enabled()
    for block in dit.blocks:
        def block_fn(rtok, ftok, ctx, tm, rfreqs, ffreqs, _block=block):
            return _dual_stream_block_fn(
                _block,
                rtok,
                ftok,
                ctx,
                tm,
                rfreqs,
                ffreqs,
                n_rgb,
                rgb_grid=(f_r, h_r, w_r),
                flow_grid=(f_f, h_f, w_f),
                amf_action_sequence=amf_action_sequence,
                return_rgb_pair_carrier=return_rgb_pair_carriers,
            )

        if ckpt:
            outputs = torch.utils.checkpoint.checkpoint(
                block_fn,
                rgb_tokens,
                flow_tokens,
                context,
                t_mod,
                rgb_freqs,
                flow_freqs,
                use_reentrant=False,
            )
        else:
            outputs = block_fn(
                rgb_tokens, flow_tokens, context, t_mod, rgb_freqs, flow_freqs
            )
        if return_rgb_pair_carriers:
            rgb_tokens, flow_tokens, carrier_tensor = outputs
            pair_carriers.append(
                RGBPairCarrier(
                    tensor=carrier_tensor,
                    rgb_grid=(f_r, h_r, w_r),
                    action_sequence=int(amf_action_sequence),
                )
            )
        else:
            rgb_tokens, flow_tokens = outputs
        feats.append((rgb_tokens, flow_tokens))

    if return_rgb_pair_carriers:
        if return_flow_grid:
            return feats, (f_f, h_f, w_f), pair_carriers
        return feats, pair_carriers
    if return_flow_grid:
        return feats, (f_f, h_f, w_f)
    return feats


def concat_layer_feats(feats, layer_stride=1):
    """Concatenate [rgb, flow] per captured layer -> list of (B, S_rgb+S_flow, dim).

    ``layer_stride`` subsamples captured layers (memory knob); 1 keeps all.
    """
    selected = feats[::layer_stride] if layer_stride > 1 else feats
    return [torch.cat([rgb, flow], dim=1) for (rgb, flow) in selected]


def select_layer_items(items, layer_stride=1):
    """Apply the same layer selection used by :func:`concat_layer_feats`."""

    return items[::layer_stride] if layer_stride > 1 else items
