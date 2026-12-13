"""
Load the dual-stream Wan2.2 pipeline (VAE + T5 + DiT + FlowStream) for inference.

Weights are read from a training checkpoint: DiT and flow_stream keys are loaded
into the pipeline, action_expert keys are ignored here (the action expert is
built separately). Modulation / time-MLP / LayerNorm params trained in fp32 are
restored to fp32 so inference matches training precision.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
from checkpoint_contract import require_complete_load

from diffsynth.models.utils import load_state_dict
from diffsynth.models.wan_video_dit_dual_stream import FlowStreamModule, init_flow_stream
from diffsynth.models.rgb_pair_flow_action_amf import attach_rgb_pair_flow_amf
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig

log = logging.getLogger("pipeline_loader")


def _apply_fp32_modulation(dit, fp32_state_values: Dict[str, torch.Tensor]):
    """Restore fp32 precision for modulation / time-MLP / LayerNorm params."""
    from diffsynth.vram_management.layers import AutoWrappedLinear, WanAutoCastLayerNorm

    param_map = dict(dit.named_parameters())
    restored = 0
    for key, fp32_value in fp32_state_values.items():
        if key in param_map:
            param_map[key].data = fp32_value.to(device=param_map[key].device)
            restored += param_map[key].numel()

    for seq_module in [dit.time_embedding, dit.time_projection]:
        for sub in seq_module.modules():
            if isinstance(sub, AutoWrappedLinear):
                sub.offload_dtype = torch.float32
                sub.onload_dtype = torch.float32
                sub.computation_dtype = torch.float32

    def _pre_hook(_mod, args):
        return tuple(a.float() if isinstance(a, torch.Tensor) else a for a in args)

    def _post_hook(_mod, _args, output):
        return output.bfloat16() if isinstance(output, torch.Tensor) else output

    n_hooked = 0
    for seq_module in [dit.time_embedding, dit.time_projection]:
        seq_module.register_forward_pre_hook(_pre_hook)
        seq_module.register_forward_hook(_post_hook)
        n_hooked += 1

    for module in dit.modules():
        if isinstance(module, WanAutoCastLayerNorm):
            module.offload_dtype = torch.float32
            module.onload_dtype = torch.float32
            n_hooked += 1

    log.info(
        f"[FP32Modulation] Restored {restored:,} fp32 params, "
        f"{n_hooked} modules configured for fp32 computation"
    )


def build_pipeline(
    local_model_path: str,
    device: torch.device,
    lora_path: Optional[str] = None,
    full_path: Optional[str] = None,
    overlay_path: Optional[str] = None,
    rgb_pair_amf: bool = False,
    rgb_pair_lags=(),
    persistent_dit: bool = False,
) -> Tuple[WanVideoPipeline, FlowStreamModule]:
    """Load Wan2.2 pipeline + FlowStreamModule for dual-stream inference."""
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=str(device),
        model_configs=[
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                offload_device="cpu",
                local_model_path=local_model_path,
            ),
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                origin_file_pattern="diffusion_pytorch_model*.safetensors",
                offload_device="cpu",
                local_model_path=local_model_path,
            ),
            ModelConfig(
                model_id="Wan-AI/Wan2.2-TI2V-5B",
                origin_file_pattern="Wan2.2_VAE.pth",
                offload_device="cpu",
                local_model_path=local_model_path,
            ),
        ],
        tokenizer_config=ModelConfig(
            model_id="Wan-AI/Wan2.1-T2V-1.3B",
            origin_file_pattern="google/*",
            local_model_path=local_model_path,
        ),
    )

    flow_stream = init_flow_stream(pipe.dit)
    if rgb_pair_amf:
        attach_rgb_pair_flow_amf(pipe.dit, lags=rgb_pair_lags)

    fp32_dit_values = None
    rgb_pair_state_loaded = False

    if lora_path is not None and os.path.exists(lora_path):
        state_dict = load_state_dict(lora_path)
        lora_keys = {k: v for k, v in state_dict.items()
                     if "lora_A" in k or "lora_B" in k}
        dit_keys = {}
        flow_keys = {}
        for k, v in state_dict.items():
            if k in lora_keys or k.startswith("action_expert."):
                continue
            if k.startswith("flow_stream."):
                flow_keys[k.replace("flow_stream.", "")] = v
            else:
                dit_keys[k] = v
        rgb_pair_state_loaded = rgb_pair_state_loaded or any(
            "rgb_pair_flow_amf." in key for key in dit_keys
        )
        if dit_keys:
            pipe.dit.load_state_dict(dit_keys, strict=False)
            log.info(f"DiT (LoRA module): loaded {len(dit_keys)} keys")
        if flow_keys:
            flow_stream.load_state_dict(flow_keys, strict=False)
            log.info(f"FlowStream (LoRA): loaded {len(flow_keys)} keys")
        if lora_keys:
            pipe.load_lora(pipe.dit, state_dict=lora_keys, alpha=1.0)
            log.info(f"Loaded {len(lora_keys)} LoRA keys")

    if full_path is not None and os.path.exists(full_path):
        state_dict = load_state_dict(full_path)
        dit_keys = {}
        flow_keys = {}
        for k, v in state_dict.items():
            if k.startswith("action_expert."):
                continue
            if k.startswith("flow_stream."):
                flow_keys[k.replace("flow_stream.", "")] = v
            else:
                dit_keys[k] = v
        rgb_pair_state_loaded = rgb_pair_state_loaded or any(
            "rgb_pair_flow_amf." in key for key in dit_keys
        )

        fp32_dit_values = {k: v.clone() for k, v in dit_keys.items()
                           if v.dtype == torch.float32}

        if dit_keys:
            missing, unexpected = pipe.dit.load_state_dict(dit_keys, strict=False)
            require_complete_load(missing, unexpected, "DiT reverse")
            log.info(
                f"DiT (full): loaded {len(dit_keys) - len(unexpected)} keys, "
                f"{len(missing)} missing, {len(unexpected)} unexpected"
            )
        if flow_keys:
            missing, unexpected = flow_stream.load_state_dict(flow_keys, strict=False)
            require_complete_load(missing, unexpected, "FlowStream reverse")
            log.info(
                f"FlowStream (full): loaded {len(flow_keys) - len(unexpected)} keys, "
                f"{len(missing)} missing, {len(unexpected)} unexpected"
            )

    if (
        overlay_path is not None
        and overlay_path != full_path
        and os.path.exists(overlay_path)
    ):
        state_dict = load_state_dict(overlay_path)
        dit_keys = {}
        flow_keys = {}
        for key, value in state_dict.items():
            if key.startswith("action_expert."):
                continue
            if key.startswith("flow_stream."):
                flow_keys[key[len("flow_stream.") :]] = value
            else:
                dit_keys[key] = value
        rgb_pair_state_loaded = rgb_pair_state_loaded or any(
            "rgb_pair_flow_amf." in key for key in dit_keys
        )
        if dit_keys:
            missing, unexpected = pipe.dit.load_state_dict(
                dit_keys, strict=False
            )
            log.info(
                f"DiT (overlay): loaded {len(dit_keys) - len(unexpected)} "
                f"keys, {len(missing)} missing, {len(unexpected)} unexpected"
            )
            overlay_fp32 = {
                key: value.clone()
                for key, value in dit_keys.items()
                if value.dtype == torch.float32
            }
            if overlay_fp32:
                fp32_dit_values = dict(fp32_dit_values or {})
                fp32_dit_values.update(overlay_fp32)
        if flow_keys:
            missing, unexpected = flow_stream.load_state_dict(
                flow_keys, strict=False
            )
            log.info(
                f"FlowStream (overlay): loaded "
                f"{len(flow_keys) - len(unexpected)} keys, "
                f"{len(missing)} missing, {len(unexpected)} unexpected"
            )

    if rgb_pair_amf and not rgb_pair_state_loaded:
        for block in pipe.dit.blocks:
            block.rgb_pair_flow_amf.initialize_from_self_attention(
                block.self_attn
            )
        log.info(
            "RGB Pair Flow K/V absent from checkpoint; initialized from the "
            "loaded baseline self-attention (zero gates preserved)"
        )

    # H800 has enough memory to keep this 5B DiT resident during denoising.
    # DiffSynth still stages T5/VAE between phases, but avoids per-layer
    # CPU<->GPU transfers inside every video denoise step.
    persistent_params = (
        sum(parameter.numel() for parameter in pipe.dit.parameters())
        if persistent_dit else None
    )
    pipe.enable_vram_management(
        num_persistent_param_in_dit=persistent_params
    )
    log.info(
        "DiT VRAM policy: %s",
        "persistent" if persistent_dit else "dynamic layer offload",
    )

    if fp32_dit_values:
        _apply_fp32_modulation(pipe.dit, fp32_dit_values)

    flow_stream = flow_stream.to(device=device, dtype=torch.bfloat16).eval()

    return pipe, flow_stream

