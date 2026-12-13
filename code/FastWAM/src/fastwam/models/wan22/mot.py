from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .amf1_ed import AMF1EDLayer
from .amf_plus import AMFPlusLayer
from .wan_video_dit import flash_attention, modulate, rope_apply
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    AMF1_SCHEMA_VERSION = 1
    AMF1_LAGS = (1, 2)
    _AMF1_MODE_CODE = {"off": 0, "joint": 1, "pure": 2}
    AMF_PLUS_SCHEMA_VERSION = 3
    AMF_PLUS_LAGS = (1, 2)
    _AMF_PLUS_MODE_CODE = {"off": 0, "joint": 1}
    _AMF_PLUS_SOURCE_MODE_CODE = {"early": 0, "late_self": 1}
    _AMF_PLUS_DIRECTION_CODE = {"forward": 0, "reverse": 1, "bidirectional": 2}

    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = False,
        amf1: Optional[dict] = None,
        amf_plus: Optional[dict] = None,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        if mot_checkpoint_mixed_attn:
            raise ValueError("Wan MoT gradient checkpointing is not supported by the compiled tensor core.")
        self.mot_checkpoint_mixed_attn = False
        self.compile_training_layers = False

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        checkpointed_experts = [
            name
            for name in self.expert_order
            if bool(getattr(self.mixtures[name], "use_gradient_checkpointing", False))
        ]
        if checkpointed_experts:
            raise ValueError(
                "Wan expert gradient checkpointing is not supported by the compiled tensor core: "
                f"{checkpointed_experts}."
            )

        if amf1 is None:
            amf1 = {"mode": "off"}
        if not isinstance(amf1, dict):
            raise ValueError(f"`amf1` must be a dict or None, got {type(amf1)}.")
        unexpected_amf1_fields = set(amf1) - {"mode"}
        if unexpected_amf1_fields:
            raise ValueError(
                "AMF-1 exposes only the frozen `mode` switch; unexpected fields: "
                f"{sorted(unexpected_amf1_fields)}."
            )
        self.amf1_mode = str(amf1.get("mode", "off")).strip().lower()
        if self.amf1_mode not in self._AMF1_MODE_CODE:
            raise ValueError(
                f"Unsupported AMF-1 mode {self.amf1_mode!r}; expected off, joint, or pure."
            )

        if amf_plus is None:
            amf_plus = {"mode": "off"}
        if not isinstance(amf_plus, dict):
            raise ValueError(
                f"`amf_plus` must be a dict or None, got {type(amf_plus)}."
            )
        unexpected_plus_fields = set(amf_plus) - {
            "mode",
            "source_mode",
            "direction",
        }
        if unexpected_plus_fields:
            raise ValueError(
                "AMF-plus exposes only frozen mode/source_mode/direction; unexpected "
                f"fields: {sorted(unexpected_plus_fields)}."
            )
        self.amf_plus_mode = str(amf_plus.get("mode", "off")).strip().lower()
        if self.amf_plus_mode not in self._AMF_PLUS_MODE_CODE:
            raise ValueError(
                f"Unsupported AMF-plus mode {self.amf_plus_mode!r}; "
                "expected off or joint."
            )
        self.amf_plus_source_mode = str(
            amf_plus.get("source_mode", "early")
        ).strip().lower()
        if self.amf_plus_source_mode not in self._AMF_PLUS_SOURCE_MODE_CODE:
            raise ValueError(
                f"Unsupported AMF-plus source_mode {self.amf_plus_source_mode!r}; "
                "expected early or late_self."
            )
        self.amf_plus_direction = str(
            amf_plus.get("direction", "forward")
        ).strip().lower()
        if self.amf_plus_direction not in self._AMF_PLUS_DIRECTION_CODE:
            raise ValueError(
                f"Unsupported AMF-plus direction {self.amf_plus_direction!r}; "
                "expected forward, reverse, or bidirectional."
            )
        if (
            self.amf_plus_direction != "forward"
            and self.amf_plus_source_mode != "early"
        ):
            raise ValueError(
                "Reverse/bidirectional AMF-plus requires source_mode='early'."
            )
        if self.amf1_mode != "off" and self.amf_plus_mode != "off":
            raise ValueError("AMF-1 and AMF-plus are mutually exclusive paper arms.")

        self.amf1_layers = nn.ModuleList()
        if self.amf1_mode != "off":
            identity = torch.tensor(
                [
                    self.AMF1_SCHEMA_VERSION,
                    self._AMF1_MODE_CODE[self.amf1_mode],
                    *self.AMF1_LAGS,
                ],
                dtype=torch.int64,
            )
            self.register_buffer("_amf1_identity", identity, persistent=True)
            video_expert = self.mixtures["video"]
            action_expert = self.mixtures["action"]
            attention_dim = self.num_heads * self.attn_head_dim
            # AMF layers are copy-initialized. Preserve the baseline CPU RNG
            # trajectory so modules constructed later keep identical weights.
            with torch.random.fork_rng(devices=[]):
                for video_block, action_block in zip(
                    video_expert.blocks, action_expert.blocks
                ):
                    layer = AMF1EDLayer(
                        attn_dim=attention_dim,
                        action_hidden_dim=int(action_block.self_attn.o.out_features),
                        num_heads=self.num_heads,
                        lags=self.AMF1_LAGS,
                    ).to(
                        device=video_block.self_attn.k.weight.device,
                        dtype=video_block.self_attn.k.weight.dtype,
                    )
                    layer.initialize_from_blocks(video_block, action_block)
                    self.amf1_layers.append(layer)

        self.amf_plus_layers = nn.ModuleList()
        if self.amf_plus_mode != "off":
            identity = torch.tensor(
                [
                    self.AMF_PLUS_SCHEMA_VERSION,
                    self._AMF_PLUS_MODE_CODE[self.amf_plus_mode],
                    self._AMF_PLUS_SOURCE_MODE_CODE[self.amf_plus_source_mode],
                    self._AMF_PLUS_DIRECTION_CODE[self.amf_plus_direction],
                    *self.AMF_PLUS_LAGS,
                ],
                dtype=torch.int64,
            )
            self.register_buffer("_amf_plus_identity", identity, persistent=True)
            video_expert = self.mixtures["video"]
            attention_dim = self.num_heads * self.attn_head_dim
            # Pair K/V are copy-initialized and the residual gate is exactly
            # zero. Preserve the baseline CPU RNG trajectory as in AMF-1.
            with torch.random.fork_rng(devices=[]):
                for video_block in video_expert.blocks:
                    layer = AMFPlusLayer(
                        attn_dim=attention_dim,
                        num_heads=self.num_heads,
                        lags=self.AMF_PLUS_LAGS,
                        source_mode=self.amf_plus_source_mode,
                        direction=self.amf_plus_direction,
                    ).to(
                        device=video_block.self_attn.k.weight.device,
                        dtype=video_block.self_attn.k.weight.dtype,
                    )
                    layer.initialize_from_video_block(video_block)
                    self.amf_plus_layers.append(layer)
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")
        if self.amf1_enabled:
            logger.info(
                "  AMF-1: mode=%s, lags=%s, num_params=%.2f B",
                self.amf1_mode,
                self.AMF1_LAGS,
                sum(parameter.numel() for parameter in self.amf1_layers.parameters()) / 1e9,
            )
        if self.amf_plus_enabled:
            logger.info(
                "  AMF-plus: mode=%s, source_mode=%s, direction=%s, lags=%s, num_params=%.2f B",
                self.amf_plus_mode,
                self.amf_plus_source_mode,
                self.amf_plus_direction,
                self.AMF_PLUS_LAGS,
                sum(parameter.numel() for parameter in self.amf_plus_layers.parameters()) / 1e9,
            )

    @property
    def amf1_enabled(self) -> bool:
        return self.amf1_mode != "off"

    @property
    def amf_plus_enabled(self) -> bool:
        return self.amf_plus_mode != "off"

    @property
    def mechanism_enabled(self) -> bool:
        return self.amf1_enabled or self.amf_plus_enabled

    def amf1_checkpoint_metadata(self) -> dict:
        return {
            "schema_version": self.AMF1_SCHEMA_VERSION,
            "mode": self.amf1_mode,
            "lags": list(self.AMF1_LAGS),
        }

    def latest_amf1_stats(self) -> dict[str, torch.Tensor]:
        if not self.amf1_enabled or not self.amf1_layers:
            return {}
        return self.amf1_layers[0].latest_stats()

    def amf_plus_checkpoint_metadata(self) -> dict:
        return {
            "schema_version": self.AMF_PLUS_SCHEMA_VERSION,
            "mode": self.amf_plus_mode,
            "source_mode": self.amf_plus_source_mode,
            "direction": self.amf_plus_direction,
            "lags": list(self.AMF_PLUS_LAGS),
        }

    def latest_amf_plus_stats(self) -> dict[str, torch.Tensor]:
        if not self.amf_plus_enabled or not self.amf_plus_layers:
            return {}
        return self.amf_plus_layers[0].latest_stats()

    def validate_amf1_checkpoint_metadata(self, metadata: Optional[dict]) -> None:
        if not self.amf1_enabled:
            if metadata is not None:
                raise ValueError(
                    "AMF-1 checkpoint cannot be loaded into the baseline/off arm."
                )
            return
        expected = self.amf1_checkpoint_metadata()
        if not isinstance(metadata, dict):
            raise ValueError(
                "Checkpoint has no valid AMF-1 identity for active mode "
                f"{self.amf1_mode!r}."
            )
        normalized = {
            "schema_version": metadata.get("schema_version"),
            "mode": metadata.get("mode"),
            "source_mode": metadata.get("source_mode"),
            "lags": list(metadata.get("lags", [])),
        }
        if normalized != expected:
            raise ValueError(
                "AMF-1 checkpoint identity mismatch: "
                f"checkpoint={normalized}, current={expected}."
            )

    def validate_amf_plus_checkpoint_metadata(
        self, metadata: Optional[dict]
    ) -> None:
        if not self.amf_plus_enabled:
            if metadata is not None:
                raise ValueError(
                    "AMF-plus checkpoint cannot be loaded into another paper arm."
                )
            return
        expected = self.amf_plus_checkpoint_metadata()
        if not isinstance(metadata, dict):
            raise ValueError(
                "Checkpoint has no valid AMF-plus identity for active mode "
                f"{self.amf_plus_mode!r}."
            )
        normalized = {
            "schema_version": metadata.get("schema_version"),
            "mode": metadata.get("mode"),
            "source_mode": metadata.get("source_mode"),
            "direction": metadata.get("direction"),
            "lags": list(metadata.get("lags", [])),
        }
        if normalized != expected:
            raise ValueError(
                "AMF-plus checkpoint identity mismatch: "
                f"checkpoint={normalized}, current={expected}."
            )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        if self.amf1_enabled:
            identity_key = prefix + "_amf1_identity"
            incoming = state_dict.get(identity_key)
            if incoming is None:
                error_msgs.append(
                    f"Missing {identity_key!r} for AMF-1 mode={self.amf1_mode!r}."
                )
            elif not torch.equal(
                incoming.detach().to(device="cpu", dtype=torch.int64),
                self._amf1_identity.detach().to(device="cpu", dtype=torch.int64),
            ):
                error_msgs.append(
                    "AMF-1 state identity mismatch for "
                    f"{identity_key!r}: checkpoint={incoming.detach().cpu().tolist()} "
                    f"current={self._amf1_identity.detach().cpu().tolist()}."
                )
        if self.amf_plus_enabled:
            identity_key = prefix + "_amf_plus_identity"
            incoming = state_dict.get(identity_key)
            if incoming is None:
                error_msgs.append(
                    f"Missing {identity_key!r} for AMF-plus "
                    f"mode={self.amf_plus_mode!r}."
                )
            elif not torch.equal(
                incoming.detach().to(device="cpu", dtype=torch.int64),
                self._amf_plus_identity.detach().to(device="cpu", dtype=torch.int64),
            ):
                error_msgs.append(
                    "AMF-plus state identity mismatch for "
                    f"{identity_key!r}: checkpoint={incoming.detach().cpu().tolist()} "
                    f"current={self._amf_plus_identity.detach().cpu().tolist()}."
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        return flash_attention(
            q=q_cat,
            k=k_cat,
            v=v_cat,
            num_heads=self.num_heads,
            ctx_mask=attn_mask,
        )

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    @staticmethod
    def _apply_expert_post_block_tensor(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        x = x + block.cross_attn(
            block.norm3(x),
            context,
            ctx_mask=context_mask.unsqueeze(1),
        )
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

    @staticmethod
    def _apply_action_post_block_tensor_amf1(
        block,
        residual_x: torch.Tensor,
        base_mixed_attn_out: Optional[torch.Tensor],
        amf1_attention_update: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        *,
        use_base_attention_output: bool,
    ) -> torch.Tensor:
        """Apply AMF inside the official Action residual gate.

        Joint mode adds ED to the baseline mixed-attention projection. Pure
        mode removes only the baseline Action mixed-attention projection.
        Cross-attention and the Action MLP remain byte-for-byte equivalent to
        the baseline formula.
        """

        attention_update = amf1_attention_update
        if use_base_attention_output:
            if base_mixed_attn_out is None:
                raise ValueError("Joint AMF-1 requires baseline Action attention.")
            attention_update = block.self_attn.o(base_mixed_attn_out) + attention_update
        x = block.gate(residual_x, gate_msa, attention_update)
        x = x + block.cross_attn(
            block.norm3(x),
            context,
            ctx_mask=context_mask.unsqueeze(1),
        )
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

    @staticmethod
    def _apply_action_post_block_tensor_amf_plus(
        block,
        residual_x: torch.Tensor,
        base_mixed_attn_out: torch.Tensor,
        amf_plus_attended: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Add gated AMF-plus heads through the shared Action output map.

        With a zero AMF-plus head gate this performs the same projection,
        residual gate, cross-attention and MLP operations as the official
        Joint layer. The shared output projection is intentionally called
        once on the sum to preserve both semantics and kernel shape.
        """

        attention_update = block.self_attn.o(
            base_mixed_attn_out + amf_plus_attended
        )
        x = block.gate(residual_x, gate_msa, attention_update)
        x = x + block.cross_attn(
            block.norm3(x),
            context,
            ctx_mask=context_mask.unsqueeze(1),
        )
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        return block.gate(x, gate_mlp, block.ffn(mlp_input))

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        # Use the action query rows from the joint [video+action] mask.
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Action query/key/value are still step-dependent and must be recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            # Mixed attention: action queries attend to cached video K/V plus current action K/V.
            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def prefill_video_cache_tensor(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        video_attention_mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        expert = self.mixtures["video"]
        x = video_tokens
        cache_k_list: list[torch.Tensor] = []
        cache_v_list: list[torch.Tensor] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                _use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            mixed = flash_attention(
                q=q,
                k=k,
                v=v,
                num_heads=self.num_heads,
                ctx_mask=video_attention_mask.to(device=q.device),
            )
            x = self._apply_expert_post_block_tensor(
                block=block,
                residual_x=residual_x,
                mixed_attn_out=mixed,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                context=video_context,
                context_mask=video_context_mask,
            )
            cache_k_list.append(k)
            cache_v_list.append(v)
        return cache_k_list, cache_v_list

    def forward_action_with_video_cache_tensor(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        video_cache_k: list[torch.Tensor],
        video_cache_v: list[torch.Tensor],
        action_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                _use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            mixed = flash_attention(
                q=q_action,
                k=torch.cat([video_cache_k[layer_idx], k_action], dim=1),
                v=torch.cat([video_cache_v[layer_idx], v_action], dim=1),
                num_heads=self.num_heads,
                ctx_mask=action_attention_mask.to(device=q_action.device),
            )
            x = self._apply_expert_post_block_tensor(
                block=block,
                residual_x=residual_x,
                mixed_attn_out=mixed,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                context=action_context,
                context_mask=action_context_mask,
            )
        return x

    def _forward_joint_layer(
        self,
        video_block: nn.Module,
        action_block: nn.Module,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_expert = self.mixtures["video"]
        action_expert = self.mixtures["action"]
        (
            q_video,
            k_video,
            v_video,
            residual_video,
            gate_msa_video,
            shift_mlp_video,
            scale_mlp_video,
            gate_mlp_video,
            _video_checkpointing,
        ) = self._build_expert_attention_io(
            expert=video_expert,
            block=video_block,
            x=video_tokens,
            freqs=video_freqs,
            t_mod=video_t_mod,
        )
        (
            q_action,
            k_action,
            v_action,
            residual_action,
            gate_msa_action,
            shift_mlp_action,
            scale_mlp_action,
            gate_mlp_action,
            _action_checkpointing,
        ) = self._build_expert_attention_io(
            expert=action_expert,
            block=action_block,
            x=action_tokens,
            freqs=action_freqs,
            t_mod=action_t_mod,
        )
        mixed = flash_attention(
            q=torch.cat([q_video, q_action], dim=1),
            k=torch.cat([k_video, k_action], dim=1),
            v=torch.cat([v_video, v_action], dim=1),
            num_heads=self.num_heads,
            ctx_mask=attention_mask.to(device=q_video.device),
        )
        video_seq_len = video_tokens.shape[1]
        return (
            self._apply_expert_post_block_tensor(
                block=video_block,
                residual_x=residual_video,
                mixed_attn_out=mixed[:, :video_seq_len],
                gate_msa=gate_msa_video,
                shift_mlp=shift_mlp_video,
                scale_mlp=scale_mlp_video,
                gate_mlp=gate_mlp_video,
                context=video_context,
                context_mask=video_context_mask,
            ),
            self._apply_expert_post_block_tensor(
                block=action_block,
                residual_x=residual_action,
                mixed_attn_out=mixed[:, video_seq_len:],
                gate_msa=gate_msa_action,
                shift_mlp=shift_mlp_action,
                scale_mlp=scale_mlp_action,
                gate_mlp=gate_mlp_action,
                context=action_context,
                context_mask=action_context_mask,
            ),
        )

    def _forward_joint_layer_amf1(
        self,
        video_block: nn.Module,
        action_block: nn.Module,
        amf1_layer: AMF1EDLayer,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        video_tokens_per_frame: int,
        collect_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AMF extension of one official compiled-core layer.

        This method is never entered by the baseline/off arm. Keeping it
        separate makes the original `_forward_joint_layer` an auditable,
        unchanged control implementation.
        """

        (
            shift_msa_video,
            scale_msa_video,
            gate_msa_video,
            shift_mlp_video,
            scale_mlp_video,
            gate_mlp_video,
        ) = self._split_modulation(video_block, video_t_mod)
        video_attn_input = modulate(
            video_block.norm1(video_tokens), shift_msa_video, scale_msa_video
        )
        q_video_pre_rope = video_block.self_attn.norm_q(
            video_block.self_attn.q(video_attn_input)
        )
        k_video = video_block.self_attn.norm_k(
            video_block.self_attn.k(video_attn_input)
        )
        v_video = video_block.self_attn.v(video_attn_input)
        q_video = rope_apply(q_video_pre_rope, video_freqs, video_block.num_heads)
        k_video = rope_apply(k_video, video_freqs, video_block.num_heads)

        (
            shift_msa_action,
            scale_msa_action,
            gate_msa_action,
            shift_mlp_action,
            scale_mlp_action,
            gate_mlp_action,
        ) = self._split_modulation(action_block, action_t_mod)
        action_attn_input = modulate(
            action_block.norm1(action_tokens), shift_msa_action, scale_msa_action
        )
        q_action_pre_rope = action_block.self_attn.norm_q(
            action_block.self_attn.q(action_attn_input)
        )
        q_action = rope_apply(
            q_action_pre_rope, action_freqs, action_block.num_heads
        )

        base_action_mixed = None
        if self.amf1_mode == "joint":
            k_action = action_block.self_attn.norm_k(
                action_block.self_attn.k(action_attn_input)
            )
            v_action = action_block.self_attn.v(action_attn_input)
            k_action = rope_apply(k_action, action_freqs, action_block.num_heads)
            mixed = flash_attention(
                q=torch.cat([q_video, q_action], dim=1),
                k=torch.cat([k_video, k_action], dim=1),
                v=torch.cat([v_video, v_action], dim=1),
                num_heads=self.num_heads,
                ctx_mask=attention_mask.to(device=q_video.device),
            )
            video_seq_len = video_tokens.shape[1]
            video_mixed = mixed[:, :video_seq_len]
            base_action_mixed = mixed[:, video_seq_len:]
        else:
            video_seq_len = video_tokens.shape[1]
            video_mixed = flash_attention(
                q=q_video,
                k=k_video,
                v=v_video,
                num_heads=self.num_heads,
                ctx_mask=attention_mask[:video_seq_len, :video_seq_len].to(
                    device=q_video.device
                ),
            )

        bank = amf1_layer.build_bank(
            video_query=q_video,
            video_key=k_video,
            video_value=v_video,
            video_freqs=video_freqs,
            video_tokens_per_frame=video_tokens_per_frame,
            action_sequence=action_tokens.shape[1],
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            collect_stats=collect_stats,
            validate_mask=collect_stats,
        )
        action_ed_query = amf1_layer.action_query(q_action_pre_rope)
        action_ed_attended = self._mixed_attention(
            q_cat=action_ed_query,
            k_cat=bank.key,
            v_cat=bank.value,
            attention_mask=bank.action_mask,
        )
        action_ed_update = amf1_layer.project_output(action_ed_attended)

        return (
            self._apply_expert_post_block_tensor(
                block=video_block,
                residual_x=video_tokens,
                mixed_attn_out=video_mixed,
                gate_msa=gate_msa_video,
                shift_mlp=shift_mlp_video,
                scale_mlp=scale_mlp_video,
                gate_mlp=gate_mlp_video,
                context=video_context,
                context_mask=video_context_mask,
            ),
            self._apply_action_post_block_tensor_amf1(
                block=action_block,
                residual_x=action_tokens,
                base_mixed_attn_out=base_action_mixed,
                amf1_attention_update=action_ed_update,
                gate_msa=gate_msa_action,
                shift_mlp=shift_mlp_action,
                scale_mlp=scale_mlp_action,
                gate_mlp=gate_mlp_action,
                context=action_context,
                context_mask=action_context_mask,
                use_base_attention_output=self.amf1_mode == "joint",
            ),
        )

    def _forward_joint_layer_amf_plus(
        self,
        video_block: nn.Module,
        action_block: nn.Module,
        amf_plus_layer: AMFPlusLayer,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        video_tokens_per_frame: int,
        collect_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """AMF-plus extension of one unchanged official Joint layer."""

        (
            shift_msa_video,
            scale_msa_video,
            gate_msa_video,
            shift_mlp_video,
            scale_mlp_video,
            gate_mlp_video,
        ) = self._split_modulation(video_block, video_t_mod)
        video_attn_input = modulate(
            video_block.norm1(video_tokens), shift_msa_video, scale_msa_video
        )
        q_video_pre_rope = video_block.self_attn.norm_q(
            video_block.self_attn.q(video_attn_input)
        )
        k_video = video_block.self_attn.norm_k(
            video_block.self_attn.k(video_attn_input)
        )
        v_video = video_block.self_attn.v(video_attn_input)
        q_video = rope_apply(q_video_pre_rope, video_freqs, video_block.num_heads)
        k_video = rope_apply(k_video, video_freqs, video_block.num_heads)

        (
            shift_msa_action,
            scale_msa_action,
            gate_msa_action,
            shift_mlp_action,
            scale_mlp_action,
            gate_mlp_action,
        ) = self._split_modulation(action_block, action_t_mod)
        action_attn_input = modulate(
            action_block.norm1(action_tokens), shift_msa_action, scale_msa_action
        )
        q_action_pre_rope = action_block.self_attn.norm_q(
            action_block.self_attn.q(action_attn_input)
        )
        k_action = action_block.self_attn.norm_k(
            action_block.self_attn.k(action_attn_input)
        )
        v_action = action_block.self_attn.v(action_attn_input)
        q_action = rope_apply(
            q_action_pre_rope, action_freqs, action_block.num_heads
        )
        k_action = rope_apply(k_action, action_freqs, action_block.num_heads)

        mixed = flash_attention(
            q=torch.cat([q_video, q_action], dim=1),
            k=torch.cat([k_video, k_action], dim=1),
            v=torch.cat([v_video, v_action], dim=1),
            num_heads=self.num_heads,
            ctx_mask=attention_mask.to(device=q_video.device),
        )
        video_seq_len = video_tokens.shape[1]
        video_mixed = mixed[:, :video_seq_len]
        base_action_mixed = mixed[:, video_seq_len:]

        plus_query = amf_plus_layer.action_query(q_action_pre_rope)
        bank_directions = (
            ("forward", "reverse")
            if self.amf_plus_direction == "bidirectional"
            else (self.amf_plus_direction,)
        )
        plus_attended = None
        for bank_direction in bank_directions:
            bank = amf_plus_layer.build_bank(
                video_query=q_video,
                video_key=k_video,
                video_value=v_video,
                video_freqs=video_freqs,
                video_tokens_per_frame=video_tokens_per_frame,
                action_sequence=action_tokens.shape[1],
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                collect_stats=collect_stats,
                validate_mask=collect_stats,
                bank_direction=bank_direction,
            )
            # Each direction owns a separate action-to-bank softmax.  Only the
            # large Pair K/V projection and K-Norm above are shared.
            bank_attended = self._mixed_attention(
                q_cat=plus_query,
                k_cat=bank.key,
                v_cat=bank.value,
                attention_mask=bank.action_mask,
            )
            bank_attended = amf_plus_layer.gated_residual(
                bank_attended, bank_direction=bank_direction
            )
            plus_attended = (
                bank_attended
                if plus_attended is None
                else plus_attended + bank_attended
            )
        assert plus_attended is not None

        return (
            self._apply_expert_post_block_tensor(
                block=video_block,
                residual_x=video_tokens,
                mixed_attn_out=video_mixed,
                gate_msa=gate_msa_video,
                shift_mlp=shift_mlp_video,
                scale_mlp=scale_mlp_video,
                gate_mlp=gate_mlp_video,
                context=video_context,
                context_mask=video_context_mask,
            ),
            self._apply_action_post_block_tensor_amf_plus(
                block=action_block,
                residual_x=action_tokens,
                base_mixed_attn_out=base_action_mixed,
                amf_plus_attended=plus_attended,
                gate_msa=gate_msa_action,
                shift_mlp=shift_mlp_action,
                scale_mlp=scale_mlp_action,
                gate_mlp=gate_mlp_action,
                context=action_context,
                context_mask=action_context_mask,
            ),
        )

    def forward_joint_core(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        action_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        action_t_mod: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        video_tokens_per_frame: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.amf_plus_enabled:
            if video_tokens_per_frame is None or int(video_tokens_per_frame) <= 0:
                raise ValueError(
                    "AMF-plus requires positive `video_tokens_per_frame`."
                )
            if self.training and self.compile_training_layers:
                raise ValueError(
                    "AMF-plus does not enable the rejected torch.compile path."
                )
            x_video = video_tokens
            x_action = action_tokens
            for layer_idx in range(self.num_layers):
                x_video, x_action = self._forward_joint_layer_amf_plus(
                    video_block=self.mixtures["video"].blocks[layer_idx],
                    action_block=self.mixtures["action"].blocks[layer_idx],
                    amf_plus_layer=self.amf_plus_layers[layer_idx],
                    video_tokens=x_video,
                    action_tokens=x_action,
                    video_freqs=video_freqs,
                    action_freqs=action_freqs,
                    video_t_mod=video_t_mod,
                    action_t_mod=action_t_mod,
                    video_context=video_context,
                    video_context_mask=video_context_mask,
                    action_context=action_context,
                    action_context_mask=action_context_mask,
                    attention_mask=attention_mask,
                    video_tokens_per_frame=int(video_tokens_per_frame),
                    collect_stats=layer_idx == 0,
                )
            return x_video, x_action

        if self.amf1_enabled:
            if video_tokens_per_frame is None or int(video_tokens_per_frame) <= 0:
                raise ValueError("AMF-1 requires positive `video_tokens_per_frame`.")
            if self.training and self.compile_training_layers:
                raise ValueError(
                    "AMF-1 does not enable the optional torch.compile layer path."
                )
            x_video = video_tokens
            x_action = action_tokens
            for layer_idx in range(self.num_layers):
                x_video, x_action = self._forward_joint_layer_amf1(
                    video_block=self.mixtures["video"].blocks[layer_idx],
                    action_block=self.mixtures["action"].blocks[layer_idx],
                    amf1_layer=self.amf1_layers[layer_idx],
                    video_tokens=x_video,
                    action_tokens=x_action,
                    video_freqs=video_freqs,
                    action_freqs=action_freqs,
                    video_t_mod=video_t_mod,
                    action_t_mod=action_t_mod,
                    video_context=video_context,
                    video_context_mask=video_context_mask,
                    action_context=action_context,
                    action_context_mask=action_context_mask,
                    attention_mask=attention_mask,
                    video_tokens_per_frame=int(video_tokens_per_frame),
                    collect_stats=layer_idx == 0,
                )
            return x_video, x_action

        if self.training and self.compile_training_layers and not hasattr(self, "_compiled_joint_layer"):
            self._compiled_joint_layer = torch.compile(
                self._forward_joint_layer,
                fullgraph=True,
            )

        x_video = video_tokens
        x_action = action_tokens
        for layer_idx in range(self.num_layers):
            layer = (
                self._compiled_joint_layer
                if self.training and self.compile_training_layers
                else self._forward_joint_layer
            )
            x_video, x_action = layer(
                video_block=self.mixtures["video"].blocks[layer_idx],
                action_block=self.mixtures["action"].blocks[layer_idx],
                video_tokens=x_video,
                action_tokens=x_action,
                video_freqs=video_freqs,
                action_freqs=action_freqs,
                video_t_mod=video_t_mod,
                action_t_mod=action_t_mod,
                video_context=video_context,
                video_context_mask=video_context_mask,
                action_context=action_context,
                action_context_mask=action_context_mask,
                attention_mask=attention_mask,
            )
        return x_video, x_action

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all
