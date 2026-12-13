import unittest
import copy

import torch

from diffsynth.models.rgb_pair_flow_action_amf import (
    RGBPairActionAMF,
    RGBPairCarrier,
    RGBPairFlowAMF,
)
from training.action_dit import ActionExpertIDM, ActionVideoCrossAttention
from diffsynth.models.wan_video_dit import DiTBlock
from diffsynth.pipelines.wan_video_dual_stream import _dual_stream_block_fn


class RGBPairFlowActionAMFTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.video_dim = 64
        self.action_dim = 64
        self.heads = 4
        self.grid = (3, 2, 3)
        self.spatial = 6
        self.tokens = 18
        self.action_sequence = 8

    def _flow_module(self, **kwargs):
        return RGBPairFlowAMF(
            self.video_dim, self.heads, lags=(), **kwargs
        )

    def _carrier(self, module, batch=2):
        query = torch.randn(batch, self.tokens, self.video_dim)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        return module.build_carrier(
            rgb_query_rope=query,
            rgb_key_rope=key,
            rgb_value=value,
            rgb_grid=self.grid,
            action_sequence=self.action_sequence,
        )

    def test_all_valid_lags_and_action_time_units(self):
        module = self._flow_module()
        layout = module.layout_factory.pair(
            self.grid, self.action_sequence, torch.device("cpu")
        )
        self.assertEqual(layout.endpoints.tolist(), [1, 2, 2])
        self.assertEqual(layout.early_frames.tolist(), [0, 1, 0])
        self.assertEqual(layout.actions_per_transition, 4)
        self.assertEqual(
            layout.pair_spans.reshape(3, self.spatial)[:, 0].tolist(),
            [-4, -4, -8],
        )
        self.assertEqual(
            layout.anchor_times.reshape(3, self.spatial)[:, 0].tolist(),
            [0, 4, 0],
        )

    def test_flow_query_has_zero_span_and_spatial_coordinates(self):
        module = self._flow_module()
        span, anchor, y, x, spatial = module.layout_factory.flow_query(
            self.grid, self.action_sequence, torch.device("cpu")
        )
        self.assertEqual(spatial, self.spatial)
        self.assertTrue(torch.equal(span, torch.zeros_like(span)))
        self.assertEqual(
            anchor.reshape(3, self.spatial)[:, 0].tolist(), [0, 4, 8]
        )
        self.assertGreater(torch.unique(y).numel(), 1)
        self.assertGreater(torch.unique(x).numel(), 1)

    def test_pair_key_is_del_rope_rotated_and_value_is_not(self):
        module = self._flow_module()
        carrier = self._carrier(module)
        bank = module.build_bank(carrier)
        raw_key, raw_value = module.pair_kv(carrier.tensor).chunk(2, dim=-1)
        raw_key = module.pair_norm_k(raw_key)
        self.assertTrue(torch.equal(bank.value, raw_value))
        self.assertFalse(torch.equal(bank.key, raw_key))

    def test_flow_zero_gate_equivalence_sentinel_and_gradient_order(self):
        module = self._flow_module()
        carrier = self._carrier(module)
        bank = module.build_bank(carrier)
        flow_query = torch.randn(
            2, self.tokens, self.video_dim, requires_grad=True
        )
        residual = module.attend_flow(
            flow_query_pre_rope=flow_query,
            flow_grid=self.grid,
            bank=bank,
        )
        self.assertTrue(torch.equal(residual, torch.zeros_like(residual)))
        residual.sum().backward()
        self.assertGreater(float(module.head_gate.grad.abs().sum()), 0.0)
        # A zero gate intentionally delays Pair projection gradients until the
        # residual gate opens; this is the expected zero-init optimization.
        self.assertIsNotNone(module.pair_kv.weight.grad)
        self.assertEqual(float(module.pair_kv.weight.grad.abs().sum()), 0.0)

        module.zero_grad(set_to_none=True)
        with torch.no_grad():
            module.head_gate.fill_(0.2)
        residual = module.attend_flow(
            flow_query_pre_rope=flow_query,
            flow_grid=self.grid,
            bank=module.build_bank(carrier),
        )
        self.assertTrue(
            torch.equal(
                residual[:, : self.spatial],
                torch.zeros_like(residual[:, : self.spatial]),
            )
        )
        self.assertGreater(
            float(residual[:, self.spatial :].detach().abs().sum()), 0.0
        )
        residual.square().mean().backward()
        self.assertGreater(float(module.pair_kv.weight.grad.abs().sum()), 0.0)

    def test_action_zero_gate_is_exact_baseline_and_gate_learns(self):
        baseline = ActionVideoCrossAttention(
            self.action_dim, 96, self.heads
        )
        method = ActionVideoCrossAttention(
            self.action_dim,
            96,
            self.heads,
            rgb_pair_action_amf=True,
        )
        incompatible = method.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        self.assertTrue(
            all("rgb_pair_action_amf" in key for key in incompatible.missing_keys)
        )
        x = torch.randn(2, 9, self.action_dim)
        ctx = torch.randn(2, 13, 96)
        carrier = RGBPairCarrier(
            tensor=torch.randn(2, 18, 96),
            rgb_grid=self.grid,
            action_sequence=self.action_sequence,
        )
        expected = baseline(x, ctx)
        actual = method(x, ctx, rgb_pair_carrier=carrier)
        self.assertTrue(torch.equal(actual, expected))
        actual.square().mean().backward()
        gate = method.rgb_pair_action_amf.head_gate
        self.assertGreater(float(gate.grad.abs().sum()), 0.0)

    def test_dual_stream_zero_gate_exact_and_no_duplicate_qkv(self):
        baseline = DiTBlock(
            has_image_input=False,
            dim=self.video_dim,
            num_heads=self.heads,
            ffn_dim=128,
        )
        method = copy.deepcopy(baseline)
        method.rgb_pair_flow_amf = self._flow_module()
        method.rgb_pair_flow_amf.initialize_from_self_attention(
            method.self_attn
        )
        rgb = torch.randn(2, self.tokens, self.video_dim)
        flow = torch.randn_like(rgb)
        context = torch.randn(2, 5, self.video_dim)
        t_mod = torch.randn(2, 6, self.video_dim)
        freqs = torch.ones(
            self.tokens,
            1,
            self.video_dim // self.heads // 2,
            dtype=torch.complex64,
        )

        counts = {"q": 0, "k": 0, "v": 0}
        hooks = []
        for name in counts:
            hooks.append(
                getattr(method.self_attn, name).register_forward_hook(
                    lambda _m, _a, _o, _name=name: counts.__setitem__(
                        _name, counts[_name] + 1
                    )
                )
            )
        expected = _dual_stream_block_fn(
            baseline,
            rgb,
            flow,
            context,
            t_mod,
            freqs,
            freqs,
            self.tokens,
        )
        actual = _dual_stream_block_fn(
            method,
            rgb,
            flow,
            context,
            t_mod,
            freqs,
            freqs,
            self.tokens,
            rgb_grid=self.grid,
            flow_grid=self.grid,
            amf_action_sequence=self.action_sequence,
        )
        for hook in hooks:
            hook.remove()
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[1], expected[1]))
        # One projection per stream: RGB + Flow.  The RGB Pair branch reuses
        # these tensors and does not add a third q/k/v call.
        self.assertEqual(counts, {"q": 2, "k": 2, "v": 2})

    def test_action_pair_cache_is_numerically_identical(self):
        model = ActionExpertIDM(
            dim=self.action_dim,
            video_dim=96,
            num_heads=self.heads,
            num_layers=2,
            ffn_dim=128,
            freq_dim=32,
            action_dim=14,
            max_action_len=9,
            text_context_dim=32,
            joint_state_dim=14,
            rgb_pair_action_amf=True,
        ).eval()
        with torch.no_grad():
            for block in model.blocks:
                block.cross_attn.rgb_pair_action_amf.head_gate.fill_(0.2)
            actions = torch.randn(2, 9, 14)
            timestep = torch.tensor([100.0, 700.0])
            ctx = [torch.randn(2, 13, 96) for _ in range(2)]
            carriers = [
                RGBPairCarrier(
                    tensor=torch.randn(2, 18, 96),
                    rgb_grid=self.grid,
                    action_sequence=self.action_sequence,
                )
                for _ in range(2)
            ]
            text = torch.randn(2, 5, 32)
            state = torch.randn(2, 14)
            cond_t = torch.tensor([0.0, 500.0])
            expected = model(
                actions,
                timestep,
                ctx,
                text_context=text,
                joint_state=state,
                cond_timestep=cond_t,
                rgb_pair_carriers=carriers,
            )
            cache = model.prepare_conditioning_cache(
                video_layer_feats=ctx,
                action_sequence_length=actions.shape[1],
                text_context=text,
                joint_state=state,
                cond_timestep=cond_t,
                rgb_pair_carriers=carriers,
            )
            actual = model(
                actions,
                timestep,
                ctx,
                text_context=text,
                joint_state=state,
                cond_timestep=cond_t,
                conditioning_cache=cache,
            )
        self.assertTrue(torch.equal(actual, expected))

    def test_legacy_and_rgb_pair_paths_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            ActionExpertIDM(
                dim=64,
                video_dim=96,
                num_heads=4,
                num_layers=1,
                ffn_dim=128,
                action_dim=14,
                first_order_amf=True,
                rgb_pair_action_amf=True,
            )

    def test_enabling_pair_modules_preserves_base_initialization_rng(self):
        kwargs = dict(
            dim=64,
            video_dim=96,
            num_heads=4,
            num_layers=2,
            ffn_dim=128,
            freq_dim=32,
            action_dim=14,
            max_action_len=9,
            text_context_dim=32,
            joint_state_dim=14,
        )
        torch.manual_seed(101)
        baseline = ActionExpertIDM(**kwargs)
        baseline_next_random = torch.rand(8)

        torch.manual_seed(101)
        method = ActionExpertIDM(**kwargs, rgb_pair_action_amf=True)
        method_next_random = torch.rand(8)

        method_state = method.state_dict()
        for name, value in baseline.state_dict().items():
            self.assertTrue(
                torch.equal(value, method_state[name]),
                msg=f"base parameter changed when enabling AMF: {name}",
            )
        self.assertTrue(torch.equal(baseline_next_random, method_next_random))


if __name__ == "__main__":
    unittest.main()
