from __future__ import annotations

import torch

from .constants import STREAMS


class RectifiedFlow:
    def __init__(self, sigma_min: float = 1.0e-5, sampling_steps: int = 32):
        self.sigma_min = float(sigma_min)
        self.sampling_steps = int(sampling_steps)

    def sample_sigma(self, batch: int, device: torch.device, generator=None) -> torch.Tensor:
        return torch.rand(batch, device=device, generator=generator).clamp(self.sigma_min, 1.0)

    def add_noise(self, target: dict[str, torch.Tensor], sigma: torch.Tensor, generator=None):
        noisy = {}
        for name in STREAMS:
            noise = torch.randn(target[name].shape, device=target[name].device, dtype=target[name].dtype, generator=generator)
            scale = sigma.reshape(-1, 1, 1)
            noisy[name] = (1.0 - scale) * target[name] + scale * noise
        return noisy

    @staticmethod
    def loss(
        prediction: dict[str, torch.Tensor], noisy: dict[str, torch.Tensor],
        target: dict[str, torch.Tensor], masks: dict[str, torch.Tensor] | None = None,
    ):
        losses = {}
        for name in STREAMS:
            squared = (
                (prediction[name] - noisy[name]) - (target[name] - noisy[name])
            ).pow(2)
            if masks is None:
                losses[name] = squared.mean()
            else:
                valid = masks[name][:, :, None].to(squared.dtype)
                losses[name] = (squared * valid).sum() / (
                    valid.sum() * squared.shape[-1]
                ).clamp_min(1.0)
        return torch.stack(list(losses.values())).mean(), losses

    @torch.no_grad()
    def sample(
        self, model, context: dict[str, torch.Tensor], generator=None,
        target_times=None, context_times=None, target_masks=None, context_masks=None,
    ):
        cache = model.encode_context(context, context_times, context_masks)
        batch = next(iter(context.values())).shape[0]
        device = next(model.parameters()).device
        state = {
            name: torch.randn(
                (
                    batch,
                    target_times[name].shape[1] if target_times is not None else model.lengths[name],
                    model.output[name].out_features,
                ),
                device=device, generator=generator,
            )
            for name in STREAMS
        }
        sigmas = torch.linspace(1.0, 0.0, self.sampling_steps + 1, device=device)
        was_training = model.training
        model.eval()
        for sigma, sigma_next in zip(sigmas, sigmas[1:]):
            prediction = model(
                state, sigma.expand(batch), context_cache=cache,
                target_times=target_times, context_times=context_times,
                target_masks=target_masks, context_masks=context_masks,
            )
            state = {
                name: state[name] + (prediction[name] - state[name]) / sigma.clamp_min(self.sigma_min) * (sigma - sigma_next)
                for name in STREAMS
            }
        model.train(was_training)
        return state
