from __future__ import annotations

import json
import hashlib
import math
import os
import random
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .constants import STREAMS
from .data import IMUPoseDataset, collate_variable_batch
from .flow import RectifiedFlow
from .model import (
    CrossOrderCTRoPERoute, DirectedTimeIntegralOperator, EventConditionedTowerFlow,
    GatedTimeIntegralKVInput, GenerationLayer, IMUPoseMoT,
)


def _device_batch(batch, device):
    moved = {
        section: {name: value.to(device, non_blocking=True) for name, value in batch[section].items()}
        for section in ("context", "target")
    }
    for section in ("context_time", "target_time", "context_mask", "target_mask"):
        if section in batch:
            moved[section] = {
                name: value.to(device, non_blocking=True) for name, value in batch[section].items()
            }
    if "scene" in batch:
        moved["scene"] = list(batch["scene"])
    return moved


def _batch_checksum(batch: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for scene in batch.get("scene", []):
        digest.update(str(scene).encode())
        digest.update(b"\0")
    for section in ("context_time", "target_time", "context_mask", "target_mask"):
        for name, value in sorted(batch.get(section, {}).items()):
            tensor = value.detach().reshape(-1)
            sample = torch.cat((tensor[:16], tensor[-16:])) if tensor.numel() > 16 else tensor
            digest.update(f"{section}:{name}:{tuple(value.shape)}".encode())
            digest.update(sample.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _tensor_mapping_checksum(mapping: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(mapping.items()):
        tensor = value.detach().reshape(-1)
        sample = torch.cat((tensor[:16], tensor[-16:])) if tensor.numel() > 16 else tensor
        digest.update(f"{name}:{tuple(value.shape)}:{value.dtype}".encode())
        digest.update(sample.float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def _tower_flow_metrics(model: torch.nn.Module) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, EventConditionedTowerFlow):
            continue
        values = {
            "flow_update_rms": module.last_flow_update_rms,
            "observation_gate_mean": module.last_observation_gate_mean,
            "observation_gate_std": module.last_observation_gate_std,
            "observation_gate_saturation": module.last_observation_gate_saturation,
        }
        if any(value is not None for value in values.values()):
            result[name] = {
                key: None if value is None else float(value) for key, value in values.items()
            }
    return {"tower_flow": result} if result else {}


@torch.no_grad()
def _ct_rope_metrics(model: torch.nn.Module) -> dict[str, Any]:
    if not isinstance(model, IMUPoseMoT):
        return {}
    log_scale = model.ct_rope_log_scale.detach().float()
    phase_gate = model.ct_rope_phase_gate.detach().float()
    log_scale_grad = model.ct_rope_log_scale.grad
    phase_gate_grad = model.ct_rope_phase_gate.grad
    return {
        "ct_rope": {
            "enabled": model.use_continuous_time_rope,
            "uses_index": model.continuous_time_rope_use_index,
            "learned_scale_enabled": model.continuous_time_rope_learned_scale,
            "phase_gate_enabled": model.continuous_time_rope_phase_gate,
            "log_scale": float(log_scale),
            "effective_scale": float(torch.exp(log_scale)),
            "phase_gate_raw": float(phase_gate),
            "phase_gate_effective": float(torch.tanh(phase_gate)),
            "log_scale_grad": (
                None if log_scale_grad is None else float(log_scale_grad.detach())
            ),
            "phase_gate_grad": (
                None if phase_gate_grad is None else float(phase_gate_grad.detach())
            ),
        }
    }


@torch.no_grad()
def _cross_order_ct_metrics(model: torch.nn.Module) -> dict[str, Any]:
    """Return detached cross-order diagnostics without changing the forward path."""
    if not isinstance(model, IMUPoseMoT):
        return {}
    routes: dict[str, dict[str, float | None]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, CrossOrderCTRoPERoute):
            continue
        if module.last_edge_update_rms is None:
            continue
        gate_grad = module.route_gate.grad
        routes[name] = {
            "edge_update_rms": float(module.last_edge_update_rms),
            "gated_update_rms": float(module.last_gated_update_rms),
            "attention_entropy": float(module.last_attention_entropy),
            "valid_edge_fraction": float(module.last_valid_edge_fraction),
            "effective_gate": float(module.effective_gate().detach()),
            "route_gate_grad": (
                None if gate_grad is None else float(gate_grad.detach())
            ),
        }
    gates = [abs(item["effective_gate"]) for item in routes.values()]
    gated_rms = [item["gated_update_rms"] for item in routes.values()]
    return {
        "cross_order_ct": {
            "enabled": model.use_cross_order_ct_rope,
            "carrier": model.cross_order_carrier,
            "time_geometry": model.cross_order_time_geometry,
            "active_route_count": len(routes),
            "effective_gate_abs_mean": (
                None if not gates else float(np.mean(gates))
            ),
            "gated_update_rms_mean": (
                None if not gated_rms else float(np.mean(gated_rms))
            ),
            "routes": routes,
        }
    }


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _lr_multiplier(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return max(step, 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def _kv_integral_gate_metrics(model: torch.nn.Module) -> dict[str, Any]:
    gates = {
        f"{module_name}.{source_name}": float(module.effective_gate(source_name))
        for module_name, module in model.named_modules()
        if isinstance(module, GatedTimeIntegralKVInput)
        for source_name in module.source_names
    }
    if not gates:
        return {}
    absolute = [abs(value) for value in gates.values()]
    return {
        "kv_integral_gates": gates,
        "kv_integral_gate_abs_mean": float(np.mean(absolute)),
        "kv_integral_gate_max_abs": float(max(absolute)),
    }


@torch.no_grad()
def _direct_integral_metrics(model: torch.nn.Module) -> dict[str, Any]:
    gates: dict[str, float] = {}
    branch_rms: dict[str, dict[str, float | None]] = {}
    for module_name, module in model.named_modules():
        if isinstance(module, DirectedTimeIntegralOperator) and module.gate is not None:
            gates[f"{module_name}.gate"] = float(module.gate.detach())
        if isinstance(module, GenerationLayer):
            qkv = module.last_cross_update_rms
            integral = module.last_integral_update_rms
            if qkv is None and integral is None:
                continue
            qkv_value = float(qkv) if qkv is not None else None
            integral_value = float(integral) if integral is not None else None
            ratio = (
                integral_value / max(qkv_value, 1.0e-12)
                if integral_value is not None and qkv_value is not None else None
            )
            branch_rms[module_name] = {
                "qkv": qkv_value, "integral": integral_value, "integral_over_qkv": ratio,
            }
    result: dict[str, Any] = {}
    if gates:
        absolute = [abs(value) for value in gates.values()]
        result.update({
            "direct_integral_gates": gates,
            "direct_integral_gate_abs_mean": float(np.mean(absolute)),
            "direct_integral_gate_max_abs": float(max(absolute)),
        })
    if branch_rms:
        result["branch_update_rms"] = branch_rms
    return result


@torch.no_grad()
def _validate(
    model, flow, loader, dataset, config, device, precision, seed: int,
) -> dict[str, float]:
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = {name: 0.0 for name in STREAMS}
    samples = 0
    for batch in loader:
        batch = _device_batch(batch, device)
        _prepare_pose_position_batch(batch, dataset, config)
        _apply_context_ablation(batch, config)
        batch_size = len(next(iter(batch["target"].values())))
        sigma = torch.full((batch_size,), 0.5, device=device)
        noisy = flow.add_noise(batch["target"], sigma, generator=generator)
        with _autocast(device, precision):
            prediction = model(
                noisy, sigma, clean_context=batch["context"],
                target_times=batch.get("target_time"),
                context_times=batch.get("context_time"),
                target_masks=batch.get("target_mask"),
                context_masks=batch.get("context_mask"),
            )
            _, losses = flow.loss(
                prediction, noisy, batch["target"], masks=batch.get("target_mask")
            )
        for name in STREAMS:
            totals[name] += float(losses[name]) * batch_size
        samples += batch_size
    model.train()
    result = {f"loss_{name}": value / samples for name, value in totals.items()}
    result["loss"] = sum(result.values()) / len(STREAMS)
    result["samples"] = samples
    return result


def _checkpoint_payload(
    model, optimizer, scheduler, config, manifest, step, best_loss,
    include_training_state: bool = True, best_pose_state_loss: float = float("inf"),
    flow_generator_state: torch.Tensor | None = None,
):
    payload = {
        "model": model.state_dict(),
        "config": config,
        "manifest": manifest,
        "step": step,
        "best_validation_loss": best_loss,
        "best_pose_state_loss": best_pose_state_loss,
    }
    if include_training_state:
        payload.update({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        })
        if flow_generator_state is not None:
            payload["flow_generator_state"] = flow_generator_state
    return payload


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    """Write a checkpoint completely before making it visible to readers."""
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, temporary)
        file_descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(file_descriptor)
        finally:
            os.close(file_descriptor)
        os.replace(temporary, destination)
        directory_descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json_save(payload: dict[str, Any], destination: Path) -> None:
    """Atomically publish a small JSON status file for read-only monitors."""
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _load_initial_model_state(
    model: torch.nn.Module, payload: dict[str, Any], operator: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    checkpoint_manifest = (
        payload.get("manifest", {}).get("sha256") or payload.get("manifest_sha256")
    )
    if checkpoint_manifest != manifest_sha256:
        raise ValueError("Initialization and dataset manifest hashes do not match")
    incompatible = model.load_state_dict(payload["model"], strict=False)
    missing = sorted(incompatible.missing_keys)
    unexpected = sorted(incompatible.unexpected_keys)
    if missing:
        raise ValueError(f"Initialization is missing model parameters: {missing}")
    allowed_fragment = {
        "qkv": ".time_integral.",
        "directed_dt_integral": ".cross_attn.",
        "hybrid_directed_dt_integral": None,
    }.get(operator)
    invalid_unexpected = (
        unexpected if allowed_fragment is None
        else [key for key in unexpected if allowed_fragment not in key]
    )
    if invalid_unexpected:
        raise ValueError(
            f"Unexpected initialization parameters for {operator}: {invalid_unexpected}"
        )
    return {
        "operator": operator,
        "loaded_parameter_count": len(payload["model"]) - len(unexpected),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "manifest_sha256": checkpoint_manifest,
    }


def _invocation_end_step(
    start_step: int, total_steps: int, max_steps_this_invocation: int | None,
) -> int:
    """Cap one process invocation without changing the frozen training config."""
    if start_step < 0 or total_steps < 0 or start_step > total_steps:
        raise ValueError(
            f"Invalid training step range: start={start_step}, total={total_steps}"
        )
    if max_steps_this_invocation is None:
        return total_steps
    if max_steps_this_invocation <= 0:
        raise ValueError("max_steps_this_invocation must be positive")
    return min(total_steps, start_step + max_steps_this_invocation)


def train_model(
    config: dict[str, Any], data_root: str | Path, output: str | Path,
    device: str = "cpu", resume: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
    max_steps_this_invocation: int | None = None,
    expected_init_state_sha256: str | None = None,
) -> Path:
    if resume is not None and init_checkpoint is not None:
        raise ValueError("resume and init_checkpoint are mutually exclusive")
    train_cfg = config["train"]
    seed = int(train_cfg["seed"])
    seed_all(seed)
    device_obj = torch.device(device)
    precision = str(train_cfg.get("precision", "fp32"))
    train_data, val_data = IMUPoseDataset(data_root, "train"), IMUPoseDataset(data_root, "val")
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_data, batch_size=int(train_cfg["batch_size"]), shuffle=True,
        num_workers=int(train_cfg["num_workers"]), drop_last=True, pin_memory=device_obj.type == "cuda",
        persistent_workers=int(train_cfg["num_workers"]) > 0, generator=loader_generator,
        collate_fn=collate_variable_batch if train_data.raw_async else None,
    )
    val_loader = DataLoader(
        val_data, batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=0,
        pin_memory=device_obj.type == "cuda",
        collate_fn=collate_variable_batch if val_data.raw_async else None,
    )
    model = IMUPoseMoT(config).to(device_obj)
    initialization_report = None
    if init_checkpoint is not None:
        payload = torch.load(init_checkpoint, map_location=device_obj, weights_only=False)
        if (
            expected_init_state_sha256 is not None
            and payload.get("state_sha256") != expected_init_state_sha256
        ):
            raise ValueError(
                "Initialization state hash does not match the frozen expected identity"
            )
        operator = str(config["model"].get("cross_stream_operator", "qkv"))
        initialization_report = _load_initial_model_state(
            model, payload, operator, train_data.manifest["sha256"]
        )
        initialization_report.update({
            "checkpoint": str(init_checkpoint),
            "seed": seed,
            "state_sha256": payload.get("state_sha256"),
        })
        # Model construction consumes a different number of random values for
        # B and C. Resetting here makes dropout and flow noise paired.
        seed_all(seed)
    flow = RectifiedFlow(float(config["flow"]["sigma_min"]), int(config["flow"]["sampling_steps"]))
    flow_generator = torch.Generator(device=device_obj).manual_seed(
        int(train_cfg.get("flow_noise_seed", seed + 1009))
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"])
    )
    total_steps = int(train_cfg["total_steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_multiplier(step, int(train_cfg.get("warmup_steps", 500)), total_steps)
    )
    destination = Path(output)
    protected_outputs = {
        "run_manifest.json", "train_metrics.jsonl", "validation_metrics.jsonl",
        "best.pt", "best_total.pt", "best_pose_state.pt", "last.pt",
    }
    if (
        destination.exists() and resume is None
        and any((destination / name).exists() for name in protected_outputs)
    ):
        raise FileExistsError(
            f"Refusing to mix a new run into non-empty output directory: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_manifest = {
        "config_sha256": config_sha256,
        "dataset_manifest_sha256": train_data.manifest["sha256"],
        "seed": seed,
        "device": str(device_obj),
        "precision": precision,
        "sampling_mode": train_data.manifest.get("sampling_mode", "regular"),
    }
    manifest_path = destination / "run_manifest.json"
    if resume is None:
        manifest_path.write_text(
            json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing_manifest != run_manifest:
            raise ValueError("Resume run manifest does not match current run")
    if initialization_report is not None:
        (destination / "initialization_report.json").write_text(
            json.dumps(initialization_report, indent=2, sort_keys=True)
        )
    metrics_path = destination / "train_metrics.jsonl"
    validation_path = destination / "validation_metrics.jsonl"
    start_step, best_loss, best_pose_state_loss = 0, float("inf"), float("inf")
    elapsed_offset = 0.0
    if resume:
        payload = torch.load(resume, map_location=device_obj, weights_only=False)
        if payload.get("manifest", {}).get("sha256") != train_data.manifest.get("sha256"):
            raise ValueError("Checkpoint and dataset manifest hashes do not match")
        if "optimizer" not in payload or "scheduler" not in payload:
            raise ValueError("Resume requires a full training checkpoint such as last.pt, not compact best.pt")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_step = int(payload["step"])
        best_loss = float(payload.get("best_validation_loss", best_loss))
        best_pose_state_loss = float(
            payload.get("best_pose_state_loss", best_pose_state_loss)
        )
        if metrics_path.exists():
            previous_records = [line for line in metrics_path.read_text().splitlines() if line.strip()]
            if previous_records:
                elapsed_offset = float(json.loads(previous_records[-1]).get("elapsed_seconds", 0.0))
        rng = payload.get("rng")
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"].cpu())
            if device_obj.type == "cuda" and rng.get("cuda") is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
        if payload.get("flow_generator_state") is not None:
            flow_generator.set_state(payload["flow_generator_state"].cpu())
    heartbeat_path = destination / "heartbeat.json"
    _atomic_json_save(
        {"status": "running", "step": start_step, "updated_unix": time.time()},
        heartbeat_path,
    )
    end_step = _invocation_end_step(
        start_step, total_steps, max_steps_this_invocation
    )
    iterator = iter(loader)
    model.train()
    training_started = time.perf_counter()
    log_started = training_started
    last_log_step = start_step
    window_count = 0
    window_loss_sum = 0.0
    window_loss_square_sum = 0.0
    window_grad_sum = 0.0
    window_grad_max = 0.0
    window_clipped = 0
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    for step in range(start_step + 1, end_step + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = _device_batch(batch, device_obj)
        source_batch_checksum = _batch_checksum(batch)
        _prepare_pose_position_batch(batch, train_data, config)
        _apply_context_ablation(batch, config)
        sigma = flow.sample_sigma(
            len(next(iter(batch["target"].values()))), device_obj,
            generator=flow_generator,
        )
        noisy = flow.add_noise(batch["target"], sigma, generator=flow_generator)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device_obj, precision):
            prediction = model(
                noisy, sigma, clean_context=batch["context"],
                target_times=batch.get("target_time"),
                context_times=batch.get("context_time"),
                target_masks=batch.get("target_mask"),
                context_masks=batch.get("context_mask"),
            )
            loss, losses = flow.loss(
                prediction, noisy, batch["target"], masks=batch.get("target_mask")
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}: {grad_norm}")
        optimizer.step()
        scheduler.step()
        loss_value = float(loss.detach())
        grad_value = float(grad_norm.detach())
        window_count += 1
        window_loss_sum += loss_value
        window_loss_square_sum += loss_value * loss_value
        window_grad_sum += grad_value
        window_grad_max = max(window_grad_max, grad_value)
        window_clipped += int(grad_value > float(train_cfg.get("max_grad_norm", 1.0)))
        if step % int(train_cfg["log_interval"]) == 0:
            now = time.perf_counter()
            loss_mean = window_loss_sum / window_count
            loss_variance = max(window_loss_square_sum / window_count - loss_mean * loss_mean, 0.0)
            record = {
                "step": step, "loss": loss_value, "grad_norm": grad_value,
                "wall_time_unix": time.time(),
                "loss_mean": loss_mean, "loss_std": math.sqrt(loss_variance),
                "grad_norm_mean": window_grad_sum / window_count, "grad_norm_max": window_grad_max,
                "clip_fraction": window_clipped / window_count,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": elapsed_offset + now - training_started,
                "samples_per_second": (
                    (step - last_log_step) * int(train_cfg["batch_size"]) / max(now - log_started, 1.0e-9)
                ),
                "peak_memory_gib": (
                    torch.cuda.max_memory_allocated(device_obj) / 2**30 if device_obj.type == "cuda" else 0.0
                ),
                "batch_checksum": source_batch_checksum,
                "context_checksum": _tensor_mapping_checksum(batch["context"]),
                "sigma_checksum": _tensor_mapping_checksum({"sigma": sigma}),
                "noise_checksum": _tensor_mapping_checksum(noisy),
                **_kv_integral_gate_metrics(model),
                **_direct_integral_metrics(model),
                **_tower_flow_metrics(model),
                **_ct_rope_metrics(model),
                **_cross_order_ct_metrics(model),
                **{f"loss_{key}": float(value.detach()) for key, value in losses.items()},
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            _atomic_json_save(
                {"status": "running", "step": step, "updated_unix": time.time()},
                heartbeat_path,
            )
            log_started, last_log_step = now, step
            window_count = 0
            window_loss_sum = 0.0
            window_loss_square_sum = 0.0
            window_grad_sum = 0.0
            window_grad_max = 0.0
            window_clipped = 0
        if step % int(train_cfg["validation_interval"]) == 0 or step == end_step:
            validation_seed = int(config.get("evaluation", {}).get("noise_seed", 20260738))
            validation = _validate(
                model, flow, val_loader, val_data, config, device_obj,
                precision, validation_seed,
            )
            validation["step"] = step
            validation["wall_time_unix"] = time.time()
            with validation_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(validation, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            _atomic_json_save(
                {"status": "running", "step": step, "updated_unix": time.time()},
                heartbeat_path,
            )
            if validation["loss"] < best_loss:
                best_loss = validation["loss"]
                compact_best = _checkpoint_payload(
                    model, optimizer, scheduler, config, train_data.manifest, step, best_loss,
                    include_training_state=False,
                    best_pose_state_loss=best_pose_state_loss,
                )
                _atomic_torch_save(compact_best, destination / "best_total.pt")
                _atomic_torch_save(compact_best, destination / "best.pt")
            if validation["loss_pose_state"] < best_pose_state_loss:
                best_pose_state_loss = validation["loss_pose_state"]
                _atomic_torch_save(
                    _checkpoint_payload(
                        model, optimizer, scheduler, config, train_data.manifest,
                        step, best_loss, include_training_state=False,
                        best_pose_state_loss=best_pose_state_loss,
                    ),
                    destination / "best_pose_state.pt",
                )
        if step % 5000 == 0:
            _atomic_torch_save(
                _checkpoint_payload(
                    model, optimizer, scheduler, config, train_data.manifest,
                    step, best_loss, include_training_state=False,
                    best_pose_state_loss=best_pose_state_loss,
                ),
                destination / f"rollout_candidate_{step}.pt",
            )
        if step in {10000, 25000, 40000, 50000}:
            _atomic_torch_save(
                _checkpoint_payload(
                    model, optimizer, scheduler, config, train_data.manifest,
                    step, best_loss, include_training_state=False,
                    best_pose_state_loss=best_pose_state_loss,
                ),
                destination / f"milestone_{step}.pt",
            )
        if step % int(train_cfg.get("checkpoint_interval", train_cfg["validation_interval"])) == 0:
            _atomic_torch_save(
                _checkpoint_payload(
                    model, optimizer, scheduler, config, train_data.manifest,
                    step, best_loss, best_pose_state_loss=best_pose_state_loss,
                    flow_generator_state=flow_generator.get_state(),
                ),
                destination / "last.pt",
            )
    checkpoint = destination / "last.pt"
    _atomic_torch_save(
        _checkpoint_payload(
            model, optimizer, scheduler, config, train_data.manifest, end_step,
            best_loss, best_pose_state_loss=best_pose_state_loss,
            flow_generator_state=flow_generator.get_state(),
        ), checkpoint
    )
    _atomic_json_save(
        {"status": "complete", "step": end_step, "updated_unix": time.time()},
        heartbeat_path,
    )
    return checkpoint


def _rotation_matrix(rotation6d: torch.Tensor) -> torch.Tensor:
    first = F.normalize(rotation6d[..., :3], dim=-1)
    second_raw = rotation6d[..., 3:6]
    second = F.normalize(second_raw - (first * second_raw).sum(-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def _masked_error(error: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return error
    if tuple(mask.shape) != tuple(error.shape[:2]):
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} does not match error {tuple(error.shape)}"
        )
    return error[mask.to(device=error.device, dtype=torch.bool)]


def _last_valid_token(
    value: torch.Tensor, mask: torch.Tensor | None,
) -> torch.Tensor:
    if mask is None:
        return value[:, -1]
    valid = mask.to(device=value.device, dtype=torch.bool)
    positions = torch.arange(valid.shape[1], device=value.device)[None, :]
    last_indices = torch.where(valid, positions, -1).max(dim=1).values
    if torch.any(last_indices < 0):
        raise ValueError("Every sample must contain at least one valid context token")
    return value[
        torch.arange(value.shape[0], device=value.device), last_indices
    ]


@lru_cache(maxsize=16_384)
def _deterministic_permutation(
    length: int, *, seed: int, sample_index: int, channel_index: int,
) -> torch.Tensor:
    """Return a cached local-RNG permutation without advancing training RNG."""
    if length < 0:
        raise ValueError(f"Permutation length must be non-negative, got {length}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(
        (
            int(seed)
            + 1_000_003 * (int(sample_index) + 1)
            + 9_176 * (int(channel_index) + 2)
            + 53 * int(length)
        )
        % (2**63 - 1)
    )
    return torch.randperm(length, generator=generator)


def _apply_context_ablation(
    batch: dict[str, Any], config: dict[str, Any],
) -> None:
    """Apply a frozen context intervention without modifying prediction targets."""
    mode = str(
        config.get("model", {}).get("context_ablation_mode", "full_context")
    )
    if mode == "full_context":
        return
    if mode == "no_imu_context":
        for stream in ("imu_first", "imu_second"):
            batch["context"][stream] = torch.zeros_like(batch["context"][stream])
        return
    if mode == "gyro_only_imu_context":
        # Preserve angular-rate context and remove only the acceleration tower.
        # Timestamps, masks, Pose context, and every prediction target remain
        # untouched, so this is a strict information-content intervention.
        batch["context"]["imu_second"] = torch.zeros_like(
            batch["context"]["imu_second"]
        )
        return
    if mode == "acceleration_only_imu_context":
        # Preserve acceleration context and remove only the angular-rate tower.
        batch["context"]["imu_first"] = torch.zeros_like(
            batch["context"]["imu_first"]
        )
        return
    if mode == "sample_shuffled_imu_context":
        batch_size = batch["context"]["imu_first"].shape[0]
        if batch_size < 2:
            raise ValueError("IMU context shuffling requires batch_size >= 2")
        for section in ("context", "context_time", "context_mask"):
            if section not in batch:
                continue
            for stream in ("imu_first", "imu_second"):
                batch[section][stream] = torch.roll(
                    batch[section][stream], shifts=1, dims=0
                )
        return
    if mode == "pose_motion_matched_imu_context":
        batch_size = batch["context"]["imu_first"].shape[0]
        if batch_size < 2:
            raise ValueError("Matched IMU donors require batch_size >= 2")
        motion = torch.cat(
            [
                _last_valid_token(
                    batch["context"][stream],
                    batch.get("context_mask", {}).get(stream),
                ).float()
                for stream in ("pose_first", "pose_second")
            ],
            dim=-1,
        )
        # Build an exact, target-free donor permutation by sorting on a coarse
        # context-only motion-energy score and swapping adjacent samples.
        # For an odd batch, rotate the final three entries so every sample is
        # assigned a different donor while preserving the batch IMU marginal.
        order = torch.argsort(motion.square().mean(dim=-1), stable=True)
        donor_indices = torch.arange(batch_size, device=order.device)
        paired_count = batch_size if batch_size % 2 == 0 else batch_size - 3
        for index in range(0, paired_count, 2):
            first, second = order[index], order[index + 1]
            donor_indices[first], donor_indices[second] = second, first
        if batch_size % 2:
            first, second, third = order[-3:]
            donor_indices[first] = second
            donor_indices[second] = third
            donor_indices[third] = first
        for section in ("context", "context_time", "context_mask"):
            if section not in batch:
                continue
            for stream in ("imu_first", "imu_second"):
                batch[section][stream] = batch[section][stream].index_select(
                    0, donor_indices
                )
        return
    if mode in {
        "within_sample_joint_permuted_imu_context",
        "within_sample_channelwise_permuted_imu_context",
    }:
        if "context_mask" not in batch:
            raise ValueError("Within-sample IMU permutation requires context masks")
        first_mask = batch["context_mask"]["imu_first"].to(dtype=torch.bool)
        second_mask = batch["context_mask"]["imu_second"].to(dtype=torch.bool)
        if not torch.equal(first_mask, second_mask):
            raise ValueError(
                "Within-sample IMU permutation requires aligned IMU masks"
            )
        seed = int(config.get("train", {}).get("seed", 0))
        first_values = batch["context"]["imu_first"]
        second_values = batch["context"]["imu_second"]
        for sample_index in range(first_values.shape[0]):
            first_indices = torch.where(
                first_mask[sample_index].to(device=first_values.device)
            )[0]
            second_indices = torch.where(
                second_mask[sample_index].to(device=second_values.device)
            )[0]
            if first_indices.numel() == 0:
                raise ValueError("IMU streams have no valid context token")
            if first_indices.numel() != second_indices.numel():
                raise ValueError(
                    "Within-sample IMU permutation requires aligned lengths"
                )
            valid_count = int(first_indices.numel())
            if mode == "within_sample_joint_permuted_imu_context":
                permutation = _deterministic_permutation(
                    valid_count,
                    seed=seed,
                    sample_index=sample_index,
                    channel_index=-1,
                )
                for values, indices in (
                    (first_values, first_indices),
                    (second_values, second_indices),
                ):
                    source = values[sample_index, indices].clone()
                    values[sample_index, indices] = source[
                        permutation.to(device=source.device)
                    ]
            else:
                channel_offset = 0
                for values, indices in (
                    (first_values, first_indices),
                    (second_values, second_indices),
                ):
                    source = values[sample_index, indices].clone()
                    for channel in range(source.shape[-1]):
                        permutation = _deterministic_permutation(
                            valid_count,
                            seed=seed,
                            sample_index=sample_index,
                            channel_index=channel_offset + channel,
                        )
                        values[sample_index, indices, channel] = source[
                            permutation.to(device=source.device), channel
                        ]
                    channel_offset += source.shape[-1]
        return
    imu_token_shift = {
        "imu_context_shift_5_tokens": 5,
        "imu_context_shift_25_tokens": 25,
    }.get(mode)
    if imu_token_shift is not None or mode == "imu_context_time_reversed":
        if "context_mask" not in batch:
            raise ValueError("Temporal IMU intervention requires context masks")
        for stream in ("imu_first", "imu_second"):
            values = batch["context"][stream]
            valid = batch["context_mask"][stream].to(
                device=values.device, dtype=torch.bool,
            )
            for sample_index in range(values.shape[0]):
                indices = torch.where(valid[sample_index])[0]
                if indices.numel() == 0:
                    raise ValueError(f"{stream} has no valid context token")
                source = values[sample_index, indices].clone()
                if mode == "imu_context_time_reversed":
                    source = source.flip(0)
                else:
                    source = source.roll(shifts=imu_token_shift, dims=0)
                values[sample_index, indices] = source
        return
    if mode == "last_pose_token_only":
        if "context_mask" not in batch:
            raise ValueError("Last-Pose intervention requires context masks")
        for stream in ("pose_first", "pose_second", "pose_state"):
            mask = batch["context_mask"][stream].to(dtype=torch.bool)
            last_indices = torch.where(
                mask,
                torch.arange(mask.shape[1], device=mask.device)[None, :],
                -1,
            ).max(dim=1).values
            if torch.any(last_indices < 0):
                raise ValueError(f"{stream} has no valid context token")
            sparse = torch.zeros_like(mask)
            sparse[
                torch.arange(mask.shape[0], device=mask.device), last_indices
            ] = True
            batch["context_mask"][stream] = sparse
        return
    raise ValueError(f"Unsupported context_ablation_mode={mode!r}")


def _constant_velocity_rollout(
    last_position: torch.Tensor, last_velocity: torch.Tensor,
    target_time: torch.Tensor, last_context_time: torch.Tensor,
) -> torch.Tensor:
    delta_t = (target_time - last_context_time[:, None]).clamp_min(0.0)
    return last_position + last_velocity * delta_t[..., None]


def _constant_acceleration_rollout(
    last_position: torch.Tensor, last_velocity: torch.Tensor,
    last_acceleration: torch.Tensor, target_time: torch.Tensor,
    last_context_time: torch.Tensor,
) -> torch.Tensor:
    delta_t = (target_time - last_context_time[:, None]).clamp_min(0.0)
    return (
        last_position
        + last_velocity * delta_t[..., None]
        + 0.5 * last_acceleration * delta_t.square()[..., None]
    )


def _prepare_pose_position_batch(
    batch: dict[str, Any], dataset: IMUPoseDataset, config: dict[str, Any],
) -> dict[str, torch.Tensor] | None:
    """Express Pose position around a causal kinematic anchor.

    Context and target use the same residual coordinate system. The anchor is
    computed only from the final valid context position/velocity/acceleration
    and the supplied physical timestamps.
    """
    mode = str(
        config.get("model", {}).get("pose_position_target_mode", "absolute")
    )
    if mode == "absolute":
        return None
    if mode not in {
        "position_residual", "velocity_residual", "acceleration_residual",
    }:
        raise ValueError(f"Unsupported pose_position_target_mode={mode!r}")
    model_config = config["model"]
    residual_mean = torch.as_tensor(
        model_config["pose_position_residual_mean_m"],
        device=batch["target"]["pose_state"].device,
        dtype=torch.float32,
    )
    residual_std = torch.as_tensor(
        model_config["pose_position_residual_std_m"],
        device=batch["target"]["pose_state"].device,
        dtype=torch.float32,
    )
    if tuple(residual_mean.shape) != (2,) or tuple(residual_std.shape) != (2,):
        raise ValueError("Pose residual mean/std must contain x and y values")
    if torch.any(residual_std <= 0.0):
        raise ValueError("Pose residual std must be positive")

    raw_context = batch["context"]["pose_state"]
    raw_target = batch["target"]["pose_state"]
    pose_mean = torch.as_tensor(
        dataset.normalization["pose_state"]["mean"],
        device=raw_context.device, dtype=torch.float32,
    )
    pose_std = torch.as_tensor(
        dataset.normalization["pose_state"]["std"],
        device=raw_context.device, dtype=torch.float32,
    )
    first_mean = torch.as_tensor(
        dataset.normalization["pose_first"]["mean"],
        device=raw_context.device, dtype=torch.float32,
    )
    first_std = torch.as_tensor(
        dataset.normalization["pose_first"]["std"],
        device=raw_context.device, dtype=torch.float32,
    )
    second_mean = torch.as_tensor(
        dataset.normalization["pose_second"]["mean"],
        device=raw_context.device, dtype=torch.float32,
    )
    second_std = torch.as_tensor(
        dataset.normalization["pose_second"]["std"],
        device=raw_context.device, dtype=torch.float32,
    )
    context_position = raw_context.float()[..., :2] * pose_std[:2] + pose_mean[:2]
    target_position = raw_target.float()[..., :2] * pose_std[:2] + pose_mean[:2]
    last_position = _last_valid_token(
        context_position, batch.get("context_mask", {}).get("pose_state"),
    )[:, None]
    last_velocity = _last_valid_token(
        (
            batch["context"]["pose_first"].float()[..., :2]
            * first_std[:2] + first_mean[:2]
        ),
        batch.get("context_mask", {}).get("pose_first"),
    )[:, None]
    last_acceleration = _last_valid_token(
        (
            batch["context"]["pose_second"].float()[..., :2]
            * second_std[:2] + second_mean[:2]
        ),
        batch.get("context_mask", {}).get("pose_second"),
    )[:, None]
    context_time = batch["context_time"]["pose_state"].float()
    target_time = batch["target_time"]["pose_state"].float()
    last_context_time = _last_valid_token(
        context_time[..., None],
        batch.get("context_mask", {}).get("pose_state"),
    ).squeeze(-1)
    context_delta = context_time - last_context_time[:, None]
    target_delta = target_time - last_context_time[:, None]
    if not dataset.raw_async:
        target_delta = target_delta + dataset.context_seconds

    def anchor(delta: torch.Tensor) -> torch.Tensor:
        value = last_position.expand(-1, delta.shape[1], -1).clone()
        if mode in {"velocity_residual", "acceleration_residual"}:
            value += last_velocity * delta[..., None]
        if mode == "acceleration_residual":
            value += 0.5 * last_acceleration * delta.square()[..., None]
        return value

    context_anchor, target_anchor = anchor(context_delta), anchor(target_delta)
    transformed_context = raw_context.clone()
    transformed_target = raw_target.clone()
    transformed_context[..., :2] = (
        context_position - context_anchor - residual_mean
    ) / residual_std
    transformed_target[..., :2] = (
        target_position - target_anchor - residual_mean
    ) / residual_std
    batch["context"]["pose_state"] = transformed_context
    batch["target"]["pose_state"] = transformed_target
    return {
        "raw_context_pose_state": raw_context,
        "raw_target_pose_state": raw_target,
        "context_anchor_xy": context_anchor,
        "target_anchor_xy": target_anchor,
        "residual_mean_xy": residual_mean,
        "residual_std_xy": residual_std,
    }


def _decode_pose_state(
    value: torch.Tensor, transform: dict[str, torch.Tensor] | None,
    dataset: IMUPoseDataset, section: str,
) -> torch.Tensor:
    mean = torch.as_tensor(
        dataset.normalization["pose_state"]["mean"],
        device=value.device, dtype=torch.float32,
    )
    std = torch.as_tensor(
        dataset.normalization["pose_state"]["std"],
        device=value.device, dtype=torch.float32,
    )
    physical = value.float() * std + mean
    if transform is not None:
        physical[..., :2] = (
            value.float()[..., :2] * transform["residual_std_xy"]
            + transform["residual_mean_xy"]
            + transform[f"{section}_anchor_xy"]
        )
    return physical


def _accumulate_squared(
    storage, name, prediction, target, std, mask: torch.Tensor | None = None,
):
    error = (prediction.float() - target.float()) * std
    error = _masked_error(error, mask)
    storage[name][0] += float(error.square().sum())
    storage[name][1] += error.numel()


def _accumulate_physical(
    storage, name, prediction, target, mask: torch.Tensor | None = None,
):
    error = prediction.float() - target.float()
    error = _masked_error(error, mask)
    storage[name][0] += float(error.square().sum())
    storage[name][1] += error.numel()


@torch.no_grad()
def evaluate_model(checkpoint: str | Path, data_root: str | Path, output: str | Path, device: str = "cpu") -> dict[str, Any]:
    device_obj = torch.device(device)
    payload = torch.load(checkpoint, map_location=device_obj, weights_only=False)
    config = payload["config"]
    precision = str(config["train"].get("precision", "fp32"))
    model = IMUPoseMoT(config).to(device_obj)
    model.load_state_dict(payload["model"])
    model.eval()
    flow = RectifiedFlow(float(config["flow"]["sigma_min"]), int(config["flow"]["sampling_steps"]))
    dataset = IMUPoseDataset(data_root, "test")
    eval_cfg = config.get("evaluation", {})
    eval_batch_size = int(eval_cfg.get("batch_size", 32))
    collate = collate_variable_batch if dataset.raw_async else None
    loader = DataLoader(
        dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0,
        collate_fn=collate,
    )
    generation_max_samples = min(
        len(dataset), int(eval_cfg.get("generation_max_samples", eval_batch_size * int(eval_cfg.get("generation_max_batches", 8))))
    )
    generation_indices = np.linspace(0, len(dataset) - 1, generation_max_samples, dtype=np.int64).tolist()
    generation_loader = DataLoader(
        Subset(dataset, generation_indices), batch_size=eval_batch_size,
        shuffle=False, num_workers=0, collate_fn=collate,
    )
    teacher_sum = {name: [0.0, 0] for name in STREAMS}
    sample_sum = {name: [0.0, 0] for name in STREAMS}
    persistence_sum = {name: [0.0, 0] for name in STREAMS}
    component_names = (
        "imu_angular_rate_rad_s", "imu_acceleration_m_s2", "pose_position_m",
        "pose_velocity_m_s", "pose_angular_rate_rad_s", "pose_acceleration_m_s2",
    )
    sample_components = {name: [0.0, 0] for name in component_names}
    persistence_components = {name: [0.0, 0] for name in component_names}
    sample_component_horizons: dict[str, dict[str, list[float]]] = {
        name: {} for name in component_names
    }
    persistence_component_horizons: dict[str, dict[str, list[float]]] = {
        name: {} for name in component_names
    }
    constant_velocity_position = [0.0, 0]
    constant_acceleration_position = [0.0, 0]
    constant_velocity_position_horizons = {
        f"{seconds:g}s": [0.0, 0] for seconds in (0.5, 1.0, 2.0)
    }
    constant_acceleration_position_horizons = {
        f"{seconds:g}s": [0.0, 0] for seconds in (0.5, 1.0, 2.0)
    }
    horizon_sum: dict[str, dict[str, list[float]]] = {}
    rotation_error_sum, rotation_count = 0.0, 0
    generator = torch.Generator(device=device_obj).manual_seed(int(eval_cfg.get("generation_seed", 20260750)))
    teacher_samples = generated_samples = 0
    for batch in loader:
        moved = _device_batch(batch, device_obj)
        pose_transform = _prepare_pose_position_batch(moved, dataset, config)
        _apply_context_ablation(moved, config)
        batch_size = len(next(iter(moved["target"].values())))
        sigma = torch.full((batch_size,), 0.5, device=device_obj)
        noisy = flow.add_noise(moved["target"], sigma, generator=generator)
        with _autocast(device_obj, precision):
            teacher = model(
                noisy, sigma, clean_context=moved["context"],
                target_times=moved.get("target_time"),
                context_times=moved.get("context_time"),
                target_masks=moved.get("target_mask"),
                context_masks=moved.get("context_mask"),
            )
        for name in STREAMS:
            std = torch.as_tensor(dataset.normalization[name]["std"], device=device_obj)
            if name == "pose_state" and pose_transform is not None:
                std = std.clone()
                std[:2] = pose_transform["residual_std_xy"]
            target_mask = (
                None if moved.get("target_mask") is None
                else moved["target_mask"][name]
            )
            _accumulate_squared(
                teacher_sum, name, teacher[name], moved["target"][name], std,
                target_mask,
            )
        teacher_samples += batch_size
    for batch in generation_loader:
        moved = _device_batch(batch, device_obj)
        pose_transform = _prepare_pose_position_batch(moved, dataset, config)
        _apply_context_ablation(moved, config)
        batch_size = len(next(iter(moved["target"].values())))
        with _autocast(device_obj, precision):
            generated = flow.sample(
                model, moved["context"], generator=generator,
                target_times=moved.get("target_time"),
                context_times=moved.get("context_time"),
                target_masks=moved.get("target_mask"),
                context_masks=moved.get("context_mask"),
            )
        for name in STREAMS:
            std = torch.as_tensor(dataset.normalization[name]["std"], device=device_obj)
            mean = torch.as_tensor(dataset.normalization[name]["mean"], device=device_obj)
            target_mask = (
                None if moved.get("target_mask") is None
                else moved["target_mask"][name]
            )
            context_mask = (
                None if moved.get("context_mask") is None
                else moved["context_mask"][name]
            )
            if name != "pose_state" or pose_transform is None:
                _accumulate_squared(
                    sample_sum, name, generated[name], moved["target"][name], std,
                    target_mask,
                )
                persistence = _last_valid_token(
                    moved["context"][name], context_mask
                )[:, None, :].expand_as(moved["target"][name])
                _accumulate_squared(
                    persistence_sum, name, persistence, moved["target"][name],
                    std, target_mask,
                )
                horizon_sum.setdefault(name, {})
                rate = int(
                    dataset.manifest["imu_rate_hz"]
                    if name.startswith("imu_")
                    else dataset.manifest["pose_rate_hz"]
                )
                for seconds in (0.5, 1.0, 2.0):
                    key = f"{seconds:g}s"
                    horizon_sum[name].setdefault(key, [0.0, 0])
                    if dataset.raw_async:
                        horizon_mask = (
                            moved["target_time"][name]
                            <= dataset.context_seconds + seconds + 1.0e-7
                        )
                        if target_mask is not None:
                            horizon_mask = horizon_mask & target_mask
                    else:
                        length = min(
                            round(seconds * rate), generated[name].shape[1]
                        )
                        horizon_mask = torch.zeros(
                            generated[name].shape[:2], dtype=torch.bool,
                            device=generated[name].device,
                        )
                        horizon_mask[:, :length] = True
                    _accumulate_squared(
                        horizon_sum[name], key, generated[name],
                        moved["target"][name], std, horizon_mask,
                    )
            if name == "pose_state":
                pred_physical = generated[name].float() * std + mean
                target_physical = moved["target"][name].float() * std + mean
                relative = _rotation_matrix(pred_physical[..., 3:]).transpose(-1, -2) @ _rotation_matrix(target_physical[..., 3:])
                cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
                rotation_error = torch.rad2deg(torch.acos(cosine))
                if target_mask is not None:
                    rotation_error = rotation_error[target_mask]
                rotation_error_sum += float(rotation_error.sum())
                rotation_count += rotation_error.numel()
        physical_generated = {}
        physical_target = {}
        physical_persistence = {}
        for name in STREAMS:
            std = torch.as_tensor(dataset.normalization[name]["std"], device=device_obj)
            mean = torch.as_tensor(dataset.normalization[name]["mean"], device=device_obj)
            if name == "pose_state" and pose_transform is not None:
                physical_generated[name] = _decode_pose_state(
                    generated[name], pose_transform, dataset, "target",
                )
                physical_target[name] = _decode_pose_state(
                    pose_transform["raw_target_pose_state"], None, dataset,
                    "target",
                )
                context_value = pose_transform["raw_context_pose_state"]
            else:
                physical_generated[name] = generated[name].float() * std + mean
                physical_target[name] = moved["target"][name].float() * std + mean
                context_value = moved["context"][name]
            context_mask = (
                None if moved.get("context_mask") is None
                else moved["context_mask"][name]
            )
            persistence = _last_valid_token(
                context_value, context_mask
            )[:, None, :].expand(-1, generated[name].shape[1], -1)
            physical_persistence[name] = persistence.float() * std + mean
        if pose_transform is not None:
            pose_target_mask = moved["target_mask"]["pose_state"]
            _accumulate_physical(
                sample_sum, "pose_state", physical_generated["pose_state"],
                physical_target["pose_state"], pose_target_mask,
            )
            _accumulate_physical(
                persistence_sum, "pose_state",
                physical_persistence["pose_state"],
                physical_target["pose_state"], pose_target_mask,
            )
            horizon_sum.setdefault("pose_state", {})
            for seconds in (0.5, 1.0, 2.0):
                key = f"{seconds:g}s"
                horizon_sum["pose_state"].setdefault(key, [0.0, 0])
                if dataset.raw_async:
                    horizon_mask = pose_target_mask & (
                        moved["target_time"]["pose_state"]
                        <= dataset.context_seconds + seconds + 1.0e-7
                    )
                else:
                    length = min(
                        round(seconds * int(dataset.manifest["pose_rate_hz"])),
                        physical_generated["pose_state"].shape[1],
                    )
                    horizon_mask = torch.zeros(
                        physical_generated["pose_state"].shape[:2],
                        dtype=torch.bool, device=device_obj,
                    )
                    horizon_mask[:, :length] = True
                _accumulate_physical(
                    horizon_sum["pose_state"], key,
                    physical_generated["pose_state"],
                    physical_target["pose_state"], horizon_mask,
                )
        component_slices = {
            "imu_angular_rate_rad_s": ("imu_first", slice(None)),
            "imu_acceleration_m_s2": ("imu_second", slice(None)),
            "pose_position_m": ("pose_state", slice(0, 3)),
            "pose_velocity_m_s": ("pose_first", slice(0, 3)),
            "pose_angular_rate_rad_s": ("pose_first", slice(3, 6)),
            "pose_acceleration_m_s2": ("pose_second", slice(None)),
        }
        for component, (stream, component_slice) in component_slices.items():
            target_mask = (
                None if moved.get("target_mask") is None
                else moved["target_mask"][stream]
            )
            _accumulate_physical(
                sample_components, component,
                physical_generated[stream][..., component_slice], physical_target[stream][..., component_slice],
                target_mask,
            )
            _accumulate_physical(
                persistence_components, component,
                physical_persistence[stream][..., component_slice], physical_target[stream][..., component_slice],
                target_mask,
            )
            rate = int(
                dataset.manifest["imu_rate_hz"]
                if stream.startswith("imu_")
                else dataset.manifest["pose_rate_hz"]
            )
            for seconds in (0.5, 1.0, 2.0):
                key = f"{seconds:g}s"
                sample_component_horizons[component].setdefault(key, [0.0, 0])
                persistence_component_horizons[component].setdefault(
                    key, [0.0, 0]
                )
                if dataset.raw_async:
                    horizon_mask = (
                        moved["target_time"][stream]
                        <= dataset.context_seconds + seconds + 1.0e-7
                    )
                    if target_mask is not None:
                        horizon_mask = horizon_mask & target_mask
                else:
                    length = min(
                        round(seconds * rate),
                        physical_generated[stream].shape[1],
                    )
                    horizon_mask = torch.zeros(
                        physical_generated[stream].shape[:2],
                        dtype=torch.bool,
                        device=physical_generated[stream].device,
                    )
                    horizon_mask[:, :length] = True
                _accumulate_physical(
                    sample_component_horizons[component], key,
                    physical_generated[stream][..., component_slice],
                    physical_target[stream][..., component_slice],
                    horizon_mask,
                )
                _accumulate_physical(
                    persistence_component_horizons[component], key,
                    physical_persistence[stream][..., component_slice],
                    physical_target[stream][..., component_slice],
                    horizon_mask,
                )
        pose_state_std = torch.as_tensor(dataset.normalization["pose_state"]["std"], device=device_obj)
        pose_state_mean = torch.as_tensor(dataset.normalization["pose_state"]["mean"], device=device_obj)
        pose_first_std = torch.as_tensor(dataset.normalization["pose_first"]["std"], device=device_obj)
        pose_first_mean = torch.as_tensor(dataset.normalization["pose_first"]["mean"], device=device_obj)
        pose_second_std = torch.as_tensor(
            dataset.normalization["pose_second"]["std"], device=device_obj
        )
        pose_second_mean = torch.as_tensor(
            dataset.normalization["pose_second"]["mean"], device=device_obj
        )
        pose_state_context_mask = (
            None if moved.get("context_mask") is None
            else moved["context_mask"]["pose_state"]
        )
        pose_first_context_mask = (
            None if moved.get("context_mask") is None
            else moved["context_mask"]["pose_first"]
        )
        pose_second_context_mask = (
            None if moved.get("context_mask") is None
            else moved["context_mask"]["pose_second"]
        )
        pose_target_mask = (
            None if moved.get("target_mask") is None
            else moved["target_mask"]["pose_state"]
        )
        last_position = (
            _last_valid_token(
                (
                    pose_transform["raw_context_pose_state"]
                    if pose_transform is not None
                    else moved["context"]["pose_state"]
                ),
                pose_state_context_mask,
            )[:, None, :3].float()
            * pose_state_std[:3] + pose_state_mean[:3]
        )
        last_velocity = (
            _last_valid_token(
                moved["context"]["pose_first"], pose_first_context_mask
            )[:, None, :3].float()
            * pose_first_std[:3] + pose_first_mean[:3]
        )
        last_acceleration = (
            _last_valid_token(
                moved["context"]["pose_second"], pose_second_context_mask
            )[:, None, :3].float()
            * pose_second_std[:3] + pose_second_mean[:3]
        )
        if dataset.raw_async:
            last_context_time = _last_valid_token(
                moved["context_time"]["pose_state"][..., None],
                pose_state_context_mask,
            ).squeeze(-1)
            cv_position = _constant_velocity_rollout(
                last_position, last_velocity,
                moved["target_time"]["pose_state"], last_context_time,
            )
            ca_position = _constant_acceleration_rollout(
                last_position, last_velocity, last_acceleration,
                moved["target_time"]["pose_state"], last_context_time,
            )
        else:
            pose_rate = int(dataset.manifest["pose_rate_hz"])
            delta_t = (
                torch.arange(
                    1, physical_target["pose_state"].shape[1] + 1,
                    device=device_obj,
                ).float() / pose_rate
            )[None].expand(batch_size, -1)
            cv_position = last_position + last_velocity * delta_t[..., None]
            ca_position = (
                cv_position
                + 0.5 * last_acceleration * delta_t.square()[..., None]
            )
        _accumulate_physical(
            {"position": constant_velocity_position}, "position", cv_position,
            physical_target["pose_state"][..., :3], pose_target_mask,
        )
        _accumulate_physical(
            {"position": constant_acceleration_position}, "position", ca_position,
            physical_target["pose_state"][..., :3], pose_target_mask,
        )
        for seconds in (0.5, 1.0, 2.0):
            key = f"{seconds:g}s"
            if dataset.raw_async:
                horizon_mask = (
                    moved["target_time"]["pose_state"]
                    <= dataset.context_seconds + seconds + 1.0e-7
                )
                if pose_target_mask is not None:
                    horizon_mask = horizon_mask & pose_target_mask
            else:
                length = min(
                    round(seconds * int(dataset.manifest["pose_rate_hz"])),
                    cv_position.shape[1],
                )
                horizon_mask = torch.zeros(
                    cv_position.shape[:2], dtype=torch.bool,
                    device=cv_position.device,
                )
                horizon_mask[:, :length] = True
            _accumulate_physical(
                constant_velocity_position_horizons, key, cv_position,
                physical_target["pose_state"][..., :3], horizon_mask,
            )
            _accumulate_physical(
                constant_acceleration_position_horizons, key, ca_position,
                physical_target["pose_state"][..., :3], horizon_mask,
            )
        generated_samples += batch_size
    result: dict[str, Any] = {
        "checkpoint_step": int(payload.get("step", -1)),
        "teacher_samples": teacher_samples,
        "generated_samples": generated_samples,
        "teacher_rmse_physical": {name: math.sqrt(value[0] / value[1]) for name, value in teacher_sum.items()},
        "sample_rmse_physical": {name: math.sqrt(value[0] / value[1]) for name, value in sample_sum.items()},
        "persistence_rmse_physical": {name: math.sqrt(value[0] / value[1]) for name, value in persistence_sum.items()},
        "sample_component_rmse_physical": {
            name: math.sqrt(value[0] / value[1]) for name, value in sample_components.items()
        },
        "persistence_component_rmse_physical": {
            name: math.sqrt(value[0] / value[1]) for name, value in persistence_components.items()
        },
        "sample_component_horizon_rmse_physical": {
            name: {
                key: math.sqrt(value[0] / value[1])
                for key, value in horizons.items()
            }
            for name, horizons in sample_component_horizons.items()
        },
        "persistence_component_horizon_rmse_physical": {
            name: {
                key: math.sqrt(value[0] / value[1])
                for key, value in horizons.items()
            }
            for name, horizons in persistence_component_horizons.items()
        },
        "constant_velocity_pose_position_rmse_m": math.sqrt(
            constant_velocity_position[0] / constant_velocity_position[1]
        ),
        "constant_acceleration_pose_position_rmse_m": math.sqrt(
            constant_acceleration_position[0] / constant_acceleration_position[1]
        ),
        "constant_velocity_pose_position_horizon_rmse_m": {
            key: math.sqrt(value[0] / value[1])
            for key, value in constant_velocity_position_horizons.items()
        },
        "constant_acceleration_pose_position_horizon_rmse_m": {
            key: math.sqrt(value[0] / value[1])
            for key, value in constant_acceleration_position_horizons.items()
        },
        "sample_horizon_rmse_physical": {
            name: {key: math.sqrt(value[0] / value[1]) for key, value in horizons.items()}
            for name, horizons in horizon_sum.items()
        },
        "pose_rotation_mean_degrees": rotation_error_sum / max(rotation_count, 1),
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result
