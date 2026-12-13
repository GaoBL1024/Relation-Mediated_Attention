from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import IMUPoseDataset, collate_variable_batch
from .differential_operator import (
    DifferentialOperatorSystem,
    OperatorOutput,
    select_local_window,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        torch.save(payload, temporary)
        descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _lr_multiplier(step: int, warmup: int, total: int) -> float:
    if step <= warmup:
        return max(step, 1) / max(warmup, 1)
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {"scene": list(batch.get("scene", []))}
    for section in (
        "context", "target", "context_time", "target_time",
        "context_mask", "target_mask",
    ):
        moved[section] = {
            name: value.to(device, non_blocking=True)
            for name, value in batch[section].items()
        }
    return moved


def _stream_history(
    batch: dict[str, Any], stream: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.cat((batch["context"][stream], batch["target"][stream]), dim=1),
        torch.cat((batch["context_time"][stream], batch["target_time"][stream]), dim=1),
        torch.cat((batch["context_mask"][stream], batch["target_mask"][stream]), dim=1),
    )


def _query_indices(
    valid: torch.Tensor,
    *,
    generator: torch.Generator | None,
    deterministic: bool,
) -> torch.Tensor:
    count = valid.sum(-1).clamp_min(1)
    if deterministic:
        rank = torch.div(count - 1, 2, rounding_mode="floor")
    else:
        unit = torch.rand(valid.shape[0], device=valid.device, generator=generator)
        rank = torch.minimum((unit * count.float()).long(), count - 1)
    cumulative = valid.long().cumsum(-1) - 1
    match = valid & (cumulative == rank[:, None])
    return match.float().argmax(-1)[:, None]


def _gather_query(
    values: torch.Tensor, times: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    query_value = torch.gather(
        values, 1, indices[..., None].expand(*indices.shape, values.shape[-1])
    )
    query_time = torch.gather(times, 1, indices)
    return query_value, query_time


def _index_timestamps(
    times: torch.Tensor,
    valid: torch.Tensor,
    *,
    nominal_dt: float,
) -> torch.Tensor:
    del times
    ranks = (valid.long().cumsum(-1) - 1).clamp_min(0)
    return ranks.to(torch.float32) * float(nominal_dt)


def _index_query_time(
    batch: dict[str, Any], stream: str, query_index: torch.Tensor, nominal_dt: float
) -> torch.Tensor:
    context_count = batch["context_mask"][stream].sum(-1, keepdim=True)
    return (context_count + query_index).float() * float(nominal_dt)


def _shuffle_times(
    times: torch.Tensor, valid: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    result = times.clone()
    for row in range(times.shape[0]):
        indices = valid[row].nonzero(as_tuple=False).flatten()
        if indices.numel() > 1:
            order = torch.randperm(indices.numel(), device=times.device, generator=generator)
            result[row, indices] = times[row, indices[order]]
    return result


def _loss_and_physical_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    stream: str,
    normalization: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    error = prediction - target
    loss = error.square().mean()
    std = torch.tensor(
        normalization[stream]["std"], device=prediction.device, dtype=torch.float32
    )
    physical = error.float() * std
    metrics: dict[str, torch.Tensor] = {
        "loss": loss.detach(),
        "normalized_rmse": error.float().square().mean().sqrt().detach(),
        "physical_rmse": physical.square().mean().sqrt().detach(),
        "physical_mae": physical.abs().mean().detach(),
    }
    if stream == "pose_first":
        metrics["linear_velocity_rmse"] = physical[..., :3].square().mean().sqrt().detach()
        metrics["angular_velocity_rmse"] = physical[..., 3:6].square().mean().sqrt().detach()
    elif stream == "pose_second":
        metrics["linear_acceleration_rmse"] = physical[..., :3].square().mean().sqrt().detach()
    return loss, metrics


def _per_sample_physical_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    stream: str,
    normalization: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Return scene-level metrics without changing the optimized objective."""
    error = prediction.float() - target.float()
    std = torch.tensor(
        normalization[stream]["std"], device=prediction.device, dtype=torch.float32
    )
    physical = error * std
    reduce = tuple(range(1, error.ndim))
    metrics = {
        "loss": error.square().mean(dim=reduce),
        "normalized_rmse": error.square().mean(dim=reduce).sqrt(),
        "physical_rmse": physical.square().mean(dim=reduce).sqrt(),
        "physical_mae": physical.abs().mean(dim=reduce),
    }
    if stream == "pose_first":
        component_reduce = tuple(range(1, physical[..., :3].ndim))
        metrics["linear_velocity_rmse"] = (
            physical[..., :3].square().mean(dim=component_reduce).sqrt()
        )
        metrics["angular_velocity_rmse"] = (
            physical[..., 3:6].square().mean(dim=component_reduce).sqrt()
        )
    elif stream == "pose_second":
        component_reduce = tuple(range(1, physical[..., :3].ndim))
        metrics["linear_acceleration_rmse"] = (
            physical[..., :3].square().mean(dim=component_reduce).sqrt()
        )
    return metrics


def _prefix(prefix: str, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {f"{prefix}_{name}": value for name, value in values.items()}


def _forward_task(
    model: DifferentialOperatorSystem,
    batch: dict[str, Any],
    config: dict[str, Any],
    normalization: dict[str, Any],
    *,
    query_generator: torch.Generator | None,
    timestamp_generator: torch.Generator | None,
    deterministic_query: bool,
    details: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    factors = config["experiment"]["factors"]
    task = str(factors["task"])
    zero_mode = str(factors.get("zero_mode", factors.get("operator_mode", "endpoint")))
    second_mode = str(factors.get("second_mode", factors.get("operator_mode", "endpoint")))
    timestamp_mode = str(factors.get("timestamp_mode", "actual"))
    causal = bool(factors.get("causal", True))
    target_valid = batch["target_mask"]["pose_first"]
    query_index = _query_indices(
        target_valid, generator=query_generator, deterministic=deterministic_query
    )
    target_first, query_time = _gather_query(
        batch["target"]["pose_first"], batch["target_time"]["pose_first"], query_index
    )
    target_second, second_query_time = _gather_query(
        batch["target"]["pose_second"], batch["target_time"]["pose_second"], query_index
    )
    if not torch.allclose(query_time, second_query_time, atol=1.0e-5, rtol=0.0):
        raise ValueError("pose_first and pose_second target timestamps are not aligned")

    zero_values, zero_times, zero_valid = _stream_history(batch, "pose_state")
    first_values, first_times, first_valid = _stream_history(batch, "pose_first")
    if timestamp_mode == "index":
        zero_times = _index_timestamps(zero_times, zero_valid, nominal_dt=0.02)
        first_times = _index_timestamps(first_times, first_valid, nominal_dt=0.02)
        query_time = _index_query_time(batch, "pose_first", query_index, 0.02)
    elif timestamp_mode == "shuffled":
        if timestamp_generator is None:
            raise ValueError("shuffled timestamps require a generator")
        zero_times = _shuffle_times(zero_times, zero_valid, timestamp_generator)
        first_times = _shuffle_times(first_times, first_valid, timestamp_generator)
    elif timestamp_mode != "actual":
        raise ValueError(f"unsupported timestamp_mode={timestamp_mode!r}")

    outputs: dict[str, OperatorOutput] = {}
    losses: list[torch.Tensor] = []
    metrics: dict[str, torch.Tensor] = {}

    def run_zero(times: torch.Tensor = query_time) -> OperatorOutput:
        return model.zero_to_first(
            zero_values, zero_times, zero_valid, times,
            mode=zero_mode, causal=causal,
        )

    if task in {"zero_to_first", "joint", "cascade"}:
        outputs["z1"] = run_zero()
        loss, values = _loss_and_physical_metrics(
            outputs["z1"].prediction, target_first,
            stream="pose_first", normalization=normalization,
        )
        losses.append(loss)
        metrics.update(_prefix("z1", values))
        metrics.update(_prefix("z1", outputs["z1"].telemetry))
        if details is not None:
            details["z1"] = {
                "prediction": outputs["z1"].prediction.detach(),
                "target": target_first.detach(),
                "stream": "pose_first",
            }

    if task in {"first_to_second", "joint"}:
        outputs["v2"] = model.first_to_second(
            first_values, first_times, first_valid, query_time,
            mode=second_mode, causal=causal,
        )
        loss, values = _loss_and_physical_metrics(
            outputs["v2"].prediction, target_second,
            stream="pose_second", normalization=normalization,
        )
        losses.append(loss)
        metrics.update(_prefix("v2", values))
        metrics.update(_prefix("v2", outputs["v2"].telemetry))
        if details is not None:
            details["v2"] = {
                "prediction": outputs["v2"].prediction.detach(),
                "target": target_second.detach(),
                "stream": "pose_second",
            }
    elif task == "cascade":
        # Only the L first-order tokens needed by the second route are
        # generated.  This is the explicit zero -> first -> second chain.
        first_window = select_local_window(
            first_values, first_times, first_valid, query_time,
            length=model.first_to_second.window_length,
            horizon_seconds=model.first_to_second.horizon_seconds,
            causal=causal,
        )
        history_times = first_window.times[:, 0]
        history_valid = first_window.valid[:, 0]
        predicted_history = run_zero(history_times).prediction
        predicted_history = predicted_history * history_valid[..., None].to(
            predicted_history.dtype
        )
        outputs["v2"] = model.first_to_second(
            predicted_history,
            history_times,
            history_valid,
            query_time,
            mode=second_mode,
            causal=causal,
        )
        loss, values = _loss_and_physical_metrics(
            outputs["v2"].prediction, target_second,
            stream="pose_second", normalization=normalization,
        )
        losses.append(loss)
        metrics.update(_prefix("v2", values))
        metrics.update(_prefix("v2", outputs["v2"].telemetry))
        if details is not None:
            details["v2"] = {
                "prediction": outputs["v2"].prediction.detach(),
                "target": target_second.detach(),
                "stream": "pose_second",
            }
    if not losses:
        raise ValueError(f"unsupported task={task!r}")
    total = torch.stack(losses).mean()
    metrics["loss"] = total.detach()
    return total, metrics


@torch.no_grad()
def _validate(
    model: DifferentialOperatorSystem,
    loader: DataLoader,
    config: dict[str, Any],
    normalization: dict[str, Any],
    device: torch.device,
    precision: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    scene_records: list[dict[str, Any]] = []
    max_batches = int(config.get("evaluation", {}).get("max_batches", 0))
    for batch in loader:
        moved = _move_batch(batch, device)
        timestamp_generator = torch.Generator(device=device).manual_seed(2026080317 + batches)
        with _autocast(device, precision):
            details: dict[str, Any] = {}
            _, metrics = _forward_task(
                model, moved, config, normalization,
                query_generator=None,
                timestamp_generator=timestamp_generator,
                deterministic_query=True,
                details=details,
            )
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        for route, payload in details.items():
            per_sample = _per_sample_physical_metrics(
                payload["prediction"], payload["target"],
                stream=payload["stream"], normalization=normalization,
            )
            for index, scene in enumerate(moved.get("scene", [])):
                scene_records.append({
                    "scene": str(scene),
                    "route": route,
                    **{
                        name: float(values[index].detach())
                        for name, values in per_sample.items()
                    },
                })
        batches += 1
        if max_batches > 0 and batches >= max_batches:
            break
    model.train()
    summary = {name: value / max(batches, 1) for name, value in totals.items()} | {
        "batches": batches
    }
    return summary, scene_records


def train_differential_operator(
    config: dict[str, Any],
    data_root: str | Path,
    output: str | Path,
    *,
    device: str = "cuda",
    init_checkpoint: str | Path | None = None,
    expected_init_state_sha256: str | None = None,
    max_steps_this_invocation: int | None = None,
) -> Path:
    train_cfg = config["train"]
    seed = int(train_cfg["seed"])
    seed_all(seed)
    destination = Path(output)
    protected = (
        "run_manifest.json", "train_metrics.jsonl", "validation_metrics.jsonl",
        "validation_scene_metrics.jsonl", "last.pt", "best.pt", "completion.json",
    )
    if destination.exists() and any((destination / name).exists() for name in protected):
        raise FileExistsError(f"refusing to mix a new run into {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    device_obj = torch.device(device)
    precision = str(train_cfg.get("precision", "bf16"))
    train_data = IMUPoseDataset(data_root, "train")
    val_data = IMUPoseDataset(data_root, "val")
    batch_size = int(train_cfg.get("batch_size", 128))
    workers = int(train_cfg.get("num_workers", 4))
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device_obj.type == "cuda",
        generator=loader_generator,
        collate_fn=collate_variable_batch,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=int(config.get("evaluation", {}).get("batch_size", batch_size)),
        shuffle=False,
        num_workers=0,
        pin_memory=device_obj.type == "cuda",
        collate_fn=collate_variable_batch,
    )

    model = DifferentialOperatorSystem(config, train_data.normalization).to(device_obj)
    initial_state_sha = DifferentialOperatorSystem.state_sha256(model.state_dict())
    if init_checkpoint is not None:
        payload = torch.load(init_checkpoint, map_location=device_obj, weights_only=False)
        observed = str(payload.get("state_sha256", ""))
        if expected_init_state_sha256 is not None and observed != expected_init_state_sha256:
            raise ValueError("initialization state SHA256 mismatch")
        if payload.get("dataset_manifest_sha256") != train_data.manifest["sha256"]:
            raise ValueError("initialization dataset identity mismatch")
        model.load_state_dict(payload["model"], strict=True)
        initial_state_sha = DifferentialOperatorSystem.state_sha256(model.state_dict())
        if initial_state_sha != observed:
            raise ValueError("loaded initialization tensor state hash mismatch")
        seed_all(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3.0e-4)),
        betas=tuple(float(x) for x in train_cfg.get("betas", [0.9, 0.95])),
        eps=float(train_cfg.get("epsilon", 1.0e-8)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    total_steps = int(train_cfg.get("total_steps", 6000))
    end_step = total_steps
    if max_steps_this_invocation is not None:
        end_step = min(total_steps, int(max_steps_this_invocation))
    warmup = int(train_cfg.get("warmup_steps", 400))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_multiplier(step, warmup, total_steps)
    )

    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_manifest = {
        "schema_version": 1,
        "suite_id": config["experiment"]["suite_id"],
        "run_id": config["experiment"]["run_id"],
        "factors": config["experiment"]["factors"],
        "config_sha256": config_sha,
        "dataset_manifest_sha256": train_data.manifest["sha256"],
        "initial_state_sha256": initial_state_sha,
        "seed": seed,
        "precision": precision,
        "actual_timestamp_contract": True,
        "time_unit_seconds": float(config["model"].get("time_unit_seconds", 0.02)),
        "rope_base": float(config["model"].get("rope_base", 10000.0)),
    }
    _atomic_json(destination / "run_manifest.json", run_manifest)
    heartbeat = destination / "heartbeat.json"
    _atomic_json(heartbeat, {"status": "running", "step": 0, "updated_unix": time.time()})

    train_metrics = destination / "train_metrics.jsonl"
    validation_metrics = destination / "validation_metrics.jsonl"
    validation_scene_metrics = destination / "validation_scene_metrics.jsonl"
    query_generator = torch.Generator(device=device_obj).manual_seed(seed + 1009)
    timestamp_generator = torch.Generator(device=device_obj).manual_seed(seed + 2017)
    iterator = iter(train_loader)
    model.train()
    best_loss = float("inf")
    started = time.perf_counter()
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    for step in range(1, end_step + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        moved = _move_batch(batch, device_obj)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device_obj, precision):
            loss, metrics = _forward_task(
                model, moved, config, train_data.normalization,
                query_generator=query_generator,
                timestamp_generator=timestamp_generator,
                deterministic_query=False,
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("max_grad_norm", 1.0))
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite gradient at step {step}: {grad_norm}")
        optimizer.step()
        scheduler.step()

        if step % int(train_cfg.get("log_interval", 50)) == 0:
            record = {
                "step": step,
                "wall_time_unix": time.time(),
                "elapsed_seconds": time.perf_counter() - started,
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm.detach()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "peak_memory_gib": (
                    torch.cuda.max_memory_allocated(device_obj) / 2**30
                    if device_obj.type == "cuda" else 0.0
                ),
                **{name: float(value) for name, value in metrics.items()},
            }
            with train_metrics.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            _atomic_json(
                heartbeat,
                {"status": "running", "step": step, "updated_unix": time.time()},
            )

        validate = step % int(train_cfg.get("validation_interval", 250)) == 0
        if validate or step == end_step:
            validation, scene_validation = _validate(
                model, val_loader, config, train_data.normalization, device_obj, precision
            )
            validation.update({"step": step, "wall_time_unix": time.time()})
            if not all(math.isfinite(float(value)) for value in validation.values()):
                raise FloatingPointError(f"non-finite validation at step {step}")
            with validation_metrics.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(validation, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            with validation_scene_metrics.open("a", encoding="utf-8") as handle:
                for row in scene_validation:
                    handle.write(json.dumps({"step": step, **row}, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if validation["loss"] < best_loss:
                best_loss = validation["loss"]
                _atomic_torch(
                    destination / "best.pt",
                    {
                        "model": model.state_dict(), "config": config,
                        "dataset_manifest_sha256": train_data.manifest["sha256"],
                        "initial_state_sha256": initial_state_sha,
                        "step": step, "best_validation_loss": best_loss,
                    },
                )
            _atomic_json(
                heartbeat,
                {"status": "running", "step": step, "updated_unix": time.time()},
            )
        if step % int(train_cfg.get("checkpoint_interval", 500)) == 0 or step == end_step:
            _atomic_torch(
                destination / "last.pt",
                {
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "config": config,
                    "dataset_manifest_sha256": train_data.manifest["sha256"],
                    "initial_state_sha256": initial_state_sha,
                    "step": step, "best_validation_loss": best_loss,
                },
            )
    _atomic_json(
        heartbeat,
        {"status": "complete", "step": end_step, "updated_unix": time.time()},
    )
    _atomic_json(
        destination / "completion.json",
        {
            "status": "complete", "step": end_step,
            "best_validation_loss": best_loss,
            "completed_unix": time.time(),
        },
    )
    return destination / "last.pt"
