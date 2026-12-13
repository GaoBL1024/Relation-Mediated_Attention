from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import IMU_STREAMS, POSE_STREAMS, STREAMS


# Official nuScenes v1.0-trainval validation scenes. The remaining scenes in
# v1.0-trainval are the official training set. Kept locally so data processing
# does not pull the devkit's visualization dependency stack onto train nodes.
NUSCENES_OFFICIAL_VAL = set("""
scene-0003 scene-0012 scene-0013 scene-0014 scene-0015 scene-0016 scene-0017 scene-0018
scene-0035 scene-0036 scene-0038 scene-0039 scene-0092 scene-0093 scene-0094 scene-0095
scene-0096 scene-0097 scene-0098 scene-0099 scene-0100 scene-0101 scene-0102 scene-0103
scene-0104 scene-0105 scene-0106 scene-0107 scene-0108 scene-0109 scene-0110 scene-0221
scene-0268 scene-0269 scene-0270 scene-0271 scene-0272 scene-0273 scene-0274 scene-0275
scene-0276 scene-0277 scene-0278 scene-0329 scene-0330 scene-0331 scene-0332 scene-0344
scene-0345 scene-0346 scene-0519 scene-0520 scene-0521 scene-0522 scene-0523 scene-0524
scene-0552 scene-0553 scene-0554 scene-0555 scene-0556 scene-0557 scene-0558 scene-0559
scene-0560 scene-0561 scene-0562 scene-0563 scene-0564 scene-0565 scene-0625 scene-0626
scene-0627 scene-0629 scene-0630 scene-0632 scene-0633 scene-0634 scene-0635 scene-0636
scene-0637 scene-0638 scene-0770 scene-0771 scene-0775 scene-0777 scene-0778 scene-0780
scene-0781 scene-0782 scene-0783 scene-0784 scene-0794 scene-0795 scene-0796 scene-0797
scene-0798 scene-0799 scene-0800 scene-0802 scene-0904 scene-0905 scene-0906 scene-0907
scene-0908 scene-0909 scene-0910 scene-0911 scene-0912 scene-0913 scene-0914 scene-0915
scene-0916 scene-0917 scene-0919 scene-0920 scene-0921 scene-0922 scene-0923 scene-0924
scene-0925 scene-0926 scene-0927 scene-0928 scene-0929 scene-0930 scene-0931 scene-0962
scene-0963 scene-0966 scene-0967 scene-0968 scene-0969 scene-0971 scene-0972 scene-1059
scene-1060 scene-1061 scene-1062 scene-1063 scene-1064 scene-1065 scene-1066 scene-1067
scene-1068 scene-1069 scene-1070 scene-1071 scene-1072 scene-1073
""".split())


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_savez_compressed(path: Path, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _continuous_quaternions(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result /= np.linalg.norm(result, axis=1, keepdims=True).clip(min=1.0e-12)
    for index in range(1, len(result)):
        if np.dot(result[index - 1], result[index]) < 0:
            result[index] *= -1
    return result


def _quaternion_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = _continuous_quaternions(q)
    w, x, y, z = q.T
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(-1, 3, 3)


def _quaternion_wxyz_to_rotation6d(q: np.ndarray) -> np.ndarray:
    matrix = _quaternion_wxyz_to_matrix(q)
    # Zhou et al. 6D representation: first two rotation-matrix columns.
    return matrix[:, :, :2].transpose(0, 2, 1).reshape(-1, 6)


def _interp(source_t: np.ndarray, values: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(target_t, source_t, values[:, axis]) for axis in range(values.shape[1])], axis=-1)


def _interp_quaternion(source_t: np.ndarray, q: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    """Shortest-path SLERP for wxyz quaternions."""
    q = _continuous_quaternions(q)
    right = np.searchsorted(source_t, target_t, side="right")
    right = np.clip(right, 1, len(source_t) - 1)
    left = right - 1
    duration = (source_t[right] - source_t[left]).clip(min=1.0e-12)
    alpha = ((target_t - source_t[left]) / duration).clip(0.0, 1.0)
    q0, q1 = q[left], q[right]
    dot = np.sum(q0 * q1, axis=1)
    q1 = np.where((dot < 0.0)[:, None], -q1, q1)
    dot = np.abs(dot).clip(0.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    near = sin_theta < 1.0e-7
    w0 = np.sin((1.0 - alpha) * theta) / np.where(near, 1.0, sin_theta)
    w1 = np.sin(alpha * theta) / np.where(near, 1.0, sin_theta)
    w0 = np.where(near, 1.0 - alpha, w0)
    w1 = np.where(near, alpha, w1)
    result = w0[:, None] * q0 + w1[:, None] * q1
    result /= np.linalg.norm(result, axis=1, keepdims=True).clip(min=1.0e-12)
    return result


def _regular_times(start: float, end: float, rate: int) -> np.ndarray:
    first = math.ceil(start * rate - 1.0e-9) / rate
    count = int(math.floor((end - first) * rate + 1.0e-9)) + 1
    return first + np.arange(max(count, 0), dtype=np.float64) / rate


def _nearest_distance(source_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(source_t, target_t)
    right = np.clip(indices, 0, len(source_t) - 1)
    left = np.clip(indices - 1, 0, len(source_t) - 1)
    return np.minimum(np.abs(target_t - source_t[left]), np.abs(source_t[right] - target_t))


def process_scene(
    imu_path: Path, pose_path: Path, imu_rate: int, pose_rate: int,
    imu_max_distance: float = 0.03, pose_max_distance: float = 0.05,
    gravity_m_s2: float | None = None, raw_async: bool = False,
) -> dict[str, np.ndarray]:
    imu = sorted(_read_json(imu_path), key=lambda item: int(item["utime"]))
    pose = sorted(_read_json(pose_path), key=lambda item: int(item["utime"]))
    if len(imu) < 2 or len(pose) < 2:
        raise ValueError("Scene needs at least two IMU and pose records")
    origin_us = min(int(imu[0]["utime"]), int(pose[0]["utime"]))
    imu_t = (np.asarray([item["utime"] for item in imu], dtype=np.float64) - origin_us) / 1.0e6
    pose_t = (np.asarray([item["utime"] for item in pose], dtype=np.float64) - origin_us) / 1.0e6
    if np.any(np.diff(imu_t) <= 0) or np.any(np.diff(pose_t) <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    start, end = max(imu_t[0], pose_t[0]), min(imu_t[-1], pose_t[-1])
    if raw_async:
        imu_grid = imu_t[(imu_t >= start) & (imu_t <= end)]
        pose_grid = pose_t[(pose_t >= start) & (pose_t <= end)]
    else:
        imu_grid = _regular_times(start, end, imu_rate)
        pose_grid = _regular_times(start, end, pose_rate)
    imu_first_raw = np.asarray([item["rotation_rate"] for item in imu], dtype=np.float64)
    imu_second_raw = np.asarray([item["linear_accel"] for item in imu], dtype=np.float64)
    imu_orientation = np.asarray([item["q"] for item in imu], dtype=np.float64)
    position = np.asarray([item["pos"] for item in pose], dtype=np.float64)
    orientation = np.asarray([item["orientation"] for item in pose], dtype=np.float64)
    velocity = np.asarray([item["vel"] for item in pose], dtype=np.float64)
    pose_rate_raw = np.asarray([item["rotation_rate"] for item in pose], dtype=np.float64)
    acceleration = np.asarray([item["accel"] for item in pose], dtype=np.float64)
    if gravity_m_s2 is not None:
        # The CAN IMU quaternion maps IMU coordinates into a gravity-aligned
        # reference frame whose yaw is arbitrary.  Align that frame to the
        # global pose frame once at the first common timestamp.  nuScenes
        # places the IMU at the ego reference frame, so no extra translation
        # or axis permutation is applied here.
        imu_at_start = _interp_quaternion(imu_t, imu_orientation, np.asarray([start]))
        pose_at_start = _interp_quaternion(pose_t, orientation, np.asarray([start]))
        imu_start_rotation = _quaternion_wxyz_to_matrix(imu_at_start)[0]
        pose_start_rotation = _quaternion_wxyz_to_matrix(pose_at_start)[0]
        reference_to_global = pose_start_rotation @ imu_start_rotation.T
        imu_to_reference = _quaternion_wxyz_to_matrix(imu_orientation)
        imu_to_global = np.einsum("ij,njk->nik", reference_to_global, imu_to_reference)
        pose_to_global = _quaternion_wxyz_to_matrix(orientation)
        gravity = np.asarray([0.0, 0.0, float(gravity_m_s2)], dtype=np.float64)
        imu_second_raw = np.einsum("nij,nj->ni", imu_to_global, imu_second_raw) - gravity
        acceleration = np.einsum("nij,nj->ni", pose_to_global, acceleration) - gravity
        velocity = np.einsum("nij,nj->ni", pose_to_global, velocity)
    pose_q = _interp_quaternion(pose_t, orientation, pose_grid)
    imu_distance = _nearest_distance(imu_t, imu_grid)
    pose_distance = _nearest_distance(pose_t, pose_grid)
    return {
        "origin_timestamp_us": np.asarray(origin_us, dtype=np.int64),
        "imu_timestamp_us": np.asarray([item["utime"] for item in imu], dtype=np.int64),
        "pose_timestamp_us": np.asarray([item["utime"] for item in pose], dtype=np.int64),
        "imu_regular_timestamp_us": np.rint(imu_grid * 1.0e6).astype(np.int64) + origin_us,
        "pose_regular_timestamp_us": np.rint(pose_grid * 1.0e6).astype(np.int64) + origin_us,
        "imu_time": imu_grid.astype(np.float64),
        "pose_time": pose_grid.astype(np.float64),
        "acceleration_frame": np.asarray("global" if gravity_m_s2 is not None else "sensor"),
        "gravity_m_s2": np.asarray(0.0 if gravity_m_s2 is None else gravity_m_s2, dtype=np.float64),
        "sampling_mode": np.asarray("raw_async" if raw_async else "regular"),
        "imu_interpolation_distance": imu_distance.astype(np.float32),
        "pose_interpolation_distance": pose_distance.astype(np.float32),
        "imu_valid": (imu_distance <= imu_max_distance),
        "pose_valid": (pose_distance <= pose_max_distance),
        "imu_first": _interp(imu_t, imu_first_raw, imu_grid).astype(np.float32),
        "imu_second": _interp(imu_t, imu_second_raw, imu_grid).astype(np.float32),
        "pose_state": np.concatenate(
            [_interp(pose_t, position, pose_grid), _quaternion_wxyz_to_rotation6d(pose_q)], axis=-1
        ).astype(np.float32),
        "pose_first": np.concatenate(
            [_interp(pose_t, velocity, pose_grid), _interp(pose_t, pose_rate_raw, pose_grid)], axis=-1
        ).astype(np.float32),
        "pose_second": _interp(pose_t, acceleration, pose_grid).astype(np.float32),
    }


def _split_for_index(index: int, count: int) -> str:
    # Deterministic scene-level split used by smoke and provisional baseline.
    if index < max(1, int(count * 0.7)):
        return "train"
    if index < max(2, int(count * 0.85)):
        return "val"
    return "test"


def _official_trainval_splits(names: list[str], seed: int) -> dict[str, str]:
    if len(NUSCENES_OFFICIAL_VAL) != 150:
        raise RuntimeError("Corrupt embedded nuScenes official validation split")
    result = {}
    for name in names:
        if name in NUSCENES_OFFICIAL_VAL:
            result[name] = "test"
        else:
            digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
            result[name] = "val" if int.from_bytes(digest[:8], "big") % 10 == 0 else "train"
    return result


def _process_scene_job(arguments):
    (
        name, imu_path, pose_path, imu_rate, pose_rate, imu_distance,
        pose_distance, gravity, raw_async,
    ) = arguments
    return name, process_scene(
        imu_path, pose_path, imu_rate, pose_rate, imu_distance, pose_distance,
        gravity, raw_async,
    )


def build_dataset(
    raw_root: str | Path,
    meta_root: str | Path,
    output_root: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    raw_root, meta_root, output_root = Path(raw_root), Path(meta_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    scene_records = _read_json(meta_root / "scene.json")
    names = sorted(record["name"] for record in scene_records)
    maximum = config["data"].get("max_scenes")
    if maximum is not None:
        names = names[: int(maximum)]
    available_imu = {path.name.removesuffix("_ms_imu.json") for path in raw_root.glob("*_ms_imu.json")}
    available_pose = {path.name.removesuffix("_pose.json") for path in raw_root.glob("*_pose.json")}
    existing_shards = {path.stem for path in output_root.glob("scene-*.npz")}
    split_strategy = config["data"].get("split_strategy", "provisional")
    official_splits = (
        _official_trainval_splits(
            names, int(config["data"].get("split_seed", config["train"]["seed"]))
        )
        if split_strategy == "official_trainval" else {}
    )
    records = []
    jobs = []
    for index, name in enumerate(names):
        imu_path = raw_root / f"{name}_ms_imu.json"
        pose_path = raw_root / f"{name}_pose.json"
        if name not in available_imu or name not in available_pose:
            continue
        shard = output_root / f"{name}.npz"
        split = official_splits.get(name) if official_splits else _split_for_index(index, len(names))
        if split is None:
            continue
        record = {"scene": name, "split": split, "shard": shard.name}
        if name in existing_shards:
            try:
                with np.load(shard) as existing:
                    required = (*STREAMS, "imu_time", "pose_time", "imu_valid", "pose_valid")
                    frame_matches = (
                        not config["data"].get("gravity_compensation", False)
                        or ("acceleration_frame" in existing and str(existing["acceleration_frame"]) == "global")
                    )
                    expected_sampling = (
                        "raw_async" if config["data"].get("raw_async", False) else "regular"
                    )
                    sampling_matches = (
                        "sampling_mode" in existing
                        and str(existing["sampling_mode"]) == expected_sampling
                    )
                    if all(key in existing for key in required) and frame_matches and sampling_matches:
                        records.append(record)
                        continue
            except (OSError, ValueError):
                pass
        jobs.append((record, (
            name, imu_path, pose_path, int(config["data"]["imu_rate_hz"]), int(config["data"]["pose_rate_hz"]),
            float(config["data"].get("imu_max_interpolation_distance_seconds", 0.03)),
            float(config["data"].get("pose_max_interpolation_distance_seconds", 0.05)),
            (
                float(config["data"].get("gravity_m_s2", 9.80665))
                if config["data"].get("gravity_compensation", False) else None
            ),
            bool(config["data"].get("raw_async", False)),
        )))
    workers = int(config["data"].get("build_workers", 1))
    if workers <= 1:
        results = (_process_scene_job(arguments) for _, arguments in jobs)
        for (record, _), (_, arrays) in zip(jobs, results):
            _atomic_savez_compressed(output_root / record["shard"], arrays)
            records.append(record)
    else:
        record_by_name = {record["scene"]: record for record, _ in jobs}
        # Threads avoid fork deadlocks in train images where NumPy initializes a
        # large BLAS thread pool before dataset construction. JSON/NFS I/O and
        # NumPy interpolation still benefit from overlap here.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_scene_job, arguments) for _, arguments in jobs]
            for future in as_completed(futures):
                name, arrays = future.result()
                record = record_by_name[name]
                _atomic_savez_compressed(output_root / record["shard"], arrays)
                records.append(record)
    records.sort(key=lambda item: item["scene"])
    if not records:
        raise RuntimeError("No joined IMU/Pose scenes were built")
    stream_lengths = {name: [] for name in STREAMS}
    timestamp_audit: dict[str, Any] = {
        "nonfinite_values": 0, "nonpositive_imu_intervals": 0,
        "nonpositive_pose_intervals": 0,
    }
    for record in records:
        shard_path = output_root / record["shard"]
        record["shard_size_bytes"] = shard_path.stat().st_size
        record["shard_sha256"] = _sha256_file(shard_path)
        with np.load(shard_path) as data:
            for stream in STREAMS:
                values = np.asarray(data[stream])
                stream_lengths[stream].append(int(values.shape[0]))
                timestamp_audit["nonfinite_values"] += int(
                    values.size - np.isfinite(values).sum()
                )
            timestamp_audit["nonpositive_imu_intervals"] += int(
                np.sum(np.diff(np.asarray(data["imu_time"])) <= 0)
            )
            timestamp_audit["nonpositive_pose_intervals"] += int(
                np.sum(np.diff(np.asarray(data["pose_time"])) <= 0)
            )
    stats = {}
    for stream in STREAMS:
        chunks = []
        for record in records:
            if record["split"] == "train":
                with np.load(output_root / record["shard"]) as data:
                    chunks.append(np.asarray(data[stream], dtype=np.float64))
        values = np.concatenate(chunks, axis=0)
        stats[stream] = {"mean": values.mean(0).tolist(), "std": values.std(0).clip(min=1.0e-6).tolist()}
    manifest = {
        "version": config["data"]["version"],
        "imu_rate_hz": int(config["data"]["imu_rate_hz"]),
        "pose_rate_hz": int(config["data"]["pose_rate_hz"]),
        "context_seconds": float(config["data"]["context_seconds"]),
        "target_seconds": float(config["data"]["target_seconds"]),
        "window_stride_seconds": float(config["data"]["window_stride_seconds"]),
        "gravity_compensation": bool(config["data"].get("gravity_compensation", False)),
        "gravity_m_s2": float(config["data"].get("gravity_m_s2", 9.80665)),
        "motion_frame": "global" if config["data"].get("gravity_compensation", False) else "mixed-original",
        "sampling_mode": "raw_async" if config["data"].get("raw_async", False) else "regular",
        "records": records,
        "normalization": stats,
        "split_policy": (
            "official-train-90/10-hash;official-val-as-test"
            if official_splits else "deterministic-70-15-15-provisional"
        ),
        "audit": {
            **timestamp_audit,
            "scene_count": len(records),
            "split_counts": {
                split: sum(record["split"] == split for record in records)
                for split in ("train", "val", "test")
            },
            "stream_length_min_max": {
                name: [min(lengths), max(lengths)]
                for name, lengths in stream_lengths.items()
            },
        },
    }
    manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = output_root / "manifest.json"
    temporary_manifest = output_root / f".manifest.json.tmp-{os.getpid()}"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    return manifest


@dataclass
class WindowRef:
    record_index: int
    start_seconds: float


class IMUPoseDataset(Dataset):
    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        self.manifest = _read_json(self.root / "manifest.json")
        self.records = [item for item in self.manifest["records"] if item["split"] == split]
        if not self.records:
            raise ValueError(f"No records for split={split}")
        self.normalization = self.manifest["normalization"]
        self.context_seconds = float(self.manifest["context_seconds"])
        self.target_seconds = float(self.manifest["target_seconds"])
        self.raw_async = self.manifest.get("sampling_mode") == "raw_async"
        stride = float(self.manifest["window_stride_seconds"])
        self.windows = []
        for record_index, record in enumerate(self.records):
            with np.load(self.root / record["shard"]) as data:
                end = min(float(data["imu_time"][-1]), float(data["pose_time"][-1]))
                start = max(float(data["imu_time"][0]), float(data["pose_time"][0]))
            latest = end - self.context_seconds - self.target_seconds
            for value in np.arange(start, latest + 1.0e-9, stride):
                self.windows.append(WindowRef(record_index, float(value)))
        if not self.windows:
            raise ValueError("No complete windows")

    def __len__(self) -> int:
        return len(self.windows)

    def _slice(self, time: np.ndarray, start: float, length: int, rate: int) -> slice:
        index = int(np.searchsorted(time, start - 0.5 / rate, side="left"))
        if index + length > len(time):
            raise IndexError("Incomplete fixed-rate slice")
        return slice(index, index + length)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.windows[index]
        record = self.records[ref.record_index]
        with np.load(self.root / record["shard"]) as data:
            arrays = {name: np.asarray(data[name]) for name in (*STREAMS, "imu_time", "pose_time")}
        output: dict[str, Any] = {
            "scene": record["scene"], "context": {}, "target": {},
            "context_time": {}, "target_time": {},
        }
        for stream in STREAMS:
            rate = int(self.manifest["imu_rate_hz"] if stream in IMU_STREAMS else self.manifest["pose_rate_hz"])
            time = arrays["imu_time" if stream in IMU_STREAMS else "pose_time"]
            if self.raw_async:
                context_start = int(np.searchsorted(time, ref.start_seconds, side="left"))
                context_end = int(np.searchsorted(
                    time, ref.start_seconds + self.context_seconds, side="left"
                ))
                target_start = context_end
                target_end = int(np.searchsorted(
                    time,
                    ref.start_seconds + self.context_seconds + self.target_seconds,
                    side="left",
                ))
                if context_end <= context_start or target_end <= target_start:
                    raise IndexError("Incomplete raw asynchronous slice")
                context_slice = slice(context_start, context_end)
                target_slice = slice(target_start, target_end)
            else:
                context_length = round(self.context_seconds * rate)
                target_length = round(self.target_seconds * rate)
                context_slice = self._slice(time, ref.start_seconds, context_length, rate)
                target_slice = self._slice(
                    time, ref.start_seconds + self.context_seconds, target_length, rate
                )
            mean = np.asarray(self.normalization[stream]["mean"], dtype=np.float32)
            std = np.asarray(self.normalization[stream]["std"], dtype=np.float32)
            output["context"][stream] = torch.from_numpy((arrays[stream][context_slice] - mean) / std)
            output["target"][stream] = torch.from_numpy((arrays[stream][target_slice] - mean) / std)
            output["context_time"][stream] = torch.from_numpy(
                (time[context_slice] - ref.start_seconds).astype(np.float32)
            )
            output["target_time"][stream] = torch.from_numpy(
                (
                    time[target_slice] - ref.start_seconds
                    if self.raw_async
                    else time[target_slice] - ref.start_seconds - self.context_seconds
                ).astype(np.float32)
            )
        return output


def collate_variable_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad each modality independently while preserving timestamps and validity."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    output: dict[str, Any] = {
        "scene": [sample["scene"] for sample in samples],
        "context": {}, "target": {}, "context_time": {}, "target_time": {},
        "context_mask": {}, "target_mask": {},
    }
    for section in ("context", "target"):
        time_section = f"{section}_time"
        mask_section = f"{section}_mask"
        for stream in STREAMS:
            lengths = [int(sample[section][stream].shape[0]) for sample in samples]
            maximum = max(lengths)
            feature_dim = int(samples[0][section][stream].shape[-1])
            values = torch.zeros(
                len(samples), maximum, feature_dim, dtype=samples[0][section][stream].dtype
            )
            times = torch.zeros(
                len(samples), maximum, dtype=samples[0][time_section][stream].dtype
            )
            valid = torch.zeros(len(samples), maximum, dtype=torch.bool)
            for row, (sample, length) in enumerate(zip(samples, lengths)):
                values[row, :length] = sample[section][stream]
                times[row, :length] = sample[time_section][stream]
                if length < maximum:
                    times[row, length:] = sample[time_section][stream][-1]
                valid[row, :length] = True
            output[section][stream] = values
            output[time_section][stream] = times
            output[mask_section][stream] = valid
    return output
