STREAM_DIMS = {
    "imu_first": 3,
    "imu_second": 3,
    "pose_state": 9,
    "pose_first": 6,
    "pose_second": 3,
}
STREAMS = tuple(STREAM_DIMS)
IMU_STREAMS = ("imu_first", "imu_second")
POSE_STREAMS = ("pose_state", "pose_first", "pose_second")

