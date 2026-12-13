# Pose2Motion

This implementation accompanies *Relation-Mediated Attention for Cross-Modal Information Transfer*. This directory provides source code and experiment configurations. Install third-party dependencies and supply datasets and checkpoints locally. Upstream components retain their respective terms and attributions.

Main-paper Tables 1 and 5 and supplementary Sections A and D.1.
All four operators are defined in `src/imu_pose/differential_operator.py`.
The four training seeds are 20260817–20260820.

| Config prefix | Paper condition | Mean linear RMSE (m/s) |
| --- | --- | ---: |
| `ca_index` | CA, index RoPE | 1.960915 |
| `ca_ct` | CA, point-time RoPE | 1.961639 |
| `z1_ct_local5_l64` | RMA, Stage 2 unrotated | 1.956766 |
| `z1_ed_local5_l64` | RMA, Stage 2 endpoint Δ-RoPE | 1.886557 |

The last two rows use the same Stage 1 physical-time RoPE and directed
offsets 1–5. The 3.58% decrease in Section D.1 is the mean of paired
seed-level percentage reductions.

Install `requirements.txt`. Prepare nuScenes metadata and CAN JSON records as
a dataset with the manifest and scene shards expected by
`src/imu_pose/data.py`. Use the same data and canonical initialization per
seed across all four configurations. For example:

```bash
PYTHONPATH=src python run.py --config configs/z1_ed_local5_l64_s20260817.yaml   --data-root /path/to/prepared-data --output outputs/endpoint-s20260817   --init-checkpoint /path/to/canonical-s20260817.pt
```

The paper reports final-step validation, using 2,509 queries in 80 scenes.
The manifest hash in each config identifies the reference preprocessed dataset.
