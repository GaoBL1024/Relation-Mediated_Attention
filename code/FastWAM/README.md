# FastWAM

This implementation accompanies *Relation-Mediated Attention for Cross-Modal Information Transfer*. This directory provides source code and experiment configurations. Install third-party dependencies and supply datasets and checkpoints locally. Upstream components retain their respective terms and attributions.

## Paper mapping

Main-paper Tables 1 and 2, Figure 4, and supplementary Sections A, D, E, H, and M.

| Configuration | Hydra task for LIBERO |
| --- | --- |
| Native joint attention | `libero_joint_2cam224_1e-4` |
| Cross-frame LateQ | `libero_joint_amf_plus_2cam224_1e-4` |
| Same-frame LateQ | `libero_joint_amf_plus_wc_2cam224_1e-4` |
| Cross-frame EarlyQ | `libero_joint_amf_plus_reverse_2cam224_1e-4` |
| Bidirectional | `libero_joint_amf_plus_bidirectional_2cam224_1e-4` |

The relation path is in `src/fastwam/models/wan22/amf_plus.py`. The EarlyQ run
in Table 1 reaches 99.05% LIBERO success. Table 2 aggregates three seeds and
reports sample variance. Supplementary Table 11 shows a single-seed
trajectory. The expanded-CA and index-RoPE executables and the LIBERO-Plus
and RoboTwin evaluation launchers are external to this package.

## Entry points

Install the package with `python -m pip install -e .` in a CUDA environment with
the LIBERO simulator. Set the dataset paths in `configs/data`, supply the
Wan and action-backbone assets, and select a task from the table. For example:

```bash
python scripts/train.py task=libero_joint_amf_plus_reverse_2cam224_1e-4 seed=45
python experiments/libero/run_libero_manager.py task=libero_joint_amf_plus_reverse_2cam224_1e-4 ckpt=/path/to/checkpoint.pt
```

Use 50 episodes for each of the 40 tasks to match Section E.
