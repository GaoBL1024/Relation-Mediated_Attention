# ME-Dex

This implementation accompanies *Relation-Mediated Attention for Cross-Modal Information Transfer*. This directory provides source code and experiment configurations. Install third-party dependencies and supply datasets and checkpoints locally. Upstream components retain their respective terms and attributions.

Main-paper Tables 1 and 3 and supplementary Sections A, C.1, G, and H.
The implementation is in `runtime/models/delta_rope.py` and
`runtime/models/interval_bridge.py`. The bridge updates layer-local tactile
relations using visual relations before action readout. The configuration names
use the paper's endpoint labels. In the implementation `forward` means LateQ
and `reverse` means EarlyQ. Native retains the tactile expert.

The five configurations in `configs/` use one shared protocol. Table 3 uses
10,000 matched live-tactile cases, split equally across Clean and Random.
The LateQ bridge reaches 88.14% on Clean and 57.50% on Random.

Install `runtime/requirements.txt` and `training/requirements.txt` in a CUDA
environment. Set local paths for the Wan configuration, visual VAE, initialization,
tactile autoencoder, data, prompt table, and case-quality manifest. From this
directory, for example, use the following on one host with the configured
16 ranks and a batch size of 8 per rank.

```bash
torchrun --standalone --nproc-per-node=16 -m training.train --config configs/bridge_lateq.json
```

With the repository root and `runtime` on the Python import path,
`runtime/policy.py` provides the policy interface and live tactile input adapter.
The simulator, paired case list, and rollout launcher are external inputs.
