# MMAudio

This implementation accompanies *Relation-Mediated Attention for Cross-Modal Information Transfer*. This directory provides source code and experiment configurations. Install third-party dependencies and supply datasets and checkpoints locally. Upstream components retain their respective terms and attributions.

Main-paper Table 1 and Figure 5 and supplementary Sections A, C.2, F, and H.
The relation path is in `mmaudio/model/headpair.py`. `paper_configs/` contains
overrides for all six rows of supplementary Table 12 and the associated raw
reference metrics. Main5 LateQ uses lags 1, 2, 4, 8, and 16 in all four joint
blocks. Main5 EarlyQ swaps the Stage 1 endpoints and preserves Stage 2 addresses.

Install with `python -m pip install -e .` in a CUDA environment. Use VGGSound-only
caches and local encoder, VAE and vocoder assets in the locations specified by
`config/data/base.yaml` and `config/base_config.yaml`. Set the common
initialization weights and input paths for your deployment. Launch with the
paper overrides, for example on a single host for Adjacent1:

```bash
mapfile -t overrides < paper_configs/adjacent1.txt
torchrun --standalone --nproc-per-node=8 train.py "${overrides[@]}"
```

For the other configurations, load the matching file in `paper_configs/`.
Choose a rank count that divides the global batch size of 512 and fits the
per-rank batch on your devices. Email notifications are disabled in this package.
`python -m pipeline.generate --help` lists the arguments for generating audio
from the resolved config, stored EMA weights, and cached test inputs.
Match the 15,221 test clips, generation seed 20260929, 25 Euler steps and
guidance 4.5 for Table 12. The nine metric definitions are in Section F.
The upstream MMAudio author metadata identifies the base project.
