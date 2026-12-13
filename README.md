<h1 align="center">Relation-Mediated Attention<br>for Cross-Modal Information Transfer</h1>

<p align="center">
  Baolong Gao<sup>1</sup>, Yuhan Dong<sup>1</sup>, Fuchun Sun<sup>2</sup>, Yikai Wang<sup>3,*</sup>
</p>

<p align="center">
  <sup>1</sup> Shenzhen International Graduate School, Tsinghua University<br>
  <sup>2</sup> Department of Computer Science and Technology, Tsinghua University<br>
  <sup>3</sup> Beijing Normal University<br>
  <sup>*</sup> Corresponding author (<a href="mailto:yikaiw@bnu.edu.cn">yikaiw@bnu.edu.cn</a>)
</p>

<p align="center">
  <a href="https://gaobl1024.github.io/RMA">project page</a>
  &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.04108">arxiv</a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/Gaobl/RMA-weights/tree/main">model</a>
</p>

This repository contains five research implementations of Relation-Mediated Attention (RMA) and Δ-RoPE.

![RMA overview showing cross-modal interaction, performance across models, and the five applications](assets/rma-figure-1.png)

*Figure 1. Relation-mediated information transfer across multimodal models.*

| Implementation | Task and benchmark |
| --- | --- |
| [FastWAM](code/FastWAM/README.md) | Vision-to-action prediction on LIBERO |
| [FlowWAM](code/FlowWAM/README.md) | RGB relations for optical-flow and action prediction on RoboTwin 2.0 |
| [ME-Dex](code/ME-Dex/README.md) | Vision, touch, and action on RoboTwin 2.0 |
| [MMAudio](code/MMAudio/README.md) | Video-to-audio generation on VGGSound |
| [Pose2Motion](code/Pose2Motion/README.md) | Linear velocity estimation from nuScenes pose records |

Each implementation's README describes its dependencies, experiment configurations, and entry points. Supply the required datasets, model weights, and simulator environments locally as specified by each implementation.

## Third-party licenses

Upstream terms and attribution notices are included for [FastWAM](code/FastWAM/third_party_licenses/), [FlowWAM](code/FlowWAM/third_party_licenses/), [ME-Dex](code/ME-Dex/third_party_licenses/), and [MMAudio](code/MMAudio/third_party_licenses/). MMAudio's EDM2-derived [autoencoder utilities](code/MMAudio/mmaudio/ext/autoencoder/edm2_utils.py) are distributed under [CC BY-NC-SA 4.0](code/MMAudio/third_party_licenses/EDM2.txt) and come from [the upstream MMAudio implementation](https://github.com/hkchengrex/MMAudio/blob/main/mmaudio/ext/autoencoder/edm2_utils.py), which adapts [NVIDIA's EDM2](https://github.com/NVlabs/edm2).

## Citation

```bibtex
@article{gao2026relationmediated,
  title   = {Relation-Mediated Attention for Cross-Modal Information Transfer},
  author  = {Gao, Baolong and Dong, Yuhan and Sun, Fuchun and Wang, Yikai},
  journal = {arXiv preprint arXiv:2612.04108},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.04108},
  url     = {https://arxiv.org/abs/2612.04108}
}
```
