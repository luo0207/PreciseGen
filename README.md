<h1 align="center">
  <img src="docs/precisegen.svg" alt="PreciseGen" width="56%"><br>
  Enabling Precise Image Generation and Editing in Unified Multimodal Models
</h1>

<div align="center">
  <p><a href="https://luo0207.github.io/yawenluo/">Yawen Luo</a><sup>1</sup> <a href="https://www.nxzhao.com/">Nanxuan Zhao</a><sup>2,†</sup> <a href="https://chenziwe.com/">Ziwen Chen</a><sup>2</sup> <a href="https://difanliu.github.io/">Difan Liu</a><sup>2</sup><br>
<a href="https://htzheng.github.io/">Haitian Zheng</a><sup>2</sup> <a href="https://krsingh.cs.ucdavis.edu/">Krishna Kumar Singh</a><sup>2</sup> <a href="https://twizwei.github.io/">Yiran Xu</a><sup>2,†</sup> <a href="https://tianfan.info/">Tianfan Xue</a><sup>1,3,✉</sup></p>
  <p><sup>1</sup> MMLab, CUHK &nbsp; <sup>2</sup> Adobe Research &nbsp; <sup>3</sup> CPII under InnoHK<br>
<sup>†</sup> Co-advisors &nbsp; <sup>✉</sup> Corresponding author</p>
</div>

<p align="center">
  <a href="https://luo0207.github.io/PreciseGen/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.47191"><img src="https://img.shields.io/badge/arXiv-2612.47191-b31b1b" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2612.47191"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-ffcc4d" alt="HF Paper"></a>
  <a href="https://huggingface.co/yawenluo/PreciseGen"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-orange" alt="Model"></a>
  <a href="https://huggingface.co/datasets/yawenluo/PreciseGen360K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PreciseGen360K-blue" alt="Dataset"></a>
</p>

> **Note:** The original research was conducted during the first author’s internship at Adobe Research. All open-source materials for PreciseGen are part of an independent reproduction. Implementation details and results may differ from the original work. This release has no official affiliation with Adobe.

## 📋 Table of Contents

- [Introduction and demo video](#introduction)
- [Inference](#inference)
  - [Environment setup](#1-environment-setup)
  - [Download checkpoints](#2-download-checkpoints)
  - [Run the demos](#3-run-the-demos)
  - [Use your own inputs](#4-use-your-own-inputs)
- [Training](#training)
  - [Demo training](#1-demo-training)
  - [Full training](#2-full-training)
  - [Test a checkpoint](#3-test-a-checkpoint)
- [BibTeX](#bibtex)
- [Acknowledgements](#acknowledgements)

<a name="introduction"></a>
## 📷 Introduction

**TL;DR:** PreciseGen enables precise image generation and editing in unified multimodal models by planning object boxes and captions, routing each caption solely to visual tokens inside its box, and shifting boundary tokens' RoPE indices to the exact box edges.

<p align="center">
  <a href="https://luo0207.github.io/PreciseGen/assets/demo.mp4"><img src="docs/demo-preview.svg" alt="Watch the PreciseGen demo" width="85%"></a>
</p>

## ⚙️ Code

### Inference

#### 1. Environment Setup

We use Python 3.11, PyTorch 2.8.0 and CUDA 12.8. See [setup options](docs/usage.md#environment-setup) for hardware requirements and Conda support.

```bash
git clone https://github.com/luo0207/PreciseGen.git
cd PreciseGen

pip install uv  # Skip if uv is already installed
bash tools/setup/env.sh
```

#### 2. Download Checkpoints

Download the [PreciseGen weights](https://huggingface.co/yawenluo/PreciseGen) to `ckpts/PreciseGen/`.

```bash
bash tools/setup/download_ckpt.sh
```

#### 3. Run the Demos

```bash
bash tools/inference/t2i.sh
bash tools/inference/it2i.sh
```

All ten demos use 50 sampling steps, CFG 2.5 and seed 42.

| Task | Inputs | Output directory |
| --- | --- | --- |
| Text to image | [Prompts and object boxes](demo/t2i.jsonl) | `outputs/t2i/t2i/` |
| Image editing | [Edit plans](demo/it2i.jsonl) and [source images](demo/images/) | `outputs/it2i/it2i/` |

#### 4. Use Your Own Inputs

Edit a [JSON or JSONL example](docs/usage.md#custom-inputs) and pass it with `--input`.

```bash
head -n 1 demo/t2i.jsonl > demo/custom.json
# Edit demo/custom.json before running inference.
bash tools/inference/t2i.sh --input demo/custom.json --cfg 2.5 --output outputs/custom
```

### Training

#### 1. Demo Training

Fine-tune [SenseNova-U1-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1-8B-MoT) for two steps on [20 bundled examples](demo/train/README.md).

> Reserve at least 180 GB of disk space for the checkpoint. See [memory requirements](docs/usage.md#train-with-the-bundled-examples).

```bash
bash tools/setup/env.sh train
bash tools/setup/download_ckpt.sh train
bash tools/train/train.sh --demo
```

The demo saves its checkpoint to `outputs/train-demo/checkpoints/2/`.

#### 2. Full Training

Follow the [PreciseGen360K preparation guide](docs/usage.md#full-training) and set the paths in [configs/train.yaml](configs/train.yaml).

> Exact reproduction requires additional subsets and the original sampling weights.

```bash
bash tools/train/train.sh --gpus 8
```

For distributed training, see [multi-node setup](docs/usage.md#multi-node-training).

#### 3. Test a Checkpoint

Convert the demo checkpoint to Hugging Face format and run inference.

```bash
bash tools/train/convert_ckpt.sh --src outputs/train-demo/checkpoints/2 \
  --tgt ckpts/demo-step-2 --extras-from ckpts/SenseNova-U1-8B-MoT
bash tools/inference/t2i.sh --model ckpts/demo-step-2 --output outputs/demo-step-2
```

## BibTeX

```bibtex
@misc{luo2026precisegenenablingpreciseimage,
      title={PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models},
      author={Yawen Luo and Nanxuan Zhao and Ziwen Chen and Difan Liu and Haitian Zheng and Krishna Kumar Singh and Yiran Xu and Tianfan Xue},
      year={2026},
      eprint={2612.47191},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.47191},
}
```

<a name="acknowledgements"></a>
## 🤗 Acknowledgements

We thank [SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1), [Fine-T2I](https://huggingface.co/datasets/ma-xu/fine-t2i) and [ConceptEdit-12M](https://huggingface.co/datasets/inclusionAI/ConceptEdit-12M) for their models and datasets.

See [LICENSE](LICENSE), [training notices](trainer/NOTICE) and [demo image sources](demo/train/README.md).
