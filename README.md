<p align="center">
  <img src="https://luo0207.github.io/PreciseGen/assets/PreciseGen.png" alt="PreciseGen" width="45%">
</p>

<h1 align="center">Enabling Precise Image Generation and Editing in Unified Multimodal Models</h1>

<div align="center">
  <p><a href="https://luo0207.github.io/yawenluo/">Yawen Luo</a><sup>1</sup> <a href="https://www.nxzhao.com/">Nanxuan Zhao</a><sup>2,†</sup> <a href="https://chenziwe.com/">Ziwen Chen</a><sup>2</sup> <a href="https://difanliu.github.io/">Difan Liu</a><sup>2</sup><br>
<a href="https://htzheng.github.io/">Haitian Zheng</a><sup>2</sup> <a href="https://krsingh.cs.ucdavis.edu/">Krishna Kumar Singh</a><sup>2</sup> <a href="https://twizwei.github.io/">Yiran Xu</a><sup>2,†</sup> <a href="https://tianfan.info/">Tianfan Xue</a><sup>1,3,✉</sup></p>
  <p><sup>1</sup> MMLab, CUHK &nbsp; <sup>2</sup> Adobe Research &nbsp; <sup>3</sup> CPII under InnoHK<br>
<sup>†</sup> Co-advisors &nbsp; <sup>✉</sup> Corresponding author</p>
</div>

<p align="center">
  <a href="https://luo0207.github.io/PreciseGen/"><img src="https://img.shields.io/badge/Project-Page-green" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/arXiv-PreciseGen-b31b1b" alt="arXiv">
  <a href="https://huggingface.co/yawenluo/PreciseGen"><img src="https://img.shields.io/badge/Hugging%20Face-Model-orange" alt="Model"></a>
  <a href="https://huggingface.co/datasets/yawenluo/PreciseGen360K"><img src="https://img.shields.io/badge/Hugging%20Face-PreciseGen360K-blue" alt="Dataset"></a>
</p>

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
- [Acknowledgements](#acknowledgements)

<a name="introduction"></a>
## 📷 Introduction

**PreciseGen** controls object placement and size in image generation and editing. A layout plan pairs each object description with a bounding box. Region-based attention routes descriptions to the corresponding visual tokens, and Boundary RoPE adjusts their positions along box edges.

The demos include ready-to-use plans. In the first generation example, twelve doughnuts form the digit **2**. In the first editing example, the fish doubles in size while the hook stays fixed. Click the preview to watch the demo.

<p align="center">
  <a href="https://luo0207.github.io/PreciseGen/assets/demo.mp4"><img src="docs/demo-preview.svg" alt="Watch the PreciseGen demo" width="85%"></a>
</p>

## ⚙️ Code

### Inference

#### 1. Environment Setup

Use Linux x86-64, a BF16-capable NVIDIA GPU and a CUDA 12.8-compatible driver. [uv](https://docs.astral.sh/uv/getting-started/installation/) installs Python 3.11 and creates separate environments for inference and training. The scripts select the right environment automatically.

```bash
git clone https://github.com/luo0207/PreciseGen.git
cd PreciseGen
bash tools/setup/env.sh
```

See [environment options](docs/usage.md#environment-setup) for uv installation and existing Conda environments.

#### 2. Download Checkpoints

Download the [PreciseGen weights](https://huggingface.co/yawenluo/PreciseGen) to `ckpts/PreciseGen/`. Allow about 35 GB of disk space for the model.

```bash
bash tools/setup/download_ckpt.sh
```

If you already have the weights, skip this step and pass `--model /path/to/PreciseGen` to either inference command.

#### 3. Run the Demos

```bash
bash tools/inference/t2i.sh
bash tools/inference/it2i.sh
```

Each command generates five PNGs with **CFG 2.5**, **50 steps** and **seed 42**. Editing also uses image CFG 1.0.

| Task | Inputs | Output directory |
| --- | --- | --- |
| Text to image | [Prompts and object boxes](demo/t2i.jsonl) | `outputs/t2i/t2i/` |
| Image editing | [Edit plans](demo/it2i.jsonl) and [source images](demo/images/) | `outputs/it2i/it2i/` |

For a quick installation check, append `--steps 2 --output outputs/check`. Use the full 50 steps to compare against the [reference images](demo/references/t2i/).

#### 4. Use Your Own Inputs

Both scripts accept a single JSON file or a JSONL batch. Start with one of the examples above. Use pixel coordinates `[left, top, right, bottom]` and canvas dimensions divisible by 32.

- **Generation** — set the global prompt and give each object a caption and a box.
- **Editing** — provide a source image and describe each change with before and after boxes. Relative image paths start from the input file’s directory.

```bash
head -n 1 demo/t2i.jsonl > demo/custom.json
# Edit demo/custom.json, then run:
bash tools/inference/t2i.sh --input demo/custom.json --cfg 2.5 --output outputs/custom
```

Custom T2I inputs default to CFG 4.0. The example sets it explicitly to match the demos. See [more examples and options](docs/usage.md#custom-inputs).

### Training

#### 1. Demo Training

Start from [SenseNova-U1-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1-8B-MoT). The [demo config](configs/demo.yaml) runs two optimizer steps on a mix of [10 generation examples and 10 editing pairs](demo/train/README.md).

> The demo trains the full generation branch. We tested it on one H20 with 140 GiB of GPU memory and a 200 GiB host memory limit. Reserve at least 180 GB of disk space for the checkpoint in addition to the base model.

```bash
bash tools/setup/env.sh train
bash tools/setup/download_ckpt.sh train
bash tools/train/train.sh --demo
```

Monitor `image_gen_loss` in the logs. The text loss stays at zero by design. The checkpoint is saved to `outputs/train-demo/checkpoints/2/`.

#### 2. Full Training

[PreciseGen360K](https://huggingface.co/datasets/yawenluo/PreciseGen360K) provides annotations and mappings to upstream images. Follow the [data preparation guide](docs/usage.md#full-training) to recover images and prepare weighted metadata. Exact reproduction requires additional subsets and the original sampling weights.

After setting up the training environment and base model above, update [configs/train.yaml](configs/train.yaml) and launch training on one node.

```bash
bash tools/train/train.sh --gpus 8
```

The default schedule runs 20,000 steps at a learning rate of `1e-5` and saves every 200 steps. Use `--resume` to continue a run or see [multi-node training](docs/usage.md#multi-node-training).

#### 3. Test a Checkpoint

Convert the demo checkpoint to Hugging Face format, then run the generation examples with the exported weights. This step uses both the training and inference environments.

```bash
bash tools/train/convert_ckpt.sh --src outputs/train-demo/checkpoints/2 \
  --tgt ckpts/demo-step-2 --extras-from ckpts/SenseNova-U1-8B-MoT
bash tools/inference/t2i.sh --model ckpts/demo-step-2 --output outputs/demo-step-2
```

<a name="acknowledgements"></a>
## 🤗 Acknowledgements

PreciseGen builds on [SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1). We thank the teams behind [Fine-T2I](https://huggingface.co/datasets/ma-xu/fine-t2i) and [ConceptEdit-12M](https://huggingface.co/datasets/inclusionAI/ConceptEdit-12M) for the source datasets.

See [LICENSE](LICENSE), [training notices](trainer/NOTICE) and [demo image sources](demo/train/README.md).
