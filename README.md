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

## 📷 Introduction

PreciseGen controls object placement and size in image generation and editing. It routes each caption to its bounding box and uses Boundary RoPE to align visual tokens with the box edges.

<p align="center">
  <a href="https://luo0207.github.io/PreciseGen/assets/demo.mp4"><img src="https://luo0207.github.io/PreciseGen/assets/demo-cover.png" alt="Watch the PreciseGen demo" width="85%"></a>
</p>

## ⚙️ Code

### Inference

#### 1. Environment Setup

Use Linux x86-64 and a BF16-capable NVIDIA GPU with a CUDA 12.8-compatible driver. [uv](https://docs.astral.sh/uv/getting-started/installation/) installs Python 3.11 and manages separate environments for inference and training.

```bash
git clone https://github.com/luo0207/PreciseGen.git
cd PreciseGen
bash tools/setup/env.sh
```

#### 2. Download Checkpoints

```bash
bash tools/setup/download_ckpt.sh
```

#### 3. Run Inference

```bash
bash tools/inference/t2i.sh    # Text to image
bash tools/inference/it2i.sh   # Image editing
```

Each script generates five images in `outputs/` with CFG 2.5, 50 steps and seed 42.

[Generation examples](demo/t2i.jsonl) · [Editing examples](demo/it2i.jsonl) · [Custom inputs](docs/usage.md#custom-inputs)

### Training

Run two training steps on the [20 bundled examples](demo/train/README.md).

```bash
bash tools/setup/env.sh train
bash tools/setup/download_ckpt.sh train
bash tools/train/train.sh --demo
```

For full training, follow the [data preparation guide](docs/usage.md#full-training). [PreciseGen360K](https://huggingface.co/datasets/yawenluo/PreciseGen360K) provides annotations and image mappings. Exact reproduction requires additional data and sampling weights.

[Environment options](docs/usage.md#environment-setup) · [Multi-node training](docs/usage.md#multi-node-training) · [Checkpoint export](docs/usage.md#test-your-checkpoint)

## 🤗 Acknowledgements

Built on [SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1). See [LICENSE](LICENSE) and [NOTICE](trainer/NOTICE).
