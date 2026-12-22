<div align="center">

# PreciseGen
### Enabling Precise Image Generation and Editing in Unified Multimodal Models

[Yawen Luo](https://luo0207.github.io/yawenluo/)<sup>1</sup> · [Nanxuan Zhao](https://www.nxzhao.com/)<sup>2,†</sup> · [Ziwen Chen](https://chenziwe.com/)<sup>2</sup> · [Difan Liu](https://difanliu.github.io/)<sup>2</sup><br>
[Haitian Zheng](https://htzheng.github.io/)<sup>2</sup> · [Krishna Kumar Singh](https://krsingh.cs.ucdavis.edu/)<sup>2</sup> · [Yiran Xu](https://twizwei.github.io/)<sup>2,†</sup> · [Tianfan Xue](https://tianfan.info/)<sup>1,3,✉</sup>

<sup>1</sup> MMLab, CUHK &nbsp; <sup>2</sup> Adobe Research &nbsp; <sup>3</sup> CPII under InnoHK<br>
<sup>†</sup> Co-advisors &nbsp; <sup>✉</sup> Corresponding author

[**Project page**](https://luo0207.github.io/PreciseGen/) · [**Model**](https://huggingface.co/yawenluo/PreciseGen) · [**PreciseGen360K**](https://huggingface.co/datasets/yawenluo/PreciseGen360K)

</div>

| Doughnuts forming 2 | Lemons forming 0 | Macarons forming 王 |
|:---:|:---:|:---:|
| ![Doughnuts](demo/references/t2i/000_seed42.png) | ![Lemons](demo/references/t2i/001_seed42.png) | ![Macarons](demo/references/t2i/002_seed42.png) |

[Introduction](#introduction) · [Inference](#inference) · [Examples](#examples) · [Training](#training) · [Environment setup](#environment-setup) · [Acknowledgements](#acknowledgements)

## Introduction

PreciseGen uses object descriptions and bounding boxes to control where objects appear and how much space they occupy. For example, each doughnut in the first image has its own box. For editing, a pair of boxes can describe where an object starts and where it should move.

This repository implements the generation and editing stage with SenseNova-U1, region-based attention and Boundary RoPE. The demos supply the layout plans as JSONL. To try your own layout, follow [Custom inputs](#custom-inputs).

## Inference

Use Linux x86-64, a BF16-capable NVIDIA GPU and a driver compatible with CUDA 12.8. Reserve about 35 GB of disk space for the model alone.

### 1. Set up the environment

```bash
git clone https://github.com/luo0207/PreciseGen.git
cd PreciseGen
```

[uv](https://docs.astral.sh/uv/) installs Python 3.11, creates an isolated environment and installs the packages used by PreciseGen. The launch scripts select the environment automatically. If you already have the dependencies in Conda or a virtual environment, [use your own Python](#environment-setup) and skip this setup step.

Run `uv --version`. If uv is missing, use the [official Linux installer](https://docs.astral.sh/uv/getting-started/installation/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

From the repository root, create the inference environment with Transformers 4.57.1.

```bash
bash tools/setup/env.sh
```

### 2. Download the checkpoint

```bash
bash tools/setup/download_ckpt.sh
```

If model access requires authentication, run `.venv/bin/hf auth login` before downloading or provide `HF_TOKEN` through your environment. With local HF weights, skip the download and pass `--model /path/to/PreciseGen` to either inference script.

### 3. Run the demos

Each command generates five images using CFG 2.5, 50 steps and seed 42 on the first visible GPU.

```bash
# Text to image
bash tools/inference/t2i.sh

# Image editing
bash tools/inference/it2i.sh
```

For a quick check, append `--steps 2 --output outputs/check`. Use 50 steps to compare quality. Reusing an input stem, output directory and seed overwrites the corresponding PNGs.

## Examples

### Text to image

Run `bash tools/inference/t2i.sh` to generate the [five selected cases](demo/t2i.jsonl) with CFG 2.5, 50 steps and seed 42. Compare the files under `outputs/t2i/t2i/` with these reference images.

| Output | Candidate | Subject |
|---|---:|---|
| [000_seed42.png](demo/references/t2i/000_seed42.png) | 18 | Doughnuts forming 2 |
| [001_seed42.png](demo/references/t2i/001_seed42.png) | 16 | Lemons forming 0 |
| [002_seed42.png](demo/references/t2i/002_seed42.png) | 10 | Macarons forming 王 |
| [003_seed42.png](demo/references/t2i/003_seed42.png) | 08 | Flowers forming E |
| [004_seed42.png](demo/references/t2i/004_seed42.png) | 06 | The word “precise” in 3D |

Other T2I inputs retain CFG 4.0 by default. Use `--cfg` to override it.

### Image editing

Running `bash tools/inference/it2i.sh` processes all five [project page](https://luo0207.github.io/PreciseGen/) examples with CFG 2.5, image CFG 1.0, 50 steps and seed 42. The prompts and boxes were reconstructed from the published examples. The dolphin uses one box per letter.

| File in `outputs/it2i/it2i/` | Edit |
| --- | --- |
| `000_seed42.png` | Double the size of the fish while keeping the hook fixed |
| `001_seed42.png` | Move the piggy bank left by about two-thirds of its width |
| `002_seed42.png` | Rearrange three spice bowls into a triangle |
| `003_seed42.png` | Remove the black rabbits and add hats to the white rabbits |
| `004_seed42.png` | Spell DOLPHIN with seven blocks |

Both scripts accept a single JSON file or a JSONL batch with one example per line. To split a batch across GPUs, start one process per GPU. Each GPU loads a full model.

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 inference.py --task it2i
```

### Custom inputs

Start from [the five generation examples](demo/t2i.jsonl) or [the five editing examples](demo/it2i.jsonl). Keep the width and height positive multiples of 32. Boxes use pixel coordinates in the order `[left, top, right, bottom]`.

- **Text to image** — edit the global prompt, object descriptions and boxes on the output canvas.
- **Image editing** — set `image` relative to the JSON file or use an absolute path. Describe each change with before and after captions and boxes in the respective image coordinates. Only the source image is needed.

```bash
bash tools/inference/t2i.sh --input demo/t2i.jsonl --seed 7 --output outputs/custom
head -n 1 demo/it2i.jsonl > demo/fish.json
bash tools/inference/it2i.sh --input demo/fish.json
```

## Training

Training uses a separate environment for Transformers 4.43.4 and FlashAttention. The setup script selects a prebuilt FlashAttention wheel for Python 3.11, PyTorch 2.8 and CUDA 12 on Linux x86-64.

### Train with the bundled examples

The [training subset](demo/train/README.md) includes 10 text-to-image examples and 10 editing pairs from [PreciseGen360K](https://huggingface.co/datasets/yawenluo/PreciseGen360K). All 30 images are included. Only the base model needs to be downloaded.

```bash
bash tools/setup/env.sh train
bash tools/setup/download_ckpt.sh train
bash tools/train/train.sh --demo
```

With an existing base model, skip the download and append `--model /path/to/SenseNova-U1-8B-MoT` to the last command. The [demo config](configs/demo.yaml) samples the two tasks equally and runs two optimizer steps. This is a short training run with packed examples, so individual samples can repeat or be skipped. Use a new `--output` directory for another run.

The demo still trains the full generation branch and flow matching modules. It uses an 8,192-token sequence and keeps optimizer state in CPU memory. The single-GPU test used an H20 with 140 GiB of GPU memory and a 200 GiB host memory limit. Allow at least 180 GB of free space for a full training checkpoint, in addition to the base model. Monitor `image_gen_loss` for this generation-only run. The text loss is zero by design.

The step-2 checkpoint is saved under `outputs/train-demo/checkpoints/2`. To try it, follow the export instructions below using that path as `--src`.

### Full training

Use [PreciseGen360K](https://huggingface.co/datasets/yawenluo/PreciseGen360K) for full training. The dataset release contains annotations and image recovery mappings for ConceptEdit, Fine_T2I and Fine_T2I_Global. It does not include the source pixels. Download it with an authorized Hugging Face account and follow the dataset card to recover the images from the upstream datasets.

```bash
bash tools/setup/env.sh train
bash tools/setup/download_ckpt.sh train
.venv-train/bin/hf download yawenluo/PreciseGen360K --repo-type dataset --local-dir data/PreciseGen360K
```

Keep the downloaded archives separate from the prepared training data. For [configs/train.yaml](configs/train.yaml), collect the recovered images under `data/images/` using the relative paths in the annotations. Combine per-sample JSON records into JSONL files under `data/sample/`. The launcher reads `data/sample/sample_data_meta_45_45_10_spatial_3_1_1.json`. Each entry needs a task, annotation path relative to the data directory, length and repeat_time. See [the demo metadata](demo/train/metadata.json) for the format. The launcher fills in the image root and preserves sampling weights.

The three archives alone do not supply the original weighted metadata or all seven training subsets. Exact reproduction of the 45/45/10 mix and 3/1/1 spatial split requires those additional inputs. For a different mix, set `metadata` in the training config to your prepared metadata file. Run the following command once the data is prepared.

```bash
bash tools/train/train.sh --gpus 8
```

### Multi-node training

Use shared model, data and output paths. For two nodes with eight GPUs each, replace `10.0.0.1` with the address of node 0 and run one command per node.

```bash
# Node 0
bash tools/train/train.sh --gpus 8 --nodes 2 --node-rank 0 --master-addr 10.0.0.1

# Node 1
bash tools/train/train.sh --gpus 8 --nodes 2 --node-rank 1 --master-addr 10.0.0.1
```

The training script uses torchrun. The default weight parallel size is the smaller of 8 and the global GPU count. Set `--wp` to 1, 2, 4 or 8 if needed. It must divide the global GPU count. A single GPU may run out of memory during training.

Training updates the generation branch and flow matching modules. Checkpoints are saved locally every 200 steps by default. Add `--resume` to continue with the same data and parallel settings.

### Test your checkpoint

Export a trusted training checkpoint with the training environment. To run the exported model, first set up the [inference environment](#1-set-up-the-environment).

```bash
bash tools/train/convert_ckpt.sh --src outputs/train/checkpoints/200 \
    --tgt ckpts/step-200 --extras-from ckpts/SenseNova-U1-8B-MoT
bash tools/inference/t2i.sh --model ckpts/step-200 --output outputs/step-200
```

## Environment setup

The setup scripts install Python 3.11 under `.venv-python/` by default and copy packages into separate environments for inference (`.venv/`) and training (`.venv-train/`). This avoids links to a temporary package cache. Keep all three directories on persistent storage when switching machines. If you set `UV_PYTHON_INSTALL_DIR`, use a persistent path visible on each machine.

Run `bash tools/setup/env.sh inference` or `bash tools/setup/env.sh train` again after moving the checkout or losing an interpreter. Setup preserves older unmanaged environments in a sibling backup directory before creating a replacement. The environments are local build artifacts. Recreate them on a different platform.

To use existing environments instead, skip setup and point the wrappers at the appropriate executables. Set only the variable for the task you need. The inference dependencies are in [requirements.txt](requirements.txt). Training uses [trainer/requirements.txt](trainer/requirements.txt) and the matching FlashAttention wheel in [env.sh](tools/setup/env.sh).

```bash
export PRECISEGEN_INFER_PYTHON=/path/to/inference/bin/python
export PRECISEGEN_TRAIN_PYTHON=/path/to/training/bin/python
bash tools/inference/t2i.sh --help
bash tools/train/train.sh --help
```

For direct `hf` and `torchrun` commands below, use the executables from the corresponding environment if you skip setup.

## Acknowledgements

PreciseGen builds on [SenseNova-U1](https://github.com/OpenSenseNova/SenseNova-U1). See the [Apache 2.0 license](LICENSE) and [training notices](trainer/NOTICE). The [training sample documentation](demo/train/README.md) lists image sources and preprocessing details.
