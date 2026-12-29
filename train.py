"""Launch PreciseGen from local HF weights and the configured dataset mix."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "trainer"


def prepare_data(root, metadata, output, exclude_subsets=()):
    meta = json.loads((root / metadata).read_text())
    for name in exclude_subsets:
        meta.pop(name, None)
    if not meta:
        raise ValueError("No training subsets remain after filtering")
    if not (root / "images").is_dir():
        raise FileNotFoundError(root / "images")
    for item in meta.values():
        annotation = root / item["annotation"].removeprefix("data/")
        if not annotation.is_file() or not annotation.stat().st_size:
            raise FileNotFoundError(f"Missing or empty annotation: {annotation}")
        item.update(root=str(root / "images"), annotation=str(annotation))
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "metadata.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as tmp:
        json.dump(meta, tmp, ensure_ascii=False, indent=2)
    os.replace(tmp.name, dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Train on the 20 bundled examples")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=int, default=1, help="Processes per node")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--wp", type=int, help="Weight parallel size (default up to 8)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = "demo.yaml" if args.demo else "train.yaml"
    defaults = yaml.safe_load((ROOT / "configs" / config).read_text())
    args.model = args.model or ROOT / defaults["model"]
    args.data = args.data or ROOT / defaults["data"]
    args.output = args.output or ROOT / defaults["output"]
    world = args.gpus * args.nodes
    wp = min(world, 8) if args.wp is None else args.wp
    if args.gpus < 1 or not 0 <= args.node_rank < args.nodes or wp not in (1, 2, 4, 8) or world % wp:
        parser.error("Check node rank, GPU count and --wp (1/2/4/8, must divide world size)")
    if args.nodes > 1 and not args.master_addr:
        parser.error("--master-addr is required for multiple nodes")
    model, output = args.model.resolve(), args.output.resolve()
    if not (model / "config.json").is_file():
        parser.error(f"Missing base model in {model}")
    if not args.resume and any((output / "checkpoints").glob("*")):
        parser.error("Existing checkpoints. Use a fresh --output or --resume")
    if args.resume and not any(
        p.parent.name != "ds_state" and p.stem.isdigit()
        for p in (output / "checkpoints").rglob("*.step")
    ):
        parser.error("No complete checkpoint found for --resume")
    if args.demo and world > 10:
        parser.error("Use at most 10 GPUs with the bundled dataset")
    meta = prepare_data(
        args.data.resolve(), defaults["metadata"], output, defaults.get("exclude_subsets", ())
    )
    os.environ.update(
        TRAIN_WORKERS=str(defaults.get("num_workers", 8)),
        CPU_OFFLOAD=str(int(defaults.get("cpu_offload", False))),
        TRAIN_LR=str(defaults["learning_rate"]), TRAIN_STEPS=str(defaults["total_steps"]),
        SAVE_STEPS=str(defaults["save_steps"]),
        JOB_NAME="PreciseGen", MODEL_NAME_OR_PATH=str(model), VOCAB_FILE=str(model),
        TOKENIZER_PATH=str(model), ROUTING_DATA_META_PATH=str(meta),
        SAVE_CKPT_FOLDER=f"local:{output}/checkpoints", RESUME=str(int(args.resume)),
        tensorboard_folder=str(output / "tensorboards"), wp_size=str(wp), tp_size="1",
        pp_size="1", SEED="42", max_sample_tokens=str(defaults.get("seq_length", 28672)), time_base_dist="logit_normal",
        PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), str(TRAIN), os.getenv("PYTHONPATH")])),
    )
    import torch
    if torch.cuda.device_count() < args.gpus:
        parser.error("Not enough visible CUDA devices")
    rendezvous = (["--standalone"] if args.nodes == 1 else [
        f"--nnodes={args.nodes}", f"--node-rank={args.node_rank}",
        f"--master-addr={args.master_addr}", f"--master-port={args.master_port}",
    ])
    os.chdir(TRAIN)
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", *rendezvous, f"--nproc-per-node={args.gpus}",
        "train_sensenovau1.py", "--config", "config.py", "--launcher", "torch", "--seed", "42", "--backend", "nccl",
    ])


if __name__ == "__main__":
    main()
