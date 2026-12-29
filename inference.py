"""Generate images from a PreciseGen JSON example or JSONL test set."""
import argparse
import json
import os
import sys
from pathlib import Path

from pipeline.prompts import prepare_it2i, prepare_t2i

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["t2i", "it2i"], default="t2i")
    parser.add_argument("--model", type=Path, default=ROOT / "ckpts/PreciseGen")
    parser.add_argument("--input", type=Path, help="JSON example or JSONL batch")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cfg", type=float)
    parser.add_argument("--image-cfg", type=float, default=1.0)
    args = parser.parse_args()
    selected = ROOT / "demo/t2i.jsonl"
    source = args.input or (ROOT / "demo/it2i.jsonl" if args.task == "it2i" else selected)
    default_cfg = 2.5 if args.task == "it2i" or source.resolve() == selected else 4.0
    if not (args.model / "config.json").is_file():
        parser.error("Run bash tools/setup/download_ckpt.sh or specify --model <HF directory>")
    if args.steps < 1:
        parser.error("--steps must be positive")
    data = source.read_text()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()] if source.suffix == ".jsonl" else [json.loads(data)]
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    if rank >= len(rows):
        return
    import torch
    from PIL import Image
    import sensenova_u1
    from sensenova_u1.utils import load_model_and_tokenizer

    torch.cuda.set_device(rank)
    sensenova_u1.set_attn_backend("sdpa")
    model, tokenizer = load_model_and_tokenizer(str(args.model.resolve()), dtype=torch.bfloat16, device="cuda")
    model.eval()
    editing = args.task == "it2i"
    if editing:
        from pipeline.it2i import EditingRouting
        adapter = EditingRouting(model)
    else:
        from pipeline.t2i import install_adapter
        install_adapter(model)
    settings = dict(
        num_steps=args.steps, seed=args.seed, cfg_norm="none", timestep_shift=3.0,
        cfg_scale=args.cfg if args.cfg is not None else default_cfg,
        cfg_interval=(0, 1), think_mode=False, batch_size=1,
    )
    folder = args.output / args.task / source.stem
    folder.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i in range(rank, len(rows), world):
            row = rows[i]
            size = row["width"], row["height"]
            if any(n <= 0 or n % 32 for n in size):
                raise ValueError("Width and height must be positive multiples of 32")
            if editing:
                with Image.open(source.parent / row["image"]) as f:
                    image = f.convert("RGB")
                plan = prepare_it2i(row["prompt"], row["changes"])
                prompt = adapter.configure(plan, image.size, size)
                tensor = model.it2i_generate(tokenizer, prompt, [image], image_size=size,
                                             img_cfg_scale=args.image_cfg, **settings)
            else:
                prompt, plan = prepare_t2i(row["prompt"], row["objects"], *size)
                tensor = model.t2i_generate(tokenizer, prompt, image_size=size, routing_info=plan,
                                            routing_block_size=128, routing_scale_mode="infer-default", **settings)
            pixels = ((tensor[0].float() * 0.5 + 0.5).clamp(0, 1) * 255).round().byte()
            out = folder / f"{i:03d}_seed{args.seed}.png"
            Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(out)
            print(out, flush=True)


if __name__ == "__main__":
    main()
