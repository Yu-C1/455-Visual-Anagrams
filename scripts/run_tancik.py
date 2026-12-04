"""Generates Tancik-baseline flip illusions with Stable Diffusion v1.5. Needs a GPU.

Run:
    python scripts/run_tancik.py --pairs prompts/cifar.csv  --out results/tancik_cifar
    python scripts/run_tancik.py --pairs prompts/custom.csv --out results/tancik_custom
    python scripts/run_tancik.py --pairs prompts/cifar.csv  --out results/tancik_try --limit-pairs 2 --seeds 0

Saves <out>/<pair_id>_seed<k>.png (512x512, upright view) plus <out>/config.json.
Existing images are skipped, so an interrupted run can be restarted.
Then score with:
    python scripts/evaluate.py results/tancik_cifar --pairs prompts/cifar.csv --method tancik
"""
import argparse
import json
import os
import subprocess
import time

import torch

from anagrams.metrics import get_views, tensor_to_pil
from anagrams.prompts import load_pairs
from anagrams.tancik import DEFAULT_GUIDANCE, DEFAULT_STEPS, SD_MODEL, decode, encode_text, load_sd, sample_alternating

VIEW_NAMES = ["identity", "vflip"]


def parse_seeds(text):
    """"0-9" -> 0..9, "0,3,5" -> [0, 3, 5]."""
    if "-" in text:
        start, end = text.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(s) for s in text.split(",")]


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    parser.add_argument("--model", default=SD_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-pairs", type=int, help="only the first N pairs (for a quick test)")
    args = parser.parse_args()

    pairs = list(load_pairs(args.pairs).values())[: args.limit_pairs]
    seeds = parse_seeds(args.seeds)
    os.makedirs(args.out, exist_ok=True)

    commit, dirty = git_state()
    config = {"method": "tancik", "model": args.model, "views": VIEW_NAMES, "reduction": "alternating",
              "scheduler": "DDIM", "steps": args.steps, "guidance": args.guidance, "seeds": seeds,
              "pairs": args.pairs, "git_commit": commit, "git_dirty": dirty}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    if dirty:
        print("warning: uncommitted changes; experiments should run from committed code")

    unet, vae, tokenizer, text_encoder, scheduler = load_sd(args.model, args.device)
    prompts = sorted({p for pair in pairs for p in (pair["prompt_a"], pair["prompt_b"])} | {""})
    embeds = dict(zip(prompts, encode_text(tokenizer, text_encoder, prompts, args.device)))
    views = get_views(VIEW_NAMES)

    done = 0
    start = time.time()
    for pair in pairs:
        for seed in seeds:
            path = os.path.join(args.out, f"{pair['pair_id']}_seed{seed:03d}.png")
            if os.path.exists(path):
                continue
            latents = sample_alternating(
                unet, scheduler, views, [embeds[pair["prompt_a"]], embeds[pair["prompt_b"]]], embeds[""],
                num_steps=args.steps, guidance_scale=args.guidance,
                generator=torch.Generator().manual_seed(seed), device=args.device,
            )
            tensor_to_pil(decode(vae, latents).cpu()).save(path)
            done += 1
            if done == 1 or done % 20 == 0:
                print(f"{done} images, {(time.time() - start) / done:.1f} s per image, last {path}")
    print(f"done: {done} new images in {args.out}")


if __name__ == "__main__":
    main()
