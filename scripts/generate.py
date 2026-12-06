"""Generates visual anagrams with DeepFloyd IF for every pair x seed. Needs a GPU.

Run:
    python scripts/generate.py --pairs prompts/cifar.csv --out results/ours_cifar
    python scripts/generate.py --pairs prompts/cifar.csv --out results/try --limit-pairs 2 --seeds 0
    python scripts/generate.py --pairs prompts/cifar.csv --out results/try --dry-run   # no GPU, just checks

Ablations (Table 2), one folder per setting:
    --guidance 3 / 7 / 10
    --reduction alternating          (default: mean)
    --negative subjects              (view a gets subject_b as negative prompt, and the other way round)

Saves <out>/<pair_id>_seed<k>.png (256x256, identity view) plus <out>/config.json.
Existing images are skipped, so an interrupted run can be restarted.
Then score with:
    python scripts/evaluate.py results/ours_cifar --pairs prompts/cifar.csv --method ours
"""
import argparse
import json
import os
import subprocess
import time

import torch

from anagrams.prompts import load_pairs

DEFAULT_VIEWS = ["identity", "vflip"]
REDUCTIONS = {"mean": "mean", "alternating": "alternate"}  # our flag -> C's sampler name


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


def prompts_for(pair, negative):
    """The (positive, negative) prompt per view, in view order: view 0 = prompt_a, view 1 = prompt_b."""
    positives = [pair["prompt_a"], pair["prompt_b"]]
    if negative == "subjects":
        negatives = [pair["subject_b"], pair["subject_a"]]
    else:
        negatives = ["", ""]
    return positives, negatives


def run_sampler(s1, s2, views, conds, unconds, args, seed):
    """The one place that calls part C's sampler. Returns a 256x256 PIL image (identity view).

    conds, unconds: one (1, 77, 4096) embedding per view, conds[i] goes with views[i].
    """
    from anagrams.metrics import tensor_to_pil
    from anagrams.sampler import generate_illusion  # part C

    _, img256 = generate_illusion(
        (s1.unet, s1.scheduler), (s2.unet, s2.scheduler, s2.image_noising_scheduler),
        views, conds, unconds, seed,
        steps1=args.steps, steps2=args.steps, guidance1=args.guidance, guidance2=args.guidance2,
        reduction=REDUCTIONS[args.reduction], device=args.device,
    )
    return tensor_to_pil(img256.cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--guidance", type=float, default=7.0, help="stage I guidance (the gamma in Table 2)")
    parser.add_argument("--guidance2", type=float, default=4.0, help="stage II guidance")
    parser.add_argument("--steps", type=int, default=50, help="denoising steps, each stage")
    parser.add_argument("--reduction", choices=list(REDUCTIONS), default="mean")
    parser.add_argument("--negative", choices=["empty", "subjects"], default="empty",
                        help="negative prompt: '' (default) or the other view's subject")
    parser.add_argument("--embeds", help="t5.pt from cache_embeddings.py; skips loading T5")
    parser.add_argument("--stage1", help="default: IF_STAGE1 env var, else IF-I-M")
    parser.add_argument("--stage2", help="default: IF_STAGE2 env var, else IF-II-M")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-pairs", type=int, help="only the first N pairs (for a quick test)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit; loads no models")
    args = parser.parse_args()

    pairs = list(load_pairs(args.pairs).values())[: args.limit_pairs]
    seeds = parse_seeds(args.seeds)
    todo = [(p, s) for p in pairs for s in seeds
            if not os.path.exists(os.path.join(args.out, f"{p['pair_id']}_seed{s:03d}.png"))]
    needed = sorted({t for p in pairs for side in prompts_for(p, args.negative) for t in side})

    from anagrams.models import STAGE1_DEFAULT, STAGE2_DEFAULT
    stage1, stage2 = args.stage1 or STAGE1_DEFAULT, args.stage2 or STAGE2_DEFAULT
    commit, dirty = git_state()
    config = {"method": "ours", "stage1": stage1, "stage2": stage2, "views": args.views,
              "reduction": args.reduction, "negative": args.negative, "steps": args.steps,
              "guidance": args.guidance, "guidance2": args.guidance2, "seeds": seeds, "pairs": args.pairs, "embeds": args.embeds,
              "git_commit": commit, "git_dirty": dirty}

    print(f"{len(pairs)} pairs x {len(seeds)} seeds: {len(todo)} images to make, "
          f"{len(pairs) * len(seeds) - len(todo)} already exist")
    print(json.dumps(config, indent=2))
    if args.dry_run:
        print(f"{len(needed)} distinct prompts needed, e.g. {needed[:3]}")
        return
    if len(args.views) != 2:
        raise SystemExit("prompt pairs give 2 prompts; --views must name exactly 2 views")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    if dirty:
        print("warning: uncommitted changes; experiments should run from committed code")

    from anagrams.models import encode_prompts, load_embeddings, load_models
    from anagrams.views import get_view

    t0 = time.time()
    s1, s2 = load_models(stage1, stage2, device=args.device, load_text_encoder=args.embeds is None)
    if args.embeds:
        table = dict(zip(needed, load_embeddings(args.embeds, needed, args.device)))
    else:
        pe, _ = encode_prompts(s1, needed)
        table = dict(zip(needed, pe))
    print(f"models + {len(needed)} prompt embeddings ready in {time.time() - t0:.1f} s")
    views = [get_view(name) for name in args.views]

    done = 0
    start = time.time()
    for pair, seed in todo:
        positives, negatives = prompts_for(pair, args.negative)
        conds = [table[p][None].float() for p in positives]
        unconds = [table[n][None].float() for n in negatives]
        image = run_sampler(s1, s2, views, conds, unconds, args, seed)
        path = os.path.join(args.out, f"{pair['pair_id']}_seed{seed:03d}.png")
        image.save(path)
        done += 1
        if done == 1 or done % 20 == 0:
            print(f"{done}/{len(todo)} images, {(time.time() - start) / done:.1f} s per image, last {path}")
    if done:
        print(f"done: {done} new images in {args.out}, {(time.time() - start) / done:.1f} s per image")


if __name__ == "__main__":
    main()
