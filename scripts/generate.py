import argparse
import csv
import json
import os
import time

import torch
from diffusers import DDPMScheduler
from PIL import Image

from anagrams.prompts import all_prompts, load_pairs
from anagrams.sampler import generate_illusion, load_views, switch_weights


class FakeUNet(torch.nn.Module):
    dtype = torch.float32

    def forward(self, x, t, encoder_hidden_states, class_labels=None, return_dict=False):
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        eps = 0.3 * x[:, :3] + 0.1 * bias
        return (torch.cat([eps, torch.zeros_like(eps)], dim=1),)


def save_png(img, path):
    arr = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def encode_all(s1, prompts, device, chunk=32):
    embeds = {}
    for i in range(0, len(prompts), chunk):
        part = prompts[i:i + chunk]
        cond, uncond = s1.encode_prompt(part, do_classifier_free_guidance=True)
        for p, e in zip(part, cond):
            embeds[p] = e
        embeds.setdefault("", uncond[0])
    if "" in prompts:
        embeds[""] = s1.encode_prompt([""], do_classifier_free_guidance=False)[0][0]
    return embeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embeds")
    ap.add_argument("--views", nargs=2, default=["identity", "vflip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--weights", nargs=2, type=float)
    ap.add_argument("--schedule-from")
    ap.add_argument("--early-frac", type=float, default=0.5)
    ap.add_argument("--early-weight", type=float, default=0.7)
    ap.add_argument("--min-gap", type=float, default=0.03)
    ap.add_argument("--favor-late", action="store_true")
    ap.add_argument("--gain", type=float)
    ap.add_argument("--max-weight", type=float, default=0.9)
    ap.add_argument("--reduction", default="mean")
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--guidance2", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--negative-prompting", action="store_true")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    if args.only:
        pairs = {k: pairs[k] for k in args.only}
    if args.limit:
        pairs = dict(list(pairs.items())[:args.limit])
    gaps = {}
    if args.schedule_from:
        assert args.weights is None
        with open(args.schedule_from) as f:
            gaps = {r["pair_id"]: float(r["gap_at_05_seeds0to4"]) for r in csv.DictReader(f)}
        pairs = {k: v for k, v in pairs.items() if abs(gaps.get(k, 0)) >= args.min_gap}

    def strength(pid):
        if args.gain is None:
            return args.early_weight
        return min(0.5 + args.gain * abs(gaps[pid]), args.max_weight)

    views = load_views(args.views)

    os.makedirs(args.out, exist_ok=True)
    extra = args.out.rstrip("/") + "_stage1"
    os.makedirs(extra, exist_ok=True)
    with open(args.out.rstrip("/") + "_config.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    if args.schedule_from:
        with open(args.out.rstrip("/") + "_pair_weights.json", "w") as f:
            json.dump({pid: round(strength(pid), 4) for pid in pairs}, f, indent=1)

    todo = [(pid, seed) for pid in pairs for seed in args.seeds
            if not os.path.exists(f"{args.out}/{pid}_seed{seed:03d}.png")]
    print(f"{len(pairs)} pairs, {len(args.seeds)} seeds, {len(todo)} images to generate", flush=True)
    if not todo:
        return

    needed = all_prompts(pairs)
    if args.fake:
        device = "cpu"
        embeds = {p: torch.full((77, 8), float(i)) for i, p in enumerate(needed)}
        sched = lambda: DDPMScheduler(variance_type="learned_range")
        stage1 = (FakeUNet(), sched())
        stage2 = (FakeUNet(), sched(), DDPMScheduler())
    else:
        from anagrams.models import load_embeddings, load_models

        device = "cuda"
        s1, s2 = load_models(device=device, load_text_encoder=args.embeds is None)
        if args.embeds:
            stacked = load_embeddings(args.embeds, needed, device=device)
            embeds = dict(zip(needed, stacked))
        else:
            embeds = encode_all(s1, needed, device)
        stage1 = (s1.unet, s1.scheduler)
        stage2 = (s2.unet, s2.scheduler, s2.image_noising_scheduler)

    def emb(text):
        return embeds[text][None].to(device).float()

    start = time.time()
    for n, (pid, seed) in enumerate(todo, 1):
        pair = pairs[pid]
        conds = [emb(pair["prompt_a"]), emb(pair["prompt_b"])]
        if args.negative_prompting:
            unconds = [emb(pair["subject_b"]), emb(pair["subject_a"])]
        else:
            unconds = [emb(""), emb("")]

        weights = args.weights
        if args.schedule_from:
            weak = 1 if gaps[pid] > 0 else 0
            favored = [1 - strength(pid), 1 - strength(pid)]
            favored[weak] = strength(pid)
            if args.favor_late:
                weights = switch_weights([0.5, 0.5], args.early_frac, late=favored)
            else:
                weights = switch_weights(favored, args.early_frac)

        img64, img256 = generate_illusion(stage1, stage2, views, conds, unconds, seed,
                                          steps1=args.steps, steps2=args.steps,
                                          guidance1=args.guidance, guidance2=args.guidance2,
                                          reduction=args.reduction, weights=weights, device=device)

        name = f"{pid}_seed{seed:03d}.png"
        save_png(img64, f"{extra}/{name}")
        save_png(img256, f"{args.out}/{name}")

        if n % 10 == 0 or n == len(todo):
            per = (time.time() - start) / n
            print(f"{n}/{len(todo)}  {per:.1f}s per image  about {per * (len(todo) - n) / 60:.0f} min left",
                  flush=True)


if __name__ == "__main__":
    main()
