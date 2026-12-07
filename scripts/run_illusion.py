import argparse
import os

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from PIL import Image

from anagrams.sampler import generate_illusion, load_views

class FakeUNet(torch.nn.Module):
    dtype = torch.float32

    def forward(self, x, t, encoder_hidden_states, class_labels=None, return_dict=False):
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        eps = 0.3 * x[:, :3] + 0.1 * bias
        return (torch.cat([eps, torch.zeros_like(eps)], dim=1),)


def save_row(images, path, size=256):
    row = torch.cat([F.interpolate(i.float(), size=size, mode="nearest") for i in images], dim=3)[0]
    row = ((row.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(row).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--views", nargs="+", default=["identity", "vflip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--weights", nargs="+", type=float)
    ap.add_argument("--reduction", default="mean")
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    assert len(args.prompts) == len(args.views)

    views = load_views(args.views)
    os.makedirs(args.out, exist_ok=True)

    if args.fake:
        device = "cpu"
        conds = [torch.full((1, 77, 8), float(i + 1)) for i in range(len(views))]
        unconds = [torch.zeros(1, 77, 8)] * len(views)
        sched = lambda: DDPMScheduler(variance_type="learned_range")
        stage1 = (FakeUNet(), sched())
        stage2 = (FakeUNet(), sched(), DDPMScheduler())
    else:
        from anagrams.models import encode_prompts, load_models

        device = "cuda"
        s1, s2 = load_models(device=device)
        prompt_embeds, negative_embeds = encode_prompts(s1, args.prompts)
        conds = [prompt_embeds[i:i + 1].float() for i in range(len(views))]
        unconds = [negative_embeds[i:i + 1].float() for i in range(len(views))]
        stage1 = (s1.unet, s1.scheduler)
        stage2 = (s2.unet, s2.scheduler, s2.image_noising_scheduler)

    for seed in args.seeds:
        img64, img256 = generate_illusion(stage1, stage2, views, conds, unconds, seed,
                                          steps1=args.steps, steps2=args.steps, guidance1=args.guidance,
                                          reduction=args.reduction, weights=args.weights, device=device)
        torch.save({"img64": img64.cpu(), "img256": img256.cpu(), "args": vars(args)},
                   f"{args.out}/seed{seed}.pt")
        save_row([v.forward(img64) for v in views], f"{args.out}/seed{seed}_64.png")
        save_row([v.forward(img256) for v in views], f"{args.out}/seed{seed}_256.png")
        print(f"seed {seed}: saved {args.out}/seed{seed}_256.png", flush=True)


if __name__ == "__main__":
    main()
