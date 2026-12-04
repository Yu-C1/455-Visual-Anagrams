"""Encode every prompt with T5 once and save the embeddings to one file.

T5 is ~11 GB and slow to load. With this file, the sampler (and anyone testing
on Colab) can skip it: load_models(load_text_encoder=False) + load_embeddings().

Run on a GPU node:
    IF_STAGE1=DeepFloyd/IF-I-XL-v1.0 python scripts/cache_embeddings.py --out $PROJ/embeddings/t5.pt

Output: a dict saved with torch.save
    {"model": <repo the T5 came from>,
     "prompts": [...],
     "embeds": {prompt: tensor of shape (77, 4096), float16}}
"""

import argparse
import os

import torch
from diffusers import DiffusionPipeline

from anagrams.models import STAGE1_DEFAULT
from anagrams.prompts import all_prompts, load_pairs

DEFAULT_PAIRS = ["prompts/cifar.csv", "prompts/custom.csv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS, help="prompt-pair CSVs to cover")
    parser.add_argument("--extra", nargs="*", default=[], help="more prompts to include")
    parser.add_argument("--out", required=True, help="output .pt file")
    parser.add_argument("--model", default=STAGE1_DEFAULT, help="IF stage I repo to take T5 from")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    prompts = set(args.extra) | {""}
    for path in args.pairs:
        prompts.update(all_prompts(load_pairs(path)))
    prompts = sorted(prompts)
    print(f"{len(prompts)} prompts from {', '.join(args.pairs)}")

    # Only the tokenizer + T5 are needed; skip the UNet.
    pipe = DiffusionPipeline.from_pretrained(args.model, unet=None, variant="fp16", dtype=torch.float16,
                                             safety_checker=None, watermarker=None).to(args.device)

    embeds = {}
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i:i + args.batch_size]
            pe, _ = pipe.encode_prompt(batch, do_classifier_free_guidance=False)   # (B, 77, 4096)
            for p, e in zip(batch, pe):
                embeds[p] = e.to(torch.float16).cpu()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"model": args.model, "prompts": prompts, "embeds": embeds}, args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"saved {len(embeds)} embeddings, shape {tuple(embeds[''].shape)}, {size_mb:.0f} MB -> {args.out}")


if __name__ == "__main__":
    main()
