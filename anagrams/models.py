"""Loads the two DeepFloyd IF models: stage I makes a 64x64 image, stage II upscales it to 256x256.

    s1, s2 = load_models()

Also turns prompts into text embeddings, or reads them from the file made by cache_embeddings.py.
"""

import os
import torch
from diffusers import DiffusionPipeline

STAGE1_DEFAULT = os.environ.get("IF_STAGE1", "DeepFloyd/IF-I-M-v1.0")
STAGE2_DEFAULT = os.environ.get("IF_STAGE2", "DeepFloyd/IF-II-M-v1.0")


def load_models(stage1=None, stage2=None, device="cuda", dtype=torch.float16,
                load_text_encoder=True):
    """Load both stages and return them as (s1, s2).
    Set load_text_encoder=False to skip T5 when use saved embeddings.
    """
    stage1 = stage1 or STAGE1_DEFAULT
    stage2 = stage2 or STAGE2_DEFAULT
    common = dict(variant="fp16", dtype=dtype, safety_checker=None, watermarker=None)

    s1_kwargs = {} if load_text_encoder else {"text_encoder": None}
    s1 = DiffusionPipeline.from_pretrained(stage1, **s1_kwargs, **common).to(device)

    # Stage II uses the same T5 as stage I
    s2 = DiffusionPipeline.from_pretrained(stage2, text_encoder=None, **common).to(device)
    return s1, s2


@torch.no_grad()
def encode_prompts(s1, prompts):
    """Turn a list of prompts into T5 embeddings.

    Returns two tensors: one for the prompts, one for the empty prompt.
    """
    if s1.text_encoder is None:
        raise ValueError("s1 was loaded with load_text_encoder=False; use cached embeddings")
    return s1.encode_prompt(list(prompts), do_classifier_free_guidance=True)


def load_embeddings(path, prompts=None, device="cuda"):
    """Read saved embeddings from the file made by cache_embeddings.py.

    Give a list of prompts to get one tensor, in the same order as the list.
    Give no prompts to get everything as a {prompt: embedding} dict.
    """
    embeds = torch.load(path, map_location="cpu")["embeds"]
    if prompts is None:
        return embeds
    missing = [p for p in prompts if p not in embeds]
    if missing:
        raise KeyError(f"not in {path}: {missing}; rerun cache_embeddings.py with --extra")
    return torch.stack([embeds[p] for p in prompts]).to(device)
