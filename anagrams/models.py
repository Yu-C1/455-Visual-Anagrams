"""Load the two DeepFloyd IF stages once, the same way for everyone.

Usage:
    from anagrams.models import load_models, encode_prompts
    s1, s2 = load_models()
    prompt_embeds, negative_embeds = encode_prompts(s1, ["an oil painting of an old man"])

Parts the sampler uses:
    s1.unet, s1.scheduler    stage I denoiser + noise schedule (64x64)
    s2.unet, s2.scheduler    stage II denoiser + noise schedule (64 -> 256)
    s2.image_noising_scheduler   adds noise to the stage I image before stage II

Model size is chosen by argument or env var (IF_STAGE1 / IF_STAGE2).
The default is M for both stages, which is what the paper used (Appendix A).
"""

import os
import torch
from diffusers import DiffusionPipeline

STAGE1_DEFAULT = os.environ.get("IF_STAGE1", "DeepFloyd/IF-I-M-v1.0")
STAGE2_DEFAULT = os.environ.get("IF_STAGE2", "DeepFloyd/IF-II-M-v1.0")


def load_models(stage1=None, stage2=None, device="cuda", dtype=torch.float16,
                load_text_encoder=True):
    """Return (s1, s2): the stage I and stage II pipelines.

    load_text_encoder=False skips T5 (~11 GB). Use it when prompt embeddings
    come from the cached file instead of s1.encode_prompt.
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
    """Encode a list of prompts with T5.

    Returns (prompt_embeds, negative_embeds), each of shape (len(prompts), 77, 4096).
    negative_embeds is the empty-string embedding used for classifier-free guidance.
    """
    if s1.text_encoder is None:
        raise ValueError("s1 was loaded with load_text_encoder=False; use cached embeddings")
    return s1.encode_prompt(list(prompts), do_classifier_free_guidance=True)


def load_embeddings(path, prompts=None, device="cuda"):
    """Read the file written by scripts/cache_embeddings.py.

    With prompts=None, returns the whole {prompt: (77, 4096) tensor} dict.
    With a list of prompts, returns one stacked tensor of shape (len(prompts), 77, 4096)
    on `device`, in that order. Raises KeyError naming any prompt that is not cached.
    """
    embeds = torch.load(path, map_location="cpu")["embeds"]
    if prompts is None:
        return embeds
    missing = [p for p in prompts if p not in embeds]
    if missing:
        raise KeyError(f"not in {path}: {missing}; rerun cache_embeddings.py with --extra")
    return torch.stack([embeds[p] for p in prompts]).to(device)
