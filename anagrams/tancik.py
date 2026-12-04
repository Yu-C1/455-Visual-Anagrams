"""Tancik baseline: Stable Diffusion sampling that alternates views (paper Sec. 2, Eq. 7).

What the paper states: Tancik "creates rotation illusions by sampling from a
latent diffusion model while alternating noise estimates between different
views and prompts", it is used on vertical flips in Table 1, and its reduction
is Eq. 7 (one view per step, cycling). Nothing else is stated: no Stable
Diffusion version, steps, guidance, scheduler or resolution.

Our choices (state these in the report):
- Stable Diffusion v1.5, 512x512 images (64x64x4 latents).
- DDIM, 50 steps, classifier-free guidance 7.5 (Stable Diffusion's usual defaults).
- Step i uses view i mod N with that view's prompt. The view is applied to the
  latent, not the image, since this is a latent model.
- For scoring, the final latent is decoded once into one image and that image
  is flipped (team plan). Views are never decoded separately.

diffusers is used to load the models and for scheduler.step only. The loop is ours.
"""
import torch

from anagrams.metrics import apply_view

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE = 7.5


def invert_view(view, x):
    return view.inverse(x)


def load_sd(model=SD_MODEL, device="cuda", dtype=torch.float16):
    """Returns (unet, vae, tokenizer, text_encoder, scheduler)."""
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=dtype).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", torch_dtype=dtype).to(device)
    scheduler = DDIMScheduler.from_pretrained(model, subfolder="scheduler")
    return unet, vae, tokenizer, text_encoder, scheduler


@torch.no_grad()
def encode_text(tokenizer, text_encoder, prompts, device="cuda"):
    """Returns one (1, 77, 768) embedding per prompt, in the given order."""
    ids = tokenizer(
        list(prompts), padding="max_length", max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    ).input_ids.to(device)
    return list(text_encoder(ids)[0].split(1))


@torch.no_grad()
def sample_alternating(unet, scheduler, views, cond_embeds, uncond_embed,
                       num_steps=DEFAULT_STEPS, guidance_scale=DEFAULT_GUIDANCE,
                       generator=None, device="cuda", latent_shape=(1, 4, 64, 64)):
    """Returns the final latent. Step i uses views[i % N] and cond_embeds[i % N].

    views: objects with forward(x) and inverse(x). generator: CPU torch.Generator,
    so a seed gives the same starting noise on any machine.
    """
    if len(views) != len(cond_embeds):
        raise ValueError("need one prompt embedding per view")
    dtype = cond_embeds[0].dtype
    scheduler.set_timesteps(num_steps, device=device)
    latents = torch.randn(latent_shape, generator=generator, dtype=dtype).to(device)
    latents = latents * scheduler.init_noise_sigma

    for i, t in enumerate(scheduler.timesteps):
        k = i % len(views)
        z = apply_view(views[k], latents)
        model_input = scheduler.scale_model_input(torch.cat([z, z]), t)
        out = unet(
            model_input, t,
            encoder_hidden_states=torch.cat([uncond_embed, cond_embeds[k]]),
            return_dict=False,
        )[0]
        eps_uncond, eps_cond = out.chunk(2)
        eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        latents = scheduler.step(invert_view(views[k], eps), t, latents, return_dict=False)[0]
    return latents


@torch.no_grad()
def decode(vae, latents):
    """Latent to image (1, 3, 512, 512) in [-1, 1]."""
    image = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
    return image.float().clamp(-1, 1)
