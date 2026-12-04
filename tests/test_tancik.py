"""Tancik baseline loop with a fake unet and a real DDIM scheduler. No model download."""
import pytest
import torch
from diffusers import DDIMScheduler

from anagrams.metrics import get_views
from anagrams.tancik import sample_alternating

STEPS = 6
SHAPE = (1, 4, 8, 8)


class FakeUnet:
    def __init__(self):
        self.inputs, self.prompts = [], []

    def __call__(self, x, t, encoder_hidden_states, return_dict=False):
        self.inputs.append(x[0:1].clone())
        self.prompts.append(encoder_hidden_states[1].mean().item())
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        return (0.1 * x + bias,)


class RecordingScheduler(DDIMScheduler):
    """Remembers the latent each step starts from."""

    def step(self, model_output, timestep, sample, **kwargs):
        self.samples.append(sample.clone())
        return super().step(model_output, timestep, sample, **kwargs)


def run(views, values=(1.0, 2.0)):
    unet, scheduler = FakeUnet(), RecordingScheduler()
    scheduler.samples = []
    cond = [torch.full((1, 77, 8), v) for v in values[: len(views)]]
    out = sample_alternating(unet, scheduler, views, cond, torch.zeros(1, 77, 8), num_steps=STEPS,
                             generator=torch.Generator().manual_seed(0), device="cpu", latent_shape=SHAPE)
    return out, unet, scheduler


def test_views_and_prompts_alternate_every_step():
    out, unet, scheduler = run(get_views(["identity", "vflip"]))
    assert out.shape == SHAPE
    assert unet.prompts == [1.0, 2.0] * (STEPS // 2)
    for i, (seen, latent) in enumerate(zip(unet.inputs, scheduler.samples)):
        expected = latent if i % 2 == 0 else torch.flip(latent, dims=[2])
        assert torch.equal(seen, expected), f"step {i} got the wrong view of the latent"


def test_one_call_per_step_and_seeded():
    a, unet, _ = run(get_views(["identity", "vflip"]))
    b, _, _ = run(get_views(["identity", "vflip"]))
    assert len(unet.inputs) == STEPS
    assert torch.equal(a, b)


def test_needs_one_prompt_per_view():
    with pytest.raises(ValueError):
        sample_alternating(FakeUnet(), DDIMScheduler(), get_views(["identity", "vflip"]),
                           [torch.zeros(1, 77, 8)], torch.zeros(1, 77, 8), device="cpu")
