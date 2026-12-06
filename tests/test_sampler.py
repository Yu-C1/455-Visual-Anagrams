import torch
from diffusers import DDPMScheduler

from anagrams.sampler import generate_illusion, sample


class Negate:
    def forward(self, x): return -x
    def inverse(self, x): return -x
    def inverse_variance(self, v): return v


class FakeUNet(torch.nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x, t, encoder_hidden_states, class_labels=None, return_dict=False):
        self.calls += 1
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        eps = 0.3 * x[:, :3] + 0.1 * bias
        return (torch.cat([eps, torch.full_like(eps, 0.25)], dim=1),)


def sched(): return DDPMScheduler(variance_type="learned_range")
def emb(v, B=1): return torch.full((B, 4, 8), float(v))
def gen(seed=0): return torch.Generator().manual_seed(seed)


def plain_cfg_loop(unet, scheduler, cond, uncond, x_T, steps, g, generator):
    scheduler.set_timesteps(steps)
    x = x_T.clone()
    for t in scheduler.timesteps:
        out = unet(torch.cat([x, x]), t, torch.cat([uncond, cond]))[0]
        u, c = out.chunk(2)
        eps = u[:, :3] + g * (c[:, :3] - u[:, :3])
        x = scheduler.step(torch.cat([eps, c[:, 3:]], 1), t, x, generator=generator).prev_sample
    return x


def test_one_identity_view_is_plain_cfg():
    x_T = torch.randn(1, 3, 16, 16)
    ours = sample(FakeUNet(), sched(), ["identity"], [emb(1)], [emb(0)], x_T, num_steps=10, generator=gen())
    ref = plain_cfg_loop(FakeUNet(), sched(), emb(1), emb(0), x_T, 10, 7.0, gen())
    assert torch.allclose(ours, ref, atol=1e-6)


def test_views_cancel_for_an_equivariant_model():
    x_T = torch.randn(1, 3, 16, 16)
    one = sample(FakeUNet(), sched(), ["identity"], [emb(1)], [emb(0)], x_T, num_steps=8, generator=gen())
    two = sample(FakeUNet(), sched(), ["identity", "vflip"], [emb(1)] * 2, [emb(0)] * 2, x_T,
                 num_steps=8, generator=gen())
    assert torch.allclose(one, two, atol=1e-5)


def test_alternate_uses_one_view_per_step():
    args = (["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, torch.randn(1, 3, 16, 16))
    a, m = FakeUNet(), FakeUNet()
    sample(a, sched(), *args, num_steps=6, reduction="alternate", generator=gen())
    sample(m, sched(), *args, num_steps=6, reduction="mean", generator=gen())
    assert (a.calls, m.calls) == (6, 12)


def test_equal_weights_is_the_mean():
    args = (["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, torch.randn(1, 3, 16, 16))
    mean = sample(FakeUNet(), sched(), *args, num_steps=6, generator=gen())
    half = sample(FakeUNet(), sched(), *args, num_steps=6, weights=[0.5, 0.5], generator=gen())
    assert torch.allclose(mean, half, atol=1e-6)


def test_weight_one_on_a_view_ignores_the_other():
    x_T = torch.randn(1, 3, 16, 16)
    both = sample(FakeUNet(), sched(), ["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, x_T,
                  num_steps=6, weights=[1.0, 0.0], generator=gen())
    only = sample(FakeUNet(), sched(), ["identity"], [emb(1)], [emb(0)], x_T, num_steps=6, generator=gen())
    assert torch.allclose(both, only, atol=1e-6)


def test_weights_change_the_result():
    args = (["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, torch.randn(1, 3, 16, 16))
    a = sample(FakeUNet(), sched(), *args, num_steps=6, weights=[0.3, 0.7], generator=gen())
    b = sample(FakeUNet(), sched(), *args, num_steps=6, weights=[0.7, 0.3], generator=gen())
    assert not torch.allclose(a, b, atol=1e-3)


def test_negate_view_keeps_variance_positive():
    x = sample(FakeUNet(), sched(), ["identity", Negate()], [emb(1), emb(2)], [emb(0)] * 2,
               torch.randn(1, 3, 16, 16), num_steps=6, generator=gen())
    assert torch.isfinite(x).all()


def test_batch_entries_are_independent():
    x_T = torch.randn(2, 3, 16, 16)
    both = sample(FakeUNet(), sched(), ["identity", "vflip"], [emb(1, 2), emb(2, 2)], [emb(0, 2)] * 2, x_T,
                  num_steps=5, generator=[gen(0), gen(1)])
    second = sample(FakeUNet(), sched(), ["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, x_T[1:],
                    num_steps=5, generator=[gen(1)])
    assert torch.allclose(both[1:], second, atol=1e-6)


def test_two_stages_give_64_then_256():
    img64, img256 = generate_illusion((FakeUNet(), sched()), (FakeUNet(), sched(), DDPMScheduler()),
                                      ["identity", "vflip"], [emb(1), emb(2)], [emb(0)] * 2, seed=0,
                                      steps1=3, steps2=3, device="cpu")
    assert img64.shape == (1, 3, 64, 64) and img256.shape == (1, 3, 256, 256)
    assert torch.isfinite(img256).all() and img256.abs().max() <= 1
