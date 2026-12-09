import torch
from diffusers import DDPMScheduler

from anagrams.sampler import sample, switch_weights


class FakeUNet(torch.nn.Module):
    dtype = torch.float32

    def forward(self, x, t, encoder_hidden_states, class_labels=None, return_dict=False):
        bias = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        ramp = torch.linspace(-1, 1, x.shape[-2]).view(1, 1, -1, 1)
        eps = 0.3 * x[:, :3] + 0.1 * bias * ramp
        return (torch.cat([eps, torch.zeros_like(eps)], dim=1),)


def run(weights, steps=10):
    conds = [torch.full((1, 77, 8), 1.0), torch.full((1, 77, 8), 3.0)]
    unconds = [torch.zeros(1, 77, 8), torch.zeros(1, 77, 8)]
    x_T = torch.randn(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(1)
    sched = DDPMScheduler(variance_type="learned_range")
    return sample(FakeUNet(), sched, ["identity", "vflip"], conds, unconds, x_T,
                  num_steps=steps, weights=weights, generator=g)


def test_schedule_values():
    s = switch_weights([0.3, 0.7], 0.5)
    assert s(0) == [0.3, 0.7]
    assert s(0.49) == [0.3, 0.7]
    assert s(0.5) == [0.5, 0.5]
    assert s(0.98) == [0.5, 0.5]


def test_frac_one_equals_fixed_weights():
    assert torch.equal(run(switch_weights([0.3, 0.7], 1.0)), run([0.3, 0.7]))


def test_frac_zero_equals_equal_weights():
    assert torch.equal(run(switch_weights([0.3, 0.7], 0.0)), run(None))


def test_constant_function_equals_list():
    assert torch.equal(run(lambda progress: [0.4, 0.6]), run([0.4, 0.6]))


def test_half_schedule_differs_from_both_ends():
    half = run(switch_weights([0.3, 0.7], 0.5))
    assert not torch.allclose(half, run([0.3, 0.7]))
    assert not torch.allclose(half, run(None))


def test_late_schedule_values():
    s = switch_weights([0.5, 0.5], 0.5, late=[0.3, 0.7])
    assert s(0) == [0.5, 0.5]
    assert s(0.49) == [0.5, 0.5]
    assert s(0.5) == [0.3, 0.7]


def test_late_from_start_equals_fixed_weights():
    assert torch.equal(run(switch_weights([0.5, 0.5], 0.0, late=[0.3, 0.7])), run([0.3, 0.7]))


def test_late_half_differs_from_early_half():
    early = run(switch_weights([0.3, 0.7], 0.5))
    late = run(switch_weights([0.5, 0.5], 0.5, late=[0.3, 0.7]))
    assert not torch.allclose(early, late)
