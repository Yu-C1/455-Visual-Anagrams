import torch
import torch.nn.functional as F

from anagrams.views import get_view


def load_views(views):
    return [get_view(v) if isinstance(v, str) else v for v in views]


def switch_weights(early, frac, late=None):
    if late is None:
        late = [1 / len(early)] * len(early)

    def schedule(progress):
        return early if progress < frac else late

    return schedule


def cfg_noise(unet, x, t, cond, uncond, guidance, noise_level=None):
    kwargs = {}
    if noise_level is not None:
        kwargs["class_labels"] = torch.cat([noise_level, noise_level])

    out = unet(
        torch.cat([x, x]).to(unet.dtype),
        t,
        encoder_hidden_states=torch.cat([uncond, cond]).to(unet.dtype),
        return_dict=False,
        **kwargs,
    )[0].float()

    out_u, out_c = out.chunk(2)
    eps = out_u[:, :3] + guidance * (out_c[:, :3] - out_u[:, :3])
    var = out_c[:, 3:]
    return eps, var


@torch.no_grad()
def sample(unet, scheduler, views, conds, unconds, x_T, num_steps=50, guidance=7.0,
           reduction="mean", weights=None, generator=None, cond_image=None, noise_level=None):
    views = load_views(views)
    n = len(views)
    if weights is None:
        weights = [1 / n] * n
    schedule = weights if callable(weights) else (lambda progress: weights)
    assert len(conds) == n and len(unconds) == n and len(schedule(0)) == n
    assert abs(sum(schedule(0)) - 1) < 1e-6
    assert reduction in ("mean", "alternate")

    scheduler.set_timesteps(num_steps, device=x_T.device)
    x = x_T

    for step, t in enumerate(scheduler.timesteps):
        current = schedule(step / num_steps)
        if reduction == "mean":
            active = [(i, current[i]) for i in range(n)]
        else:
            active = [(step % n, 1.0)]

        eps = 0
        var = 0
        for i, w in active:
            view = views[i]
            x_view = view.forward(x)
            if cond_image is not None:
                x_view = torch.cat([x_view, view.forward(cond_image)], dim=1)

            eps_i, var_i = cfg_noise(unet, x_view, t, conds[i], unconds[i], guidance, noise_level)

            inverse_var = getattr(view, "inverse_variance", view.inverse)
            eps = eps + w * view.inverse(eps_i)
            var = var + w * inverse_var(var_i)

        model_out = torch.cat([eps, var], dim=1)
        x = scheduler.step(model_out, t, x, generator=generator).prev_sample

    return x


@torch.no_grad()
def generate_illusion(stage1, stage2, views, conds, unconds, seed, steps1=50, steps2=50,
                      guidance1=7.0, guidance2=4.0, reduction="mean", weights=None,
                      noise_level=250, device="cuda"):
    views = load_views(views)
    g = torch.Generator("cpu").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g).to(device)

    unet1, sched1 = stage1
    img64 = sample(unet1, sched1, views, conds, unconds, randn(1, 3, 64, 64),
                   num_steps=steps1, guidance=guidance1, reduction=reduction,
                   weights=weights, generator=g)
    img64 = img64.clamp(-1, 1)

    unet2, sched2, noising_sched = stage2
    level = torch.tensor([noise_level], device=device)
    up = F.interpolate(img64, size=256, mode="bilinear", align_corners=True)
    up = noising_sched.add_noise(up, randn(1, 3, 256, 256), level)

    img256 = sample(unet2, sched2, views, conds, unconds, randn(1, 3, 256, 256),
                    num_steps=steps2, guidance=guidance2, reduction=reduction,
                    weights=weights, generator=g, cond_image=up, noise_level=level)
    img256 = img256.clamp(-1, 1)

    return img64, img256
