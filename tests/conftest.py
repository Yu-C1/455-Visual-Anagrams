"""Shared test helpers: a fake CLIP scorer that needs no download."""
import pytest
import torch
from PIL import Image

from anagrams.metrics import Scorer, pil_to_tensor


class FakeScorer(Scorer):
    """Image feature = brightness of the top half and of the bottom half.

    Text "top" means bright on top, "bottom" means bright at the bottom. So an
    image bright on top matches "top" upright and "bottom" when flipped.
    """

    name = "fake/clip"
    temperature = 0.01
    TEXT = {"top": [1.0, 0.0], "bottom": [0.0, 1.0]}

    def image_features(self, images):
        rows = []
        for image in images:
            gray = (pil_to_tensor(image)[0].mean(dim=0) + 1) / 2
            half = image.height // 2
            rows.append(torch.stack([gray[:half].mean(), gray[half:].mean()]) + 1e-3)
        f = torch.stack(rows)
        return f / f.norm(dim=-1, keepdim=True)

    def text_features(self, prompts):
        f = torch.tensor([self.TEXT.get(p, [1.0, 1.0]) for p in prompts])
        return f / f.norm(dim=-1, keepdim=True)


def bright_on_top(size=32):
    image = Image.new("RGB", (size, size), "black")
    image.paste((255, 255, 255), (0, 0, size, size // 2))
    return image


@pytest.fixture
def fake_scorer():
    return FakeScorer()
