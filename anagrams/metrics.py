"""CLIP alignment and concealment scores (paper Sec. 4.1, Eq. 8 and 9).

For an illusion x with views v_1..v_N and prompts p_1..p_N:

    S[i][j] = cosine similarity of CLIP_image(v_i(x)) and CLIP_text(p_j)     (Eq. 8)

Alignment   A = min_i S[i][i]. The worse view decides.
Concealment C = (1/N) tr(softmax(S / tau)), tau = CLIP's temperature,
            averaged over both softmax directions                          (Eq. 9)
            C is 1/N at chance (0.5 for two views) and 1 when every view
            picks its own prompt and every prompt picks its own view.

Paper gaps and our choices (state these in the report):
- CLIP model: not named in the paper. Default here: ViT-B/32 with OpenAI
  weights. Absolute scores depend on this, so report it with every table.
- Softmax axes: "both directions" is read as a softmax over prompts for each
  view and a softmax over views for each prompt, then the mean of the traces.
- tau: 1 / exp(logit_scale) of the loaded model (0.01 for OpenAI CLIP).
- Views are applied to the final image (the 256x256 stage II output, or the
  decoded Stable Diffusion image for Tancik), then CLIP's own preprocessing
  resizes it to 224x224.

Views: any object with a forward(x) method (B's views) or any callable, on
tensors (B, 3, H, W) in [-1, 1]. Table 1 only needs identity and vertical flip,
which are defined here so scoring does not wait on the views package.

Check the scorer on an ordinary photo:
    python -m anagrams.metrics cat.jpg --prompts "a photo of a cat" "a photo of a dog"
"""
import argparse

import torch
from PIL import Image


class Identity:
    name = "identity"

    def forward(self, x):
        return x

    def inverse(self, x):
        return x


class VFlip:
    """Upside down by mirroring: the top row becomes the bottom row."""

    name = "vflip"

    def forward(self, x):
        return torch.flip(x, dims=[-2])

    def inverse(self, x):
        return torch.flip(x, dims=[-2])


VIEWS = {"identity": Identity, "vflip": VFlip}


def get_views(names):
    unknown = [n for n in names if n not in VIEWS]
    if unknown:
        raise ValueError(f"unknown views {unknown}, choose from {sorted(VIEWS)}")
    return [VIEWS[n]() for n in names]


def apply_view(view, x):
    forward = getattr(view, "forward", None)
    return forward(x) if callable(forward) else view(x)


def pil_to_tensor(image):
    """PIL image to (1, 3, H, W) float in [-1, 1]."""
    data = torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8)
    data = data.reshape(image.height, image.width, 3).permute(2, 0, 1)
    return data[None].float() / 127.5 - 1


def tensor_to_pil(x):
    array = ((x[0] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def alignment(S):
    if S.shape[0] != S.shape[1]:
        raise ValueError("alignment needs one prompt per view (a square score matrix)")
    return S.diag().min().item()


def concealment(S, tau):
    n = S.shape[0]
    if S.shape[1] != n:
        raise ValueError("concealment needs one prompt per view (a square score matrix)")
    over_prompts = torch.softmax(S / tau, dim=1).trace()
    over_views = torch.softmax(S / tau, dim=0).trace()
    return (0.5 * (over_prompts + over_views) / n).item()


class Scorer:
    """Turns images, views and prompts into score matrices.

    Subclasses provide image_features(list of PIL) and text_features(list of str),
    both returning unit-norm rows, plus `name` and `temperature`.
    """

    name = "base"
    temperature = 0.01

    def image_features(self, images):
        raise NotImplementedError

    def text_features(self, prompts):
        raise NotImplementedError

    @torch.no_grad()
    def score_matrices(self, images, views, prompts_per_image):
        """images: list of PIL images. prompts_per_image: one prompt list per image.

        Returns one matrix per image, rows = views, columns = prompts.
        """
        if len(images) != len(prompts_per_image):
            raise ValueError("need one prompt list per image")
        viewed = [
            tensor_to_pil(apply_view(view, pil_to_tensor(image)))
            for image in images
            for view in views
        ]
        features = self.image_features(viewed).float().cpu()
        features = features.reshape(len(images), len(views), -1)
        return [
            features[i] @ self.text_features(list(prompts)).float().cpu().T
            for i, prompts in enumerate(prompts_per_image)
        ]

    def score_matrix(self, image, views, prompts):
        return self.score_matrices([image], views, [prompts])[0]


class ClipScorer(Scorer):
    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None, batch_size=64):
        import open_clip

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # OpenAI's weights were trained with QuickGELU. open_clip's plain configs use
        # GELU, which silently changes the features unless QuickGELU is forced.
        extra = {"force_quick_gelu": True} if pretrained == "openai" else {}
        model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, **extra
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"{model_name}/{pretrained}"
        self.temperature = 1.0 / self.model.logit_scale.exp().item()
        self.batch_size = batch_size
        self._text_cache = {}

    @torch.no_grad()
    def image_features(self, images):
        chunks = []
        for start in range(0, len(images), self.batch_size):
            batch = torch.stack([self.preprocess(im) for im in images[start:start + self.batch_size]])
            f = self.model.encode_image(batch.to(self.device)).float()
            chunks.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(chunks)

    @torch.no_grad()
    def text_features(self, prompts):
        missing = sorted({p for p in prompts if p not in self._text_cache})
        if missing:
            f = self.model.encode_text(self.tokenizer(missing).to(self.device)).float()
            f = f / f.norm(dim=-1, keepdim=True)
            self._text_cache.update(zip(missing, f.cpu()))
        return torch.stack([self._text_cache[p] for p in prompts])


def main():
    parser = argparse.ArgumentParser(description="Scores one image against views and prompts.")
    parser.add_argument("image")
    parser.add_argument("--prompts", nargs="+", required=True)
    parser.add_argument("--views", nargs="+", default=["identity"])
    parser.add_argument("--model", default="ViT-B-32")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    scorer = ClipScorer(args.model, args.pretrained, args.device)
    S = scorer.score_matrix(Image.open(args.image), get_views(args.views), args.prompts)
    print(f"CLIP {scorer.name}, rows = views, columns = prompts")
    print(" " * 12 + "".join(f"{p[:24]:>26}" for p in args.prompts))
    for name, row in zip(args.views, S.tolist()):
        print(f"{name:>12}" + "".join(f"{v:>26.4f}" for v in row))
    if S.shape[0] == S.shape[1]:
        print(f"alignment   {alignment(S):.4f}")
        print(f"concealment {concealment(S, scorer.temperature):.4f}")


if __name__ == "__main__":
    main()
