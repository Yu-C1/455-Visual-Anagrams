"""Make example figures for each view (original vs transformed).

Run from the repo root:
    python figures/make_view_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from anagrams.views import INVALID_VIEWS, VIEWS, get_view
from anagrams.views.jigsaw import make_piece_map_size

SIZE = 256


def make_test_image():
    # colorful gradient with some shapes and a letter so you can see flips/rotations
    img = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    xs = np.linspace(0, 1, SIZE)
    img[:, :, 0] = (255 * xs).reshape(1, -1)
    img[:, :, 1] = (255 * xs).reshape(-1, 1)
    img[:, :, 2] = 160
    img = Image.fromarray(img)

    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 20, 100, 100], fill=(250, 220, 40), outline="black", width=3)
    draw.rectangle([150, 30, 230, 90], fill=(30, 60, 200), outline="white", width=3)
    draw.polygon([(40, 230), (110, 140), (130, 235)], fill=(220, 30, 60))
    for i in range(0, SIZE, 32):
        draw.line([(i, 0), (i, SIZE)], fill="white")
        draw.line([(0, i), (SIZE, i)], fill="white")
    draw.text((150, 110), "R", fill="black", font=ImageFont.load_default(size=120))

    # to a [1, 3, H, W] tensor in [-1, 1]
    x = torch.tensor(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1
    return x.unsqueeze(0)


def to_numpy(x):
    # [1, 3, H, W] in [-1, 1] -> [H, W, 3] in [0, 1] for plt.imshow
    return ((x[0].permute(1, 2, 0) + 1) / 2).clamp(0, 1).numpy()


def main():
    x = make_test_image()
    names = list(VIEWS.keys()) + list(INVALID_VIEWS.keys())

    # one figure per view: original / transformed / undone
    for name in names:
        view = get_view(name)
        y = view.forward(x)
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.3))
        axes[0].imshow(to_numpy(x))
        axes[0].set_title("original")
        axes[1].imshow(to_numpy(y))
        axes[1].set_title(name)
        axes[2].imshow(to_numpy(view.inverse(y)))
        axes[2].set_title("inverse(forward(x))")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"figures/view_{name}.png", dpi=100)
        plt.close()
        print("saved", f"figures/view_{name}.png")

    # all views in one grid
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8))
    axes = axes.flatten()
    axes[0].imshow(to_numpy(x))
    axes[0].set_title("original")
    for i, name in enumerate(names):
        axes[i + 1].imshow(to_numpy(get_view(name).forward(x)))
        axes[i + 1].set_title(name)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("figures/all_views.png", dpi=100)
    plt.close()
    print("saved figures/all_views.png")

    # jigsaw with the piece outlines drawn on top, to check the pieces line up
    pieces = make_piece_map_size(SIZE)
    jigsaw = get_view("jigsaw")
    colors = torch.rand(16, 3, generator=torch.Generator().manual_seed(3)) * 1.6 - 0.8
    piece_img = colors[torch.tensor(pieces)].permute(2, 0, 1).unsqueeze(0)

    images = [x, jigsaw.forward(x), piece_img, jigsaw.forward(piece_img)]
    titles = ["original", "jigsaw", "pieces", "pieces after jigsaw"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(to_numpy(img))
        ax.contour(pieces, levels=np.arange(16) + 0.5, colors="black", linewidths=0.8)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("figures/view_jigsaw_pieces.png", dpi=100)
    plt.close()
    print("saved figures/view_jigsaw_pieces.png")


if __name__ == "__main__":
    main()
