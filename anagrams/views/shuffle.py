import torch

from .permute import PermuteView, index_grid


class PatchShuffle(PermuteView):
    """Cut the image into n x n squares and shuffle them.

    The order of the squares only depends on the seed, so 64x64 and 256x256
    get the same shuffle.
    """
    name = "patch_shuffle"

    def __init__(self, n=4, seed=0):
        super().__init__()
        self.n = n
        g = torch.Generator().manual_seed(seed)
        self.patch_perm = torch.randperm(n * n, generator=g)

    def make_perm(self, size):
        n = self.n
        p = size // n  # patch size
        grid = index_grid(size)

        new_grid = torch.zeros_like(grid)
        for i in range(n * n):
            old = self.patch_perm[i].item()  # new patch i <- old patch old
            r, c = i // n, i % n
            old_r, old_c = old // n, old % n
            new_grid[r * p:(r + 1) * p, c * p:(c + 1) * p] = grid[old_r * p:(old_r + 1) * p, old_c * p:(old_c + 1) * p]
        return new_grid.flatten()
