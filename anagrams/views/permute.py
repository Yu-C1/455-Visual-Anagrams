"""Base class for views that just move pixels around (flips, rotations, shuffles, jigsaw).

perm is a list of length H*W: new pixel i takes the value of old pixel perm[i].
To undo it we use torch.argsort(perm).
"""
import torch


class PermuteView:
    name = "permute"

    def __init__(self):
        # perms for each image size, so we only build them once
        self.cache = {}

    def make_perm(self, size):
        # each view writes this, returns a LongTensor of length size*size
        raise NotImplementedError

    def get_perm(self, size, device):
        key = (size, str(device))
        if key not in self.cache:
            perm = self.make_perm(size)
            inv = torch.argsort(perm)
            self.cache[key] = (perm.to(device), inv.to(device))
        return self.cache[key]

    def forward(self, x):
        B, C, H, W = x.shape
        perm, inv = self.get_perm(H, x.device)
        return x.reshape(B, C, H * W)[:, :, perm].reshape(B, C, H, W)

    def inverse(self, x):
        B, C, H, W = x.shape
        perm, inv = self.get_perm(H, x.device)
        return x.reshape(B, C, H * W)[:, :, inv].reshape(B, C, H, W)

    def inverse_variance(self, v):
        # IF also predicts a variance, it should move the same way as the noise
        return self.inverse(v)


def index_grid(size):
    # grid[i, j] = i * size + j
    return torch.arange(size * size).reshape(size, size)
