"""Two views that are NOT orthogonal, on purpose, for the failure cases (Fig. 9).

scale15: noise std becomes 1.5 instead of 1
rot45: bilinear interpolation blurs the noise (std goes down, neighbors get
correlated) and the corners get cut off
"""
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class Scale15:
    name = "scale15"

    def forward(self, x):
        return x * 1.5

    def inverse(self, x):
        return x / 1.5

    def inverse_variance(self, v):
        return v / 1.5


class Rot45:
    name = "rot45"

    def forward(self, x):
        return TF.rotate(x, 45, interpolation=InterpolationMode.BILINEAR)

    def inverse(self, x):
        return TF.rotate(x, -45, interpolation=InterpolationMode.BILINEAR)

    def inverse_variance(self, v):
        return self.inverse(v)
