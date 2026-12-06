"""4x4 jigsaw view.

The 16 cells (row, col) are labeled like this:

    c e f c
    f i i e
    e i i f
    c f e c

c = corner, e/f = edge, i = center. Every piece has round tabs/holes on its
sides. The tabs are placed so the whole layout looks the same after a 90 degree
rotation, which means:
  - the 4 corners are the same shape (just rotated)
  - the 4 centers are the same shape
  - all 8 edges are the same shape (f is e moved over by one cell)
So a piece can go to any slot of its own type if we rotate it (and for e <-> f
also shift it by one cell). Then it fits exactly and the result is still a
permutation of the pixels.

The piece map is made at 64x64. For 256x256 every pixel just becomes a 4x4
block, so the 256 jigsaw is the same puzzle as the 64 one.
"""
import numpy as np
import torch

from .permute import PermuteView

# slots of each type, in rotation order: slot k+1 is slot k rotated 90 degrees
CORNERS = [(0, 0), (3, 0), (3, 3), (0, 3)]
CENTERS = [(1, 1), (2, 1), (2, 2), (1, 2)]
E_EDGES = [(0, 1), (2, 0), (3, 2), (1, 3)]
F_EDGES = [(0, 2), (1, 0), (3, 1), (2, 3)]

# one tab for each kind of cut, (giver, receiver): giver's tab sticks into the receiver.
# the other 18 tabs are these rotated by 90, 180, 270 degrees
TABS = [
    ((0, 0), (0, 1)),  # corner -> e
    ((0, 1), (0, 2)),  # e -> f
    ((0, 2), (0, 3)),  # f -> corner
    ((0, 1), (1, 1)),  # e -> center
    ((0, 2), (1, 2)),  # f -> center
    ((1, 1), (1, 2)),  # center -> center
]


def rotate_cell(cell):
    # rotating the 4x4 grid by 90 degrees moves cell (r, c) to (3 - c, r)
    r, c = cell
    return (3 - c, r)


def rotate_pixel(i, j, size):
    # same rotation for a pixel in a size x size image
    return size - 1 - j, i


def unrotate_pixel(i, j, size):
    return j, size - 1 - i


def make_piece_map():
    """64x64 array, each pixel = cell number (r * 4 + c) of the piece it belongs to."""
    rows = np.arange(64).reshape(-1, 1)
    cols = np.arange(64).reshape(1, -1)
    pieces = (rows // 16) * 4 + (cols // 16)

    for giver, receiver in TABS:
        for k in range(4):
            # center of the tab: middle of the cut, pushed 3 pixels into the receiver
            gi, gj = giver[0] * 16 + 7.5, giver[1] * 16 + 7.5
            ri, rj = receiver[0] * 16 + 7.5, receiver[1] * 16 + 7.5
            ti = (gi + ri) / 2 + 3 * (ri - gi) / 16
            tj = (gj + rj) / 2 + 3 * (rj - gj) / 16
            in_tab = (rows - ti) ** 2 + (cols - tj) ** 2 < 4 ** 2
            pieces[in_tab] = giver[0] * 4 + giver[1]

            giver = rotate_cell(giver)
            receiver = rotate_cell(receiver)
    return pieces


def make_piece_map_size(size):
    scale = size // 64
    return np.kron(make_piece_map(), np.ones((scale, scale), dtype=int))


class Jigsaw(PermuteView):
    name = "jigsaw"

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        # where each slot's piece goes. edges are one group of 8 (e and f mixed)
        self.dest = {}
        for group in [CORNERS, CENTERS, E_EDGES + F_EDGES]:
            # keep shuffling until every piece actually moves
            while True:
                p = torch.randperm(len(group), generator=g).tolist()
                if all(p[i] != i for i in range(len(group))):
                    break
            for i in range(len(group)):
                self.dest[group[i]] = group[p[i]]

        # for each slot: how many times it is rotated from the base slot, and is it an f edge
        self.slot_info = {}
        for group in [CORNERS, CENTERS, E_EDGES]:
            for k in range(4):
                self.slot_info[group[k]] = (k, False)
        for k in range(4):
            self.slot_info[F_EDGES[k]] = (k, True)

    def make_perm(self, size):
        pieces = make_piece_map_size(size)
        shift = 16 * (size // 64)  # one cell, to move between e and f slots
        new_index = np.zeros(size * size, dtype=np.int64)  # where each old pixel goes

        for i in range(size):
            for j in range(size):
                p = pieces[i, j]
                cell = (p // 4, p % 4)
                new_cell = self.dest[cell]
                k, is_f = self.slot_info[cell]
                new_k, new_is_f = self.slot_info[new_cell]

                # move the pixel back to the base slot (top left corner / (0,1) edge / (1,1) center)
                a, b = i, j
                for _ in range(k):
                    a, b = unrotate_pixel(a, b, size)
                if is_f:
                    b -= shift

                # then out to the new slot
                if new_is_f:
                    b += shift
                for _ in range(new_k):
                    a, b = rotate_pixel(a, b, size)

                new_index[i * size + j] = a * size + b

        # perm is "new position <- old position", so invert new_index
        perm = np.zeros(size * size, dtype=np.int64)
        perm[new_index] = np.arange(size * size)
        return torch.from_numpy(perm)
