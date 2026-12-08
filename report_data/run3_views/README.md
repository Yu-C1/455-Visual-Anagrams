# Run 3: view showcase (3 prompt pairs per view, plus 3 and 4 views)

Made with `scripts/run_illusion.py` (c-sampler branch, commit 5040a99) on Tillicum (1 H200).
Settings for every folder: IF-I-M / IF-II-M, 50 + 50 steps, guidance 7 (stage I) / 4 (stage II),
mean reduction unless noted, no negative prompt, seeds 0-7.

Each `seed<k>_256.png` is one illusion shown under every view, left to right
(first panel = identity, the next ones = the other views applied to the same image).
These images are not CLIP-scored; they are examples for the figures (paper Fig. 1/6/12, Fig. 11).

The prompts and settings were read back from the `seed0.pt` files saved next to the images
in `$PROJ/c_sampler/455-Visual-Anagrams/results/run3_views/` on Tillicum.

## Two views

| folder | views | prompt for identity | prompt for the second view |
|---|---|---|---|
| vflip | identity, vflip | a lithograph of waterfalls | a lithograph of a deer |
| vflip_b | identity, vflip | an oil painting of a sailing ship | an oil painting of a mountain lake |
| vflip_c | identity, vflip | a watercolor of a fox | a watercolor of a bouquet of flowers |
| rot90 | identity, rot90 | an oil painting of a snowy mountain village | an oil painting of a horse |
| rot90_b | identity, rot90 | a lithograph of a waterfall | a lithograph of an old woman |
| rot90_c | identity, rot90 | an ink drawing of a penguin | an ink drawing of a giraffe |
| rot180 | identity, rot180 | a watercolor of a teddy bear | a watercolor of a rabbit |
| rot180_b | identity, rot180 | an oil painting of a rabbit | an oil painting of a duck |
| rot180_c | identity, rot180 | a lithograph of a castle | a lithograph of an owl |
| negate | identity, negate | a pencil sketch of a cat | a pencil sketch of a dog |
| negate_b | identity, negate | an ink drawing of a snowman | an ink drawing of an owl |
| negate_c | identity, negate | a charcoal drawing of a lighthouse | a charcoal drawing of a wolf |
| patch_shuffle | identity, patch_shuffle | a pixel art of a duck | a pixel art of a rabbit |
| patch_shuffle_b | identity, patch_shuffle | a pixel art of a house | a pixel art of a tree |
| patch_shuffle_c | identity, patch_shuffle | a pixel art of a cat | a pixel art of a car |
| jigsaw | identity, jigsaw | an oil painting of a puppy | an oil painting of a cat |
| jigsaw_b | identity, jigsaw | an oil painting of a teddy bear | an oil painting of a bowl of fruit |
| jigsaw_c | identity, jigsaw | a watercolor of a panda | a watercolor of a red barn |

## Three and four views

| folder | views | prompts (in view order) | reduction |
|---|---|---|---|
| three_views | identity, rot90, rot180 | an ink drawing of a bird / a fish / a rabbit | mean |
| three_views_b | identity, rot90, rot180 | an oil painting of a cat / a horse / a teapot | mean |
| four_views_mean | identity, rot90, rot180, rot270 | an ink drawing of a bird / a fish / a rabbit / a giraffe | mean |
| four_views_mean_b | identity, rot90, rot180, rot270 | an oil painting of a cat / a horse / a teapot / a tree | mean |
| four_views_alternate | identity, rot90, rot180, rot270 | an ink drawing of a bird / a fish / a rabbit / a giraffe | alternate |
| four_views_alternate_b | identity, rot90, rot180, rot270 | an oil painting of a cat / a horse / a teapot / a tree | alternate |

The `four_views_mean*` and `four_views_alternate*` folders use the same prompts and seeds,
so they can be compared side by side for Fig. 11 (mean vs. alternating reduction).
