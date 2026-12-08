#!/bin/bash
#SBATCH --job-name=b-failure
#SBATCH --account=goldeninference
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/projects/goldeninference/amelial/455-anagrams/jobs/logs/%x-%j.out

# Part B failure cases (paper Fig. 9): the same prompt pairs and seeds with
# a valid view (vflip) and the two invalid views (scale15, rot45).
#
# Run from the repo folder on the login node:
#   sbatch slurm/b_failure_cases.sbatch
# Results: $PROJ/results/b_failure/<pair>_<view>/seed<k>_256.png
set -euo pipefail

PROJ=/gpfs/projects/goldeninference/amelial/455-anagrams
export HF_HOME=$PROJ/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH=$PWD   # use the anagrams/ code in this folder
PY=$PROJ/env/bin/python
OUT=$PROJ/results/b_failure

echo "code: $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for view in vflip scale15 rot45; do
    $PY scripts/run_illusion.py --views identity $view --seeds 0 1 2 3 \
        --prompts "an oil painting of people at a campfire" "an oil painting of an old man" \
        --out $OUT/campfire_oldman_$view

    $PY scripts/run_illusion.py --views identity $view --seeds 0 1 2 3 \
        --prompts "a painting of a cat" "a painting of a dog" \
        --out $OUT/cat_dog_$view
done
echo "all done"
