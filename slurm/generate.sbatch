#!/bin/bash
#SBATCH --job-name=anagrams
#SBATCH --account=goldeninference
#SBATCH --partition=gpu-h200
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/projects/goldeninference/amelial/455-anagrams/jobs/logs/%x-%j.out

# Generate + score visual anagrams for one setting, on cifar and custom.
#
# Settings are passed as environment variables:
#   SETTING   results folder name prefix (required), e.g. ours, ablate_g3
#   ARGS      extra generate.py flags, e.g. "--guidance 3" or "--reduction alternating"
#   DATASETS  default "cifar custom"
#   BRANCH    run a teammate's branch instead of ~/455-Visual-Anagrams as it is
#             (checked out into $PROJ/worktrees/<branch>, your clone is not touched)
#   QUICK=1   2 pairs x 1 seed into results/<SETTING>_quick_<ds>, for testing code
#
# Examples (run from the login node):
#   sbatch --export=ALL,SETTING=ours slurm/generate.sbatch
#   sbatch --export=ALL,SETTING=ablate_g3,ARGS="--guidance 3" slurm/generate.sbatch
#   sbatch --export=ALL,SETTING=c_test,BRANCH=c-sampler,QUICK=1 --time=00:30:00 --qos=debug slurm/generate.sbatch
#
# Watch: squeue -u $USER ; tail -f $PROJ/jobs/logs/anagrams-<jobid>.out
set -euo pipefail
: "${SETTING:?set SETTING, e.g. sbatch --export=ALL,SETTING=ours ...}"
ARGS=${ARGS:-}
DATASETS=${DATASETS:-cifar custom}

PROJ=/gpfs/projects/goldeninference/amelial/455-anagrams
export HF_HOME=$PROJ/hf_cache HF_HUB_OFFLINE=1
PY=$PROJ/env/bin/python
EMBEDS=$PROJ/embeddings/t5.pt

REPO=~/455-Visual-Anagrams
if [ -n "${BRANCH:-}" ]; then
    git -C $REPO fetch -q origin "$BRANCH"
    WT=$PROJ/worktrees/$BRANCH
    if [ -d "$WT" ]; then
        git -C "$WT" checkout -q --detach "origin/$BRANCH"
    else
        git -C $REPO worktree add -q --detach "$WT" "origin/$BRANCH"
    fi
    REPO=$WT
    export PYTHONPATH=$WT   # import anagrams/ from the branch, not the installed clone
fi
cd $REPO
echo "branch ${BRANCH:-(clone as is)}: $(git log --oneline -1)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

QUICK_ARGS=""
SUFFIX=""
SCORES=$PROJ/results/scores.csv
if [ "${QUICK:-0}" = 1 ]; then
    QUICK_ARGS="--limit-pairs 2 --seeds 0"
    SUFFIX="_quick"
    SCORES=$PROJ/results/scores_quick.csv   # keep test runs out of the real table
fi

for ds in $DATASETS; do
    out=$PROJ/results/${SETTING}${SUFFIX}_$ds
    echo "=== $ds -> $out"
    $PY scripts/generate.py --pairs prompts/$ds.csv --out $out --embeds $EMBEDS $QUICK_ARGS $ARGS
    $PY scripts/evaluate.py $out --pairs prompts/$ds.csv --method ours --scores $SCORES --expect-seeds $([ -n "$SUFFIX" ] && echo 1 || echo 10)
done
echo "all done"
