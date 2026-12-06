"""Downloads every model the project uses into the Hugging Face cache, so runs work offline.

Run once on a machine with internet (on Tillicum: the login node), with HF_HOME
pointing at the shared cache:
    HF_HOME=$PROJ/hf_cache python scripts/download.py
    HF_HOME=$PROJ/hf_cache python scripts/download.py --only if clip      # some groups
    python scripts/download.py --dry-run                                  # list, download nothing
    python scripts/download.py --only embeds --embeds-dir $PROJ/embeddings

Groups:
    if      DeepFloyd IF stage I + II (M by default, as in the paper), fp16 weights only.
            Gated: accept the license on both model pages on huggingface.co first, and
            log in once with `hf auth login` (or set HF_TOKEN).
    sd      Stable Diffusion 1.5, only the parts the Tancik baseline loads.
    clip    CLIP ViT-B/32 (OpenAI weights) for the alignment/concealment metrics.
    embeds  t5.pt from the GitHub release (needs the `gh` CLI, logged in, since the repo is private).
            Not in the default set: --only embeds, or --embeds-dir.

Files already in the cache are not downloaded again. The T5 text encoder is the same file
in every IF repo, so after the first IF download it is reused, not fetched again.
"""
import argparse
import os
import shutil
import subprocess

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

from anagrams.models import STAGE1_DEFAULT, STAGE2_DEFAULT
from anagrams.tancik import SD_MODEL

CLIP_REPO = "timm/vit_base_patch32_clip_224.openai"  # what open_clip loads for ViT-B-32 / openai
GITHUB_REPO = "Yu-C1/455-Visual-Anagrams"
RELEASE_TAG = "t5-embeddings-v1"

IF_FILES = ["*.json", "*.txt", "*.model", "*fp16*.safetensors"]  # configs, tokenizer, fp16 weights
SD_FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
]
CLIP_FILES = ["open_clip_model.safetensors", "*.json", "*.txt"]

GROUPS = ["if", "sd", "clip", "embeds"]
DEFAULT_GROUPS = ["if", "sd", "clip"]


def repos_for(groups, stage1, stage2):
    """(repo, file patterns) for every Hugging Face repo in the chosen groups."""
    repos = []
    if "if" in groups:
        repos += [(stage1, IF_FILES), (stage2, IF_FILES)]
    if "sd" in groups:
        repos.append((SD_MODEL, SD_FILES))
    if "clip" in groups:
        repos.append((CLIP_REPO, CLIP_FILES))
    return repos


def download_repo(repo, patterns):
    try:
        path = snapshot_download(repo, allow_patterns=patterns)
    except GatedRepoError:
        raise SystemExit(f"{repo} is gated: accept its license at https://huggingface.co/{repo} "
                         "with the account whose token this machine uses, then rerun.")
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    print(f"ok  {repo}  ({size / 1e9:.1f} GB)  {path}")


def download_embeds(out_dir):
    if shutil.which("gh") is None:
        raise SystemExit("embeds needs the GitHub CLI (gh); or download t5.pt by hand from the "
                         f"repo's Releases page (tag {RELEASE_TAG}).")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(["gh", "release", "download", RELEASE_TAG, "--repo", GITHUB_REPO, "--pattern", "t5.pt",
                    "--dir", out_dir, "--skip-existing"], check=True)
    print(f"ok  t5.pt  -> {os.path.join(out_dir, 't5.pt')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=GROUPS, help=f"groups to get (default: {' '.join(DEFAULT_GROUPS)})")
    parser.add_argument("--stage1", default=STAGE1_DEFAULT, help="IF stage I repo (default: IF_STAGE1 env var, else M)")
    parser.add_argument("--stage2", default=STAGE2_DEFAULT, help="IF stage II repo (default: IF_STAGE2 env var, else M)")
    parser.add_argument("--embeds-dir", help="where to put t5.pt (adds the embeds group)")
    parser.add_argument("--dry-run", action="store_true", help="print what would be downloaded and exit")
    args = parser.parse_args()

    groups = list(args.only or DEFAULT_GROUPS)
    if args.embeds_dir and "embeds" not in groups:
        groups.append("embeds")
    embeds_dir = args.embeds_dir or "."
    repos = repos_for(groups, args.stage1, args.stage2)

    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("HF_HUB_OFFLINE=1 is set; unset it to download")
    print(f"cache: {os.environ.get('HF_HOME', '~/.cache/huggingface (HF_HOME not set)')}")
    for repo, patterns in repos:
        print(f"  {repo}: {' '.join(patterns)}")
    if "embeds" in groups:
        print(f"  {RELEASE_TAG}/t5.pt -> {embeds_dir}")
    if args.dry_run:
        return

    for repo, patterns in repos:
        download_repo(repo, patterns)
    if "embeds" in groups:
        download_embeds(embeds_dir)
    print("done")


if __name__ == "__main__":
    main()
