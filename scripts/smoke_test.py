"""Generate one normal (non-illusion) image to check the setup, and time it.

Run on a GPU node:
    python scripts/smoke_test.py
    IF_STAGE1=DeepFloyd/IF-I-XL-v1.0 IF_STAGE2=DeepFloyd/IF-II-L-v1.0 python scripts/smoke_test.py

Saves <RESULTS_DIR>/smoke_<stage1 name>.png and prints the numbers for the
environment notes: versions, load time, seconds per image, peak GPU memory.
"""

import os
import platform
import time

import diffusers
import torch
import transformers

from anagrams.models import encode_prompts, load_models

PROMPT = "an oil painting of a dog"
SEED = 0


def main():
    results_dir = os.environ.get("RESULTS_DIR") or os.path.join(os.environ.get("PROJ", "."), "results")
    os.makedirs(results_dir, exist_ok=True)

    t0 = time.time()
    s1, s2 = load_models()
    load_s = time.time() - t0

    pe, ne = encode_prompts(s1, [PROMPT])

    torch.cuda.synchronize()
    t0 = time.time()
    img64 = s1(prompt_embeds=pe, negative_prompt_embeds=ne, output_type="pt",
               generator=torch.manual_seed(SEED)).images
    torch.cuda.synchronize()
    stage1_s = time.time() - t0

    t0 = time.time()
    img256 = s2(image=img64, prompt_embeds=pe, negative_prompt_embeds=ne, output_type="pil",
                generator=torch.manual_seed(SEED)).images[0]
    torch.cuda.synchronize()
    stage2_s = time.time() - t0

    name = s1.config._name_or_path.split("/")[-1]
    out = os.path.join(results_dir, f"smoke_{name}.png")
    img256.save(out)

    print(f"saved           {out}")
    print(f"models          {s1.config._name_or_path} + {s2.config._name_or_path}")
    print(f"python          {platform.python_version()}")
    print(f"torch           {torch.__version__} (cuda {torch.version.cuda})")
    print(f"diffusers       {diffusers.__version__}")
    print(f"transformers    {transformers.__version__}")
    print(f"gpu             {torch.cuda.get_device_name()}")
    print(f"load time       {load_s:.1f} s")
    print(f"stage I         {stage1_s:.1f} s  (one image, default steps)")
    print(f"stage II        {stage2_s:.1f} s")
    print(f"peak gpu memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
