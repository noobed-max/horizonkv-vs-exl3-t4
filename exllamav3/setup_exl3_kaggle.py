#!/usr/bin/env python3
"""Setup ExLlamaV3 on Kaggle 2x Tesla T4 (sm_75, torch 2.11+cu130) and discover EXL3/DFlash2 models."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi


def run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> int:
    print(f"$ {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")
    return p.returncode


def main():
    api = HfApi()
    for q in ["Qwen4-35B-A3B", "Qwen3.8-27B-DFlash", "Qwen3.6-35B-A3B", "Qwen3.8-27B"]:
        ms = list(api.list_models(search=q, limit=12, sort="likes"))
        print(f"\n=== HF Search: {q} ===", flush=True)
        for m in ms:
            if any(k in m.id.lower() for k in ["exl3", "dflash", "mtp"]):
                print(f"  {m.id:55s} | likes={m.likes}", flush=True)

    # Check latest turboderp-org/exllamav3 release wheel matching cp313 + torch2.11.0
    req = urllib.request.Request(
        "https://api.github.com/repos/turboderp-org/exllamav3/releases/latest",
        headers={"User-Agent": "python"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        rel = json.loads(r.read().decode())
    tag = rel["tag_name"]
    print(f"\n=== ExLlamaV3 latest release: {tag} ===", flush=True)

    wheel_url = None
    # Kaggle has torch 2.11.0+cu130 (libcudart.so.13), so try cu132.torch2.11.0 first!
    for pref in ("cu132.torch2.11.0-cp313",):
        for a in rel.get("assets", []):
            if pref in a["name"] and "linux_x86_64" in a["name"]:
                wheel_url = a["browser_download_url"]
                print(f"Selected wheel: {a['name']}", flush=True)
                break
        if wheel_url:
            break

    if wheel_url:
        run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", wheel_url])
        run([sys.executable, "-m", "pip", "install", "-q", "llguidance"], check=False)

    # Verify import + CUDA kernel smoke test on sm_75!
    try:
        import torch
        import exllamav3
        import exllamav3_ext

        print(f"\nExLlamaV3 imported OK! version={exllamav3.__version__}", flush=True)
        print("exllamav3 location:", Path(exllamav3.__file__).parent, flush=True)
        # List key submodules for hooking HorizonKV + checking DFlash2/TP support
        pkg_dir = Path(exllamav3.__file__).parent
        for sub in ("modules", "cache", "generator", "architecture"):
            p = pkg_dir / sub
            if p.exists():
                print(f"  {sub}/:", sorted(x.name for x in p.iterdir() if x.suffix == ".py" or x.is_dir())[:30])
    except Exception as e:
        print(f"\nPrebuilt cu132 wheel failed ({type(e).__name__}: {e}) — building exllamav3 from source for sm_75...", flush=True)
        src_dir = Path("/tmp/exllamav3_src")
        if not src_dir.exists():
            run(["git", "clone", "--depth", "1", "https://github.com/turboderp-org/exllamav3.git", str(src_dir)])
        env = os.environ.copy()
        env["TORCH_CUDA_ARCH_LIST"] = "7.5"
        env["MAX_JOBS"] = "4"
        run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(src_dir)], env=env)
        import exllamav3
        import exllamav3_ext
        print(f"\nBuilt ExLlamaV3 from source OK! version={exllamav3.__version__}", flush=True)


if __name__ == "__main__":
    main()
