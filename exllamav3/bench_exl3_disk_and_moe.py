#!/usr/bin/env python3
"""Two High-Impact ExLlamaV3 v1.7.6 Benchmarks on Kaggle 2x Tesla T4 (Subprocess-Isolated):

  Part 1 — ExLlamaV3 Built-In Persistent 3-Tier Disk Cache (`disk_cache_dir` + `cpu_cache_size`):
    Process A: Prefill 48K `encode/httpx` (Qwen3.8-27B EXL3 4bpw + Q4 KV + DFlash2) -> `flush_cache_to_disk(wait=True)` -> EXIT.
    Process B (fresh process, wiped VRAM & CPU RAM): Attach to the exact same `disk_cache_dir`, run all 4 overrides + 256t code gen!
    Directly measures ExLlamaV3's native cross-process cold disk reload TTFT vs HorizonKV's `cold_open + TTFT`.

  Part 2 — Qwen3.6-35B-A3B EXL3 4.00bpw (3B-Active MoE) on ExLlamaV3 TP=2:
    Downloads `MilesQLi/Qwen3.6-35B-A3B-exl3` (branch `4.00bpw`, 18.16 GiB) and tests:
      - `qwen36_moe_tp2_q4kv`: Short 256t (B=1), 48K encode/httpx (4 overrides + 256t code gen), B=4 & B=8 batching!
      - `qwen36_moe_tp2_q4kv_mtp` (auto-detected if MTP head exists in safetensors): Short 256t + 48K + B=4!

Saves incremental receipt to /kaggle/working/bench_exl3_disk_and_moe_receipt.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

QWEN38_DIR = Path("/tmp/models/Qwen3.8-27B-EXL3-4.00bpw")
DFLASH38_DIR = Path("/tmp/models/Qwen3.8-27B-DFlash2-EXL3-4.00bpw")
MOE_REPO = "MilesQLi/Qwen3.6-35B-A3B-exl3"
MOE_REV = "4.00bpw"
MOE_DIR = Path("/tmp/models/Qwen3.6-35B-A3B-exl3-4bpw")
HTTPX_DIR = Path("/tmp/bench_repos/httpx/httpx")
DISK_CACHE_DIR = Path("/tmp/exl3_disk_cache_48k")
OUT_JSON = Path("/kaggle/working/bench_exl3_disk_and_moe_receipt.json")

SLICE_FILES = [
    "__init__.py", "__version__.py", "_api.py", "_auth.py", "_client.py",
    "_config.py", "_content.py", "_decoders.py", "_exceptions.py",
    "_main.py", "_models.py", "_multipart.py",
]


def nvidia_smi_mib() -> list[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    ).decode().strip()
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def dir_size_mib(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(tot / (1024**2), 2)


def init_cuda() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_device(i)
        _ = torch.empty(1, device=f"cuda:{i}")
    torch.cuda.set_device(0)


def sync_all() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def build_48k_httpx() -> tuple[str, list[dict[str, Any]]]:
    header = (
        "<|im_start|>system\nYou are a senior Python engineer analyzing the exact source code repository provided below. "
        "Answer strictly from the provided files. Be direct and concise.<|im_end|>\n"
        "<|im_start|>user\nHere are the core source files of the `httpx` Python library:\n\n"
    )
    overrides = {
        "__version__.py": ('__version__ = "0.29.0"', '__version__ = "0.29.0-kagglet4"'),
        "_config.py": ("DEFAULT_MAX_REDIRECTS = 20", "DEFAULT_MAX_REDIRECTS = 37"),
        "_models.py": (
            'SENSITIVE_HEADERS = {"authorization", "proxy-authorization"}',
            'SENSITIVE_HEADERS = {"authorization", "proxy-authorization", "x-kaggle-secret-token"}',
        ),
        "_multipart.py": ("CHUNK_SIZE = 64 * 1024", "CHUNK_SIZE = 96 * 1024"),
    }
    parts = [header]
    for rel in SLICE_FILES:
        txt = (HTTPX_DIR / rel).read_text(errors="ignore")
        if rel in overrides:
            old, new = overrides[rel]
            if old in txt:
                txt = txt.replace(old, new, 1)
        if rel == "_config.py" and "max_keepalive_connections=20" in txt:
            txt = txt.replace("max_keepalive_connections=20", "max_keepalive_connections=43", 1)
        parts.append(f"# ===== FILE: {rel} =====\n{txt}\n\n")
    base_ctx = "".join(parts)

    questions = [
        {
            "id": "Q1_override_version",
            "prompt": "In `__version__.py` above, what exact string is assigned to `__version__`? Reply with only the string.",
            "expect": ["0.29.0-kagglet4"],
            "max_tokens": 32,
        },
        {
            "id": "Q4_override_config",
            "prompt": "In `_config.py` above, what exact integers are set for `DEFAULT_MAX_REDIRECTS` and `max_keepalive_connections`?",
            "expect": ["37", "43"],
            "max_tokens": 64,
        },
        {
            "id": "Q7_override_sensitive",
            "prompt": "In `_models.py` above, list every exact string inside `SENSITIVE_HEADERS`.",
            "expect": ["authorization", "proxy-authorization", "x-kaggle-secret-token"],
            "max_tokens": 64,
        },
        {
            "id": "Q10_override_multipart",
            "prompt": "In `_multipart.py` above, what exact `CHUNK_SIZE` is defined on class `FileField`?",
            "expect": ["96"],
            "max_tokens": 48,
        },
        {
            "id": "Q_long_code_gen",
            "prompt": "Using `_client.py` and `_config.py` above as reference, write a clean 30-line Python wrapper function around `httpx.Client` that enforces custom redirect limits and logs sensitive header redaction.",
            "expect": ["httpx", "Client"],
            "max_tokens": 256,
        },
    ]
    return base_ctx, questions


def format_q(base_ctx: str, q_prompt: str) -> str:
    return f"{base_ctx}\n\nQuestion: {q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run_timed_ids(gen, tok, ids: torch.Tensor, max_new_tokens: int) -> dict[str, Any]:
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    stop_conds = [tok.eos_token_id]
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.single_id(s)
        if tid is not None and tid >= 0:
            stop_conds.append(tid)

    job = Job(input_ids=ids, max_new_tokens=max_new_tokens, sampler=ArgmaxSampler(), stop_conditions=stop_conds)
    gen.enqueue(job)
    sync_all()
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    last_res: dict[str, Any] = {}
    new_toks = 0

    while gen.num_remaining_jobs():
        for r in gen.iterate():
            txt = r.get("text", "")
            if txt:
                chunks.append(txt)
            if r.get("stage") == "streaming":
                if t_first is None and (r.get("token_ids") is not None or txt):
                    sync_all()
                    t_first = time.perf_counter()
                if r.get("token_ids") is not None:
                    new_toks += int(r["token_ids"].numel())
            if r.get("eos"):
                last_res = r
    sync_all()
    t_end = time.perf_counter()

    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(1e-6, t_end - (t_first if t_first is not None else t0))
    exl_new = int(last_res.get("new_tokens", new_toks))
    exl_t_pre = last_res.get("time_prefill")
    exl_t_gen = last_res.get("time_generate")
    exl_cached = int(last_res.get("cached_tokens", 0))
    exl_prompt = int(last_res.get("prompt_tokens", ids.shape[-1]))

    dec_tps = (exl_new / exl_t_gen) if (exl_t_gen and exl_t_gen > 0) else (max(1, exl_new - 1) / gen_s)
    uncached_p = max(1, exl_prompt - exl_cached)
    pre_tps = (uncached_p / exl_t_pre) if (exl_t_pre and exl_t_pre > 0) else (uncached_p / max(ttft_s, 1e-6))

    return {
        "prompt_tokens": exl_prompt,
        "cached_tokens": exl_cached,
        "new_tokens": exl_new,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "prefill_sec": round(float(exl_t_pre), 3) if exl_t_pre is not None else round(ttft_s, 3),
        "prefill_tok_s": round(pre_tps, 1),
        "gen_sec": round(float(exl_t_gen), 3) if exl_t_gen is not None else round(gen_s, 3),
        "decode_tok_s": round(dec_tps, 2),
        "text": "".join(chunks).strip(),
    }


def run_batched(gen, tok, batch_size: int, max_new_tokens: int = 256) -> dict[str, Any]:
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    topics = [
        "a lock-free ring buffer in C++20",
        "an async HTTP/2 stream multiplexer in Python",
        "a tiled FP16 GEMM kernel in CUDA",
        "a B+ tree index in Rust",
        "a Raft consensus leader election loop in Go",
        "a zero-copy io_uring NVMe block reader in C",
        "a Triton fused RMSNorm + RoPE kernel",
        "a speculative decoding verification loop in PyTorch",
    ]
    stop_conds = [tok.eos_token_id]
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.single_id(s)
        if tid is not None and tid >= 0:
            stop_conds.append(tid)
    for b in range(batch_size):
        p = (
            f"<|im_start|>user\nWrite clean, idiomatic code implementing {topics[b % len(topics)]}.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        gen.enqueue(Job(input_ids=tok.encode(p, encode_special_tokens=True), max_new_tokens=max_new_tokens, sampler=ArgmaxSampler(), stop_conditions=stop_conds))
    sync_all()
    t0 = time.perf_counter()
    done = []
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("eos"):
                done.append(r)
    sync_all()
    wall = time.perf_counter() - t0
    tot = sum(int(r.get("new_tokens", 0)) for r in done)
    return {
        "batch_size": batch_size,
        "total_new_tokens": tot,
        "wall_sec": round(wall, 3),
        "aggregate_tok_s": round(tot / max(wall, 1e-6), 2),
        "per_user_tok_s": round((tot / max(wall, 1e-6)) / batch_size, 2),
    }


def worker_disk_cache(phase: str, out_file: Path) -> None:
    """Phase 'write' prefills 48K httpx and flushes to disk; phase 'cold_read' reloads in a brand-new process."""
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer
    from exllamav3.cache import CacheLayer_quant

    init_cuda()
    base_ctx, questions = build_48k_httpx()
    t0 = time.perf_counter()
    config = Config.from_directory(str(QWEN38_DIR))
    model = Model.from_config(config)
    draft_model = Model.from_config(Config.from_directory(str(DFLASH38_DIR)))

    cache_size = 65536
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_quant, k_bits=4, v_bits=4, max_history=16, max_batch_size=2)
    draft_cache = Cache(draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_quant, k_bits=4, v_bits=4, max_history=16, max_batch_size=2)

    if not draft_model.caps.get("load_with_target"):
        draft_model.load(progressbar=False, max_chunk_size=2048)
    model.load(tensor_p=True, tp_backend="native", progressbar=False, max_chunk_size=2048, max_batch_size=2, draft_model=draft_model)
    model.warmup(cache=cache, max_chunk_size=2048, progressbar=False)
    tok = Tokenizer.from_config(config)

    t_gen0 = time.perf_counter()
    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        max_batch_size=2,
        max_chunk_size=2048,
        draft_model=draft_model,
        draft_cache=draft_cache,
        cpu_cache_size=4 * 1024**3,
        disk_cache_dir=str(DISK_CACHE_DIR),
        disk_cache_size=20 * 1024**3,
        disk_cache_flush_on_idle=True,
        disk_cache_checkpoint_interval=4096,
    )
    gen_init_ms = (time.perf_counter() - t_gen0) * 1000.0
    load_s = time.perf_counter() - t0
    print(f"[disk_cache:{phase}] Model loaded in {load_s:.1f}s | Generator+DiskCache init={gen_init_ms:.1f}ms | VRAM={nvidia_smi_mib()} MiB", flush=True)

    if phase == "write":
        q0 = questions[0]
        r0 = run_timed_ids(gen, tok, tok.encode(format_q(base_ctx, q0["prompt"]), encode_special_tokens=True), max_new_tokens=q0["max_tokens"])
        t_fl0 = time.perf_counter()
        flush_info = gen.flush_cache_to_disk(wait=True)
        flush_ms = (time.perf_counter() - t_fl0) * 1000.0
        stats = gen.get_cache_stats()
        gen.close()
        disk_mib = dir_size_mib(DISK_CACHE_DIR)
        print(
            f"  [WRITE] Q1 prefill={r0['prefill_tok_s']} t/s (TTFT={r0['ttft_ms']}ms) | "
            f"flush_to_disk={flush_ms:.1f}ms | disk_used={disk_mib:.1f} MiB | stats={stats}",
            flush=True,
        )
        out_file.write_text(json.dumps({
            "phase": "write",
            "load_sec": round(load_s, 1),
            "gen_init_ms": round(gen_init_ms, 1),
            "q1_prefill": r0,
            "flush_ms": round(flush_ms, 1),
            "disk_mib": disk_mib,
            "cache_stats": stats,
            "nvidia_smi_mib": nvidia_smi_mib(),
        }, indent=2))
    else:
        # Cold read from a brand-new process (VRAM & CPU cache completely empty at startup!)
        stats_before = gen.get_cache_stats()
        q_out, hits = [], 0
        for q in questions:
            r = run_timed_ids(gen, tok, tok.encode(format_q(base_ctx, q["prompt"]), encode_special_tokens=True), max_new_tokens=q["max_tokens"])
            ok = all(exp.lower() in r["text"].lower() for exp in q["expect"])
            hits += int(ok)
            print(
                f"  [COLD_READ {q['id']:22s}] {'HIT ' if ok else 'MISS'} | cached={r['cached_tokens']:5,d} | "
                f"TTFT={r['ttft_ms']:7.1f}ms | dec={r['decode_tok_s']:6.2f} t/s ({r['new_tokens']:3d}t) | {r['text'][:50]!r}",
                flush=True,
            )
            q_out.append({"id": q["id"], "hit": ok, **r})
        stats_after = gen.get_cache_stats()
        gen.close()
        out_file.write_text(json.dumps({
            "phase": "cold_read",
            "load_sec": round(load_s, 1),
            "gen_init_ms": round(gen_init_ms, 1),
            "cache_stats_before": stats_before,
            "cache_stats_after": stats_after,
            "hits": f"{hits}/{len(questions)}",
            "questions": q_out,
            "nvidia_smi_mib": nvidia_smi_mib(),
        }, indent=2))
    model.unload()


def worker_moe(use_mtp: bool, out_file: Path) -> None:
    """Benchmark Qwen3.6-35B-A3B EXL3 4.00bpw (3B-active MoE) on ExLlamaV3 TP=2."""
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer
    from exllamav3.cache import CacheLayer_quant

    init_cuda()
    t0 = time.perf_counter()
    config = Config.from_directory(str(MOE_DIR))
    model = Model.from_config(config)

    draft_model = None
    draft_cache = None
    if use_mtp:
        try:
            draft_model = Model.from_config(config, component="mtp")
        except Exception as e:
            print(f"[MoE MTP] No MTP component available ({e}); skipping MTP.", flush=True)
            out_file.write_text(json.dumps({"skipped": str(e)}))
            return

    cache_size = 131072
    max_bsz = 8 if not use_mtp else 4
    max_hist = 8 if use_mtp else 0
    cache = Cache(model, max_num_tokens=cache_size, layer_type=CacheLayer_quant, k_bits=4, v_bits=4, max_history=max_hist, max_batch_size=max_bsz)
    if draft_model is not None:
        draft_cache = Cache(draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_quant, k_bits=4, v_bits=4, max_history=max_hist, max_batch_size=max_bsz)

    if draft_model is not None and not draft_model.caps.get("load_with_target"):
        draft_model.load(progressbar=False, max_chunk_size=2048)

    model.load(
        tensor_p=True,
        tp_backend="native",
        progressbar=False,
        max_chunk_size=2048,
        max_batch_size=max_bsz,
        draft_model=draft_model,
    )
    model.warmup(cache=cache, max_chunk_size=2048, progressbar=False)
    tok = Tokenizer.from_config(config)
    load_s = time.perf_counter() - t0
    vram_loaded = nvidia_smi_mib()

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        max_batch_size=max_bsz,
        max_chunk_size=2048,
        draft_model=draft_model,
        draft_cache=draft_cache,
    )
    tag = "qwen36_moe_tp2_q4kv_mtp" if use_mtp else "qwen36_moe_tp2_q4kv"
    print(f"[{tag}] Loaded in {load_s:.1f}s | arch={config.architecture} | caps={model.caps} | VRAM={vram_loaded} MiB", flush=True)

    # 1. Short 256t code generation
    short_p = (
        "<|im_start|>user\nWrite a clean, self-contained Python implementation of an LRU cache with O(1) get/put "
        "using a doubly linked list and hash map, plus unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    short_ids = tok.encode(short_p, encode_special_tokens=True)
    _ = run_timed_ids(gen, tok, short_ids, max_new_tokens=16)
    short_res = run_timed_ids(gen, tok, short_ids, max_new_tokens=256)
    print(
        f"  [{tag} SHORT 256t] pre={short_res['prefill_tok_s']:6.1f} | TTFT={short_res['ttft_ms']:5.1f}ms | "
        f"dec={short_res['decode_tok_s']:6.2f} t/s ({short_res['new_tokens']}t)",
        flush=True,
    )

    # 2. 48K encode/httpx overrides + 256t code gen
    base_ctx, questions = build_48k_httpx()
    q_out, hits = [], 0
    for q in questions:
        r = run_timed_ids(gen, tok, tok.encode(format_q(base_ctx, q["prompt"]), encode_special_tokens=True), max_new_tokens=q["max_tokens"])
        ok = all(exp.lower() in r["text"].lower() for exp in q["expect"])
        hits += int(ok)
        print(
            f"  [{tag} 48K {q['id']:22s}] {'HIT ' if ok else 'MISS'} | cached={r['cached_tokens']:5,d} | "
            f"pre={r['prefill_tok_s']:6.1f} | TTFT={r['ttft_ms']:7.1f}ms | dec={r['decode_tok_s']:6.2f} t/s ({r['new_tokens']:3d}t)",
            flush=True,
        )
        q_out.append({"id": q["id"], "hit": ok, **r})

    # 3. Batched throughput (B=4, and B=8 for non-MTP)
    batches = {}
    for b in ([4] if use_mtp else [4, 8]):
        br = run_batched(gen, tok, batch_size=b, max_new_tokens=256)
        batches[f"B{b}"] = br
        print(
            f"  [{tag} BATCH B={b}] aggregate={br['aggregate_tok_s']:6.2f} t/s | per_user={br['per_user_tok_s']:5.2f} t/s",
            flush=True,
        )

    out_file.write_text(json.dumps({
        "mode": tag,
        "model": f"{MOE_REPO}@{MOE_REV}",
        "arch": config.architecture,
        "load_sec": round(load_s, 1),
        "nvidia_smi_mib_after_load": vram_loaded,
        "nvidia_smi_mib_end": nvidia_smi_mib(),
        "short_256t": short_res,
        "httpx_48k_hits": f"{hits}/{len(questions)}",
        "httpx_48k": q_out,
        "batches": batches,
    }, indent=2))
    model.unload()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.worker == "disk_write":
        worker_disk_cache("write", Path(args.out))
        return
    if args.worker == "disk_read":
        worker_disk_cache("cold_read", Path(args.out))
        return
    if args.worker == "moe_plain":
        worker_moe(False, Path(args.out))
        return
    if args.worker == "moe_mtp":
        worker_moe(True, Path(args.out))
        return

    receipt: dict[str, Any] = {
        "hardware": "2x NVIDIA Tesla T4 (15 GiB each, sm_75, TP=2 native)",
        "engine": "ExLlamaV3 v1.7.6",
        "exl3_disk_cache_48k": {},
        "qwen36_moe_35b_a3b": {},
    }

    # ---- PART 1: ExLlamaV3 Built-In 3-Tier Disk Cache Cold Reload (48K httpx) ----
    if DISK_CACHE_DIR.exists():
        shutil.rmtree(DISK_CACHE_DIR)
    DISK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for step in ("disk_write", "disk_read"):
        tmp = Path(f"/tmp/exl3_{step}.json")
        if tmp.exists():
            tmp.unlink()
        print(f"\n>>> SUBPROCESS: {step} | VRAM={nvidia_smi_mib()} MiB", flush=True)
        p = subprocess.run([sys.executable, "-u", __file__, "--worker", step, "--out", str(tmp)])
        if p.returncode == 0 and tmp.exists():
            receipt["exl3_disk_cache_48k"][step] = json.loads(tmp.read_text())
        else:
            receipt["exl3_disk_cache_48k"][step] = {"error": f"exit {p.returncode}"}
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        time.sleep(2)

    # Clean up 48K disk cache dir after measurement
    shutil.rmtree(DISK_CACHE_DIR, ignore_errors=True)

    # ---- PART 2: Download & Benchmark Qwen3.6-35B-A3B EXL3 4.00bpw (3B-Active MoE!) ----
    if not (MOE_DIR / "config.json").exists():
        from huggingface_hub import snapshot_download
        print(f"\n>>> Downloading {MOE_REPO} ({MOE_REV}, 18.16 GiB) -> {MOE_DIR} ...", flush=True)
        t_dl = time.perf_counter()
        snapshot_download(MOE_REPO, revision=MOE_REV, local_dir=str(MOE_DIR), max_workers=8)
        print(f"    Downloaded MoE in {time.perf_counter()-t_dl:.1f}s", flush=True)

    for step in ("moe_plain", "moe_mtp"):
        tmp = Path(f"/tmp/exl3_{step}.json")
        if tmp.exists():
            tmp.unlink()
        print(f"\n>>> SUBPROCESS: {step} | VRAM={nvidia_smi_mib()} MiB", flush=True)
        p = subprocess.run([sys.executable, "-u", __file__, "--worker", step, "--out", str(tmp)])
        if p.returncode == 0 and tmp.exists():
            receipt["qwen36_moe_35b_a3b"][step] = json.loads(tmp.read_text())
        else:
            receipt["qwen36_moe_35b_a3b"][step] = {"error": f"exit {p.returncode}"}
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        time.sleep(2)

    print(f"\nALL DONE! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
