#!/usr/bin/env python3
"""High-Speed ExLlamaV3 v1.7.6 TP=2 Benchmark on Kaggle 2x Tesla T4 (sm_75).

Benchmarks Qwen3.8-27B EXL3 4.00bpw (r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw) across:
  1. TP=2 + fp16 KV (short 256t decode, 48K encode/httpx prefill+decode+4 overrides, B=4 & B=8 batching)
  2. TP=2 + Q4 Hadamard KV (4,4) @ 131K / 262K cache capacity (short decode + 48K httpx + B=4 & B=8 batching)
  3. TP=2 + Q4 Hadamard KV + Native MTP drafter (short + 48K httpx)
  4. TP=2 + Q4 Hadamard KV + DFlash2 drafter (short + 48K httpx + 256t code gen)

All results saved incrementally to /kaggle/working/bench_exl3_t4_receipt.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
from exllamav3.generator.sampler import ArgmaxSampler

MODEL_REPO = "r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw"
DFLASH_REPO = "r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw"
MODEL_DIR = Path("/tmp/models/Qwen3.8-27B-EXL3-4.00bpw")
DFLASH_DIR = Path("/tmp/models/Qwen3.8-27B-DFlash2-EXL3-4.00bpw")
HTTPX_DIR = Path("/tmp/bench_repos/httpx")
OUT_JSON = Path("/kaggle/working/bench_exl3_t4_receipt.json")

SLICE_FILES = [
    "__init__.py", "__version__.py", "_api.py", "_auth.py", "_client.py",
    "_config.py", "_content.py", "_decoders.py", "_exceptions.py",
    "_main.py", "_models.py", "_multipart.py",
]


def init_cuda() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_device(i)
        _ = torch.empty(1, device=f"cuda:{i}")
    torch.cuda.set_device(0)


def sync_all() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def vram_mb() -> list[float]:
    return [round(torch.cuda.memory_allocated(i) / (1024**2), 1) for i in range(torch.cuda.device_count())]


def peak_vram_mb() -> list[float]:
    return [round(torch.cuda.max_memory_allocated(i) / (1024**2), 1) for i in range(torch.cuda.device_count())]


def reset_peak() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def ensure_assets() -> None:
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (MODEL_DIR / "config.json").exists():
        print(f"Downloading {MODEL_REPO} -> {MODEL_DIR} ...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(MODEL_REPO, local_dir=str(MODEL_DIR), max_workers=8)
        print(f"  Downloaded {MODEL_REPO} in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"Model already cached at {MODEL_DIR}", flush=True)

    if not (DFLASH_DIR / "config.json").exists():
        print(f"Downloading {DFLASH_REPO} -> {DFLASH_DIR} ...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(DFLASH_REPO, local_dir=str(DFLASH_DIR), max_workers=8)
        print(f"  Downloaded {DFLASH_REPO} in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"DFlash2 already cached at {DFLASH_DIR}", flush=True)

    if not (HTTPX_DIR / "httpx").exists():
        HTTPX_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", "https://github.com/encode/httpx.git", str(HTTPX_DIR)],
            check=True,
        )
        print(f"Cloned encode/httpx -> {HTTPX_DIR}", flush=True)


def build_48k_httpx_context() -> tuple[str, list[dict[str, Any]]]:
    root = HTTPX_DIR / "httpx"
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
        txt = (root / rel).read_text(errors="ignore")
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
            "id": "Q_long_code_explain",
            "prompt": "Explain in detail how `httpx`'s `_client.py` handles redirects (`_redirect_method`, `_redirect_headers`, `_redirect_stream`) and how `_decoders.py` registers content decoders, citing exact function names and status codes from the files above.",
            "expect": ["SEE_OTHER", "SUPPORTED_DECODERS", "zstd"],
            "max_tokens": 256,
        },
    ]
    return base_ctx, questions


def format_q(base_ctx: str, q_prompt: str) -> str:
    return f"{base_ctx}\n\nQuestion: {q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def run_timed_job(gen: Generator, tok: Tokenizer, prompt_str: str, max_new_tokens: int) -> dict[str, Any]:
    """Run a single greedy job and capture exact prefill tok/s, TTFT, decode tok/s, and draft stats."""
    ids = tok.encode(prompt_str, encode_special_tokens=True)
    prompt_len = int(ids.shape[-1])
    stop_conds = [tok.eos_token_id]
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.single_id(s)
        if tid is not None and tid >= 0:
            stop_conds.append(tid)

    job = Job(
        input_ids=ids,
        max_new_tokens=max_new_tokens,
        sampler=ArgmaxSampler(),
        stop_conditions=stop_conds,
    )
    gen.enqueue(job)
    sync_all()
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    last_res: dict[str, Any] = {}
    new_toks = 0

    while gen.num_remaining_jobs():
        results = gen.iterate()
        for r in results:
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
    # Also extract ExLlamaV3's internal exact timings when available
    exl_new = last_res.get("new_tokens", new_toks)
    exl_t_pre = last_res.get("time_prefill")
    exl_t_gen = last_res.get("time_generate")
    exl_cached = last_res.get("cached_tokens", 0)
    exl_prompt = last_res.get("prompt_tokens", prompt_len)

    dec_tps = (exl_new / exl_t_gen) if (exl_t_gen and exl_t_gen > 0) else (max(1, exl_new - 1) / gen_s)
    uncached_p = max(1, exl_prompt - exl_cached)
    pre_tps = (uncached_p / exl_t_pre) if (exl_t_pre and exl_t_pre > 0) else (uncached_p / max(ttft_s, 1e-6))

    out = {
        "prompt_tokens": int(exl_prompt),
        "cached_tokens": int(exl_cached),
        "new_tokens": int(exl_new),
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "prefill_sec": round(float(exl_t_pre), 3) if exl_t_pre is not None else round(ttft_s, 3),
        "prefill_tok_s": round(pre_tps, 1),
        "gen_sec": round(float(exl_t_gen), 3) if exl_t_gen is not None else round(gen_s, 3),
        "decode_tok_s": round(dec_tps, 2),
        "text": "".join(chunks).strip(),
    }
    # Copy any speculative decoding stats reported by ExLlamaV3
    for k in ("draft_accepted", "draft_proposed", "draft_acceptance_rate", "avg_accepted_per_step"):
        if k in last_res:
            out[k] = last_res[k]
    if "draft_stats" in last_res:
        out["draft_stats"] = last_res["draft_stats"]
    return out


def run_batched_decode(gen: Generator, tok: Tokenizer, batch_size: int, max_new_tokens: int = 256) -> dict[str, Any]:
    """Run B concurrent coding prompts simultaneously to measure aggregate throughput on 2x T4."""
    topics = [
        "a lock-free ring buffer in C++20 with memory_order_acquire/release",
        "an async HTTP/2 stream multiplexer in Python using asyncio",
        "a tiled FP16 GEMM kernel in CUDA with shared memory double buffering",
        "a B+ tree index with page-level latching in Rust",
        "a Raft consensus leader election and log replication loop in Go",
        "a zero-copy io_uring NVMe block reader in C",
        "a Triton fused RMSNorm + RoPE kernel for GQA attention",
        "a speculative decoding verification loop with rejection sampling in PyTorch",
    ]
    stop_conds = [tok.eos_token_id]
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.single_id(s)
        if tid is not None and tid >= 0:
            stop_conds.append(tid)

    jobs = []
    for b in range(batch_size):
        p = (
            f"<|im_start|>user\nWrite clean, well-structured code implementing {topics[b % len(topics)]}. "
            f"Include key edge cases.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = tok.encode(p, encode_special_tokens=True)
        jobs.append(Job(input_ids=ids, max_new_tokens=max_new_tokens, sampler=ArgmaxSampler(), stop_conditions=stop_conds))

    for j in jobs:
        gen.enqueue(j)
    sync_all()
    t0 = time.perf_counter()
    done_results = []
    while gen.num_remaining_jobs():
        for r in gen.iterate():
            if r.get("eos"):
                done_results.append(r)
    sync_all()
    wall_s = time.perf_counter() - t0
    tot_new = sum(int(r.get("new_tokens", 0)) for r in done_results)
    avg_user_tps = sum(
        int(r.get("new_tokens", 0)) / max(1e-6, float(r.get("time_generate", wall_s)))
        for r in done_results
    ) / max(1, len(done_results))
    return {
        "batch_size": batch_size,
        "total_new_tokens": tot_new,
        "wall_sec": round(wall_s, 3),
        "aggregate_tok_s": round(tot_new / max(wall_s, 1e-6), 2),
        "per_user_tok_s": round(avg_user_tps, 2),
    }


def bench_mode(
    mode_name: str,
    *,
    cache_size: int,
    kv_bits: int | None,
    draft_mode: str | None,  # None | "mtp" | "dflash2"
    base_ctx: str,
    questions: list[dict[str, Any]],
    run_batches: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 100, flush=True)
    print(f"MODE: {mode_name} | cache_size={cache_size:,} | kv_bits={kv_bits or 'fp16'} | draft={draft_mode or 'none'}", flush=True)
    print("=" * 100, flush=True)

    reset_peak()
    t_load0 = time.perf_counter()
    config = Config.from_directory(str(MODEL_DIR))
    model = Model.from_config(config)

    draft_model = None
    draft_cache = None
    if draft_mode == "mtp":
        draft_model = Model.from_config(config, component="mtp")
    elif draft_mode == "dflash2":
        d_cfg = Config.from_directory(str(DFLASH_DIR))
        draft_model = Model.from_config(d_cfg)

    max_hist = 16 if draft_mode == "dflash2" else (8 if draft_mode == "mtp" else 0)
    if kv_bits is not None:
        cache = Cache(
            model, max_num_tokens=cache_size, layer_type=CacheLayer_quant,
            k_bits=kv_bits, v_bits=kv_bits, max_history=max_hist, max_batch_size=8,
        )
        if draft_model is not None:
            draft_cache = Cache(
                draft_model, max_num_tokens=min(cache_size, 65536), layer_type=CacheLayer_quant,
                k_bits=kv_bits, v_bits=kv_bits, max_history=max_hist, max_batch_size=8,
            )
    else:
        cache = Cache(
            model, max_num_tokens=cache_size, layer_type=CacheLayer_fp16,
            max_history=max_hist, max_batch_size=8,
        )
        if draft_model is not None:
            draft_cache = Cache(
                draft_model, max_num_tokens=min(cache_size, 65536), layer_type=CacheLayer_fp16,
                max_history=max_hist, max_batch_size=8,
            )

    if draft_model is not None and not draft_model.caps.get("load_with_target"):
        draft_model.load(progressbar=False, max_chunk_size=2048)

    model.load(
        tensor_p=True,
        tp_backend="native",
        progressbar=False,
        max_chunk_size=2048,
        max_batch_size=8,
        draft_model=draft_model,
    )
    model.warmup(cache=cache, max_chunk_size=2048, progressbar=False)
    tok = Tokenizer.from_config(config)
    load_s = time.perf_counter() - t_load0

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        max_batch_size=8,
        max_chunk_size=2048,
        draft_model=draft_model,
        draft_cache=draft_cache,
        record_draft_stats=True,
    )
    print(f"  Loaded + warmed up in {load_s:.1f}s | VRAM alloc={vram_mb()} MiB | peak={peak_vram_mb()} MiB", flush=True)

    # 1. Short-context code generation (256 tokens) — peak decode speed
    short_prompt = (
        "<|im_start|>user\nWrite a clean, self-contained Python implementation of an LRU cache with O(1) get/put "
        "using a doubly linked list and hash map, plus unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    # Warmup pass (16 tokens) so CUDA graphs are 100% captured before timing
    _ = run_timed_job(gen, tok, short_prompt, max_new_tokens=16)
    short_res = run_timed_job(gen, tok, short_prompt, max_new_tokens=256)
    print(
        f"  [SHORT 256t] prefill={short_res['prefill_tok_s']:6.1f} t/s | TTFT={short_res['ttft_ms']:6.1f}ms | "
        f"decode={short_res['decode_tok_s']:6.2f} t/s ({short_res['new_tokens']}t) | draft={short_res.get('draft_stats')}",
        flush=True,
    )

    # 2. 48K encode/httpx prefill + 4 overrides + 256-token deep code explanation (prefix-cached across Qs!)
    httpx_results = []
    hits = 0
    for q in questions:
        r = run_timed_job(gen, tok, format_q(base_ctx, q["prompt"]), max_new_tokens=q["max_tokens"])
        ok = all(exp.lower() in r["text"].lower() for exp in q["expect"])
        hits += int(ok)
        print(
            f"  [48K {q['id']:22s}] {'HIT ' if ok else 'MISS'} | cached={r['cached_tokens']:5,d} | "
            f"pre={r['prefill_tok_s']:6.1f} t/s | TTFT={r['ttft_ms']:7.1f}ms | "
            f"dec={r['decode_tok_s']:6.2f} t/s ({r['new_tokens']:3d}t) | {r['text'][:55]!r}",
            flush=True,
        )
        httpx_results.append({"id": q["id"], "hit": ok, **r})

    # 3. Optional multi-user batching (B=4, B=8)
    batch_res = {}
    if run_batches:
        for b in (4, 8):
            br = run_batched_decode(gen, tok, batch_size=b, max_new_tokens=256)
            batch_res[f"B{b}"] = br
            print(
                f"  [BATCH B={b}] aggregate={br['aggregate_tok_s']:6.2f} tok/s | "
                f"per_user={br['per_user_tok_s']:5.2f} tok/s | total={br['total_new_tokens']}t in {br['wall_sec']}s",
                flush=True,
            )

    res = {
        "mode": mode_name,
        "cache_size": cache_size,
        "kv_bits": kv_bits or 16,
        "draft_mode": draft_mode or "none",
        "load_sec": round(load_s, 1),
        "vram_alloc_mib": vram_mb(),
        "vram_peak_mib": peak_vram_mb(),
        "short_256t": short_res,
        "httpx_48k_hits": f"{hits}/{len(questions)}",
        "httpx_48k": httpx_results,
        "batches": batch_res,
    }

    # Unload cleanly for next mode
    del gen, cache, draft_cache
    if draft_model is not None:
        draft_model.unload()
        del draft_model
    model.unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    init_cuda()
    ensure_assets()
    base_ctx, questions = build_48k_httpx_context()

    receipt: dict[str, Any] = {
        "model": MODEL_REPO,
        "dflash2_model": DFLASH_REPO,
        "hardware": "2x NVIDIA Tesla T4 (15 GiB each, sm_75, TP=2 native)",
        "engine": "ExLlamaV3 v1.7.6",
        "modes": {},
    }

    plan = [
        ("exl3_tp2_fp16kv", 65536, None, None, True),
        ("exl3_tp2_q4kv_262k", 262144, 4, None, True),
        ("exl3_tp2_q4kv_mtp", 131072, 4, "mtp", False),
        ("exl3_tp2_q4kv_dflash2", 131072, 4, "dflash2", False),
    ]

    for mode_name, cs, kvb, dm, do_b in plan:
        try:
            receipt["modes"][mode_name] = bench_mode(
                mode_name, cache_size=cs, kv_bits=kvb, draft_mode=dm,
                base_ctx=base_ctx, questions=questions, run_batches=do_b,
            )
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            print(f"\n[ERROR in {mode_name}]: {e}\n{tb}", flush=True)
            receipt["modes"][mode_name] = {"error": str(e), "traceback": tb[-1500:]}
            gc.collect()
            torch.cuda.empty_cache()
        OUT_JSON.write_text(json.dumps(receipt, indent=2))

    print("\n" + "=" * 105, flush=True)
    print("EXLLAMAV3 v1.7.6 TP=2 SUMMARY (Qwen3.8-27B EXL3 4.00bpw | 2x Tesla T4)", flush=True)
    print("=" * 105, flush=True)
    for k, v in receipt["modes"].items():
        if "error" in v:
            print(f"  {k:24s} | ERROR: {v['error'][:80]}", flush=True)
            continue
        sh = v["short_256t"]
        q_first = v["httpx_48k"][0]
        q_long = v["httpx_48k"][-1]
        b8 = v.get("batches", {}).get("B8", {}).get("aggregate_tok_s", 0.0)
        print(
            f"  {k:24s} | VRAM={v['vram_alloc_mib']} MiB | short={sh['decode_tok_s']:6.2f} t/s | "
            f"48K_pre={q_first['prefill_tok_s']:6.1f} t/s | 48K_dec={q_long['decode_tok_s']:6.2f} t/s | "
            f"hits={v['httpx_48k_hits']} | B8_agg={b8:6.2f} t/s",
            flush=True,
        )
    print(f"\nSaved receipt to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
