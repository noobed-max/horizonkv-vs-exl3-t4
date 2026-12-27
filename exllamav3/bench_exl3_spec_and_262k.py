#!/usr/bin/env python3
"""Subprocess-Isolated ExLlamaV3 v1.7.6 TP=2 Speculative + 262K Multi-Repo Benchmark (2x Tesla T4).

Each mode executes in a clean child process so TP worker VRAM is 100% freed between runs,
and true per-GPU VRAM is captured directly via `nvidia-smi` across both parent and TP worker.

Modes:
  1. exl3_tp2_q4kv_mtp:
       Qwen3.8-27B EXL3 4.00bpw + Q4 Hadamard KV (131K) + Native MTP drafter
       -> Short 256t code gen + 48K encode/httpx (4 overrides + 256t explain) + B=4 batch
  2. exl3_tp2_q4kv_dflash2:
       Qwen3.8-27B EXL3 4.00bpw + Q4 Hadamard KV (131K) + DFlash2 drafter
       -> Short 256t code gen + 48K encode/httpx (4 overrides + 256t explain) + B=4 batch
  3. exl3_tp2_q4kv_262k_multirepo:
       Qwen3.8-27B EXL3 4.00bpw + Q4 Hadamard KV (262,144 tokens, ZERO NVMe, ZERO eviction!)
       + DFlash2 drafter (falls back to pure Q4 KV if draft cache OOMs at 262K)
       -> Exact same 261,632-token 3-repo corpus (httpx + flask + HKV) with 8 cold overrides!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

MODEL_DIR = Path("/tmp/models/Qwen3.8-27B-EXL3-4.00bpw")
DFLASH_DIR = Path("/tmp/models/Qwen3.8-27B-DFlash2-EXL3-4.00bpw")
HTTPX_DIR = Path("/tmp/bench_repos/httpx/httpx")
FLASK_DIR = Path("/tmp/bench_repos/flask/src/flask")
HKV_DIR = Path("/tmp/HKV")
OUT_JSON = Path("/kaggle/working/bench_exl3_spec_262k_receipt.json")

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


def sync_all() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def init_cuda() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.set_device(i)
        _ = torch.empty(1, device=f"cuda:{i}")
    torch.cuda.set_device(0)


def build_48k_httpx_context() -> tuple[str, list[dict[str, Any]]]:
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


def build_262k_multirepo_exl3(tok, target_tokens: int = 260000) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Assemble ~260K tokens of real Python code (httpx + flask + HKV) with 8 buried constants."""
    file_entries: list[tuple[str, Path]] = []
    for f in sorted(HTTPX_DIR.rglob("*.py")):
        file_entries.append((f"httpx/{f.relative_to(HTTPX_DIR)}", f))
    for f in sorted(FLASK_DIR.rglob("*.py")):
        file_entries.append((f"flask/{f.relative_to(FLASK_DIR)}", f))
    for sub in ("horizonkv", "palimpsest"):
        for f in sorted((HKV_DIR / sub).rglob("*.py")):
            file_entries.append((f"hkv/{f.relative_to(HKV_DIR)}", f))

    header = (
        "<|im_start|>system\nYou are a senior Python engineer inspecting a multi-repository codebase (httpx, flask, hkv). "
        "Always answer strictly from the provided source code below. Be direct and concise, citing exact values.<|im_end|>\n"
        "<|im_start|>user\nHere is the combined source code of three Python repositories:\n\n"
    )
    header_ids = tok.encode(header, encode_special_tokens=True)[0].tolist()
    cur_pos = len(header_ids)
    file_blocks: list[tuple[str, str, int]] = []
    for rel, fpath in file_entries:
        txt = fpath.read_text(errors="ignore")
        block = f"# ===== REPO FILE: {rel} =====\n{txt}\n\n"
        n_tok = int(tok.encode(block, encode_special_tokens=False).shape[-1])
        file_blocks.append((rel, block, cur_pos))
        cur_pos += n_tok
        if cur_pos >= target_tokens + 2048:
            break

    target_depths = [0.02, 0.14, 0.28, 0.42, 0.56, 0.70, 0.84, 0.94]
    planted_specs = [
        ("HTTPX_BENCH_BUILD_TAG", "t4-alpha-7109"),
        ("HTTPX_POOL_SHARD_LIMIT", "4187"),
        ("FLASK_SESSION_ROTATION_KEY", "velvet-orbit-3921"),
        ("FLASK_MAX_BLUEPRINT_DEPTH", "6814"),
        ("HKV_BOX_GUARD_SIGNATURE", "cobalt-ridge-5542"),
        ("HKV_NVME_STRIPE_SECTOR", "8293"),
        ("HKV_LATENT_CALIBRATION_ID", "amber-pulse-9047"),
        ("HKV_FINAL_AUDIT_TOKEN", "quartz-delta-6318"),
    ]
    chosen: set[int] = set()
    injections: dict[int, tuple[str, str, str]] = {}
    for depth, (cname, cval) in zip(target_depths, planted_specs):
        t_tok = int(target_tokens * depth)
        best_i = min(
            (i for i in range(len(file_blocks)) if i not in chosen and 128 < file_blocks[i][2] < target_tokens - 1500),
            key=lambda i: abs(file_blocks[i][2] - t_tok),
        )
        chosen.add(best_i)
        injections[best_i] = (cname, cval, file_blocks[best_i][0])

    full_ids: list[int] = list(header_ids)
    probes: list[dict[str, Any]] = []
    ord_i = 0
    for i, (rel, block, _) in enumerate(file_blocks):
        if i in injections:
            cname, cval, _ = injections[i]
            nl = block.index("\n") + 1
            inject_line = f"{cname} = {cval!r}  # benchmark verification constant\n"
            head_len = int(tok.encode(block[:nl], encode_special_tokens=False).shape[-1])
            tok_pos = len(full_ids) + head_len
            ord_i += 1
            probes.append({
                "id": f"P{ord_i}_{cname}",
                "expected": cval,
                "file": rel,
                "token_pos": tok_pos,
                "depth_pct": round(100.0 * tok_pos / target_tokens, 2),
                "prompt": f"In the file `{rel}` above, what exact value is assigned to `{cname}`? Reply concisely with only the exact value.",
            })
            block = block[:nl] + inject_line + block[nl:]
        full_ids.extend(tok.encode(block, encode_special_tokens=False)[0].tolist())
        if len(full_ids) >= target_tokens:
            break

    full_ids = full_ids[:target_tokens]
    return torch.tensor([full_ids], dtype=torch.long), probes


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

    out = {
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
    for k in ("draft_accepted", "draft_proposed", "draft_acceptance_rate", "avg_accepted_per_step", "draft_stats"):
        if k in last_res:
            out[k] = last_res[k]
    return out


def run_batched(gen, tok, batch_size: int, max_new_tokens: int = 256) -> dict[str, Any]:
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    topics = [
        "a lock-free ring buffer in C++20",
        "an async HTTP/2 stream multiplexer in Python",
        "a tiled FP16 GEMM kernel in CUDA",
        "a B+ tree index in Rust",
    ]
    stop_conds = [tok.eos_token_id]
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.single_id(s)
        if tid is not None and tid >= 0:
            stop_conds.append(tid)
    for b in range(batch_size):
        p = (
            f"<|im_start|>user\nWrite clean code implementing {topics[b % len(topics)]}.<|im_end|>\n"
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


def worker_run(mode: str, out_file: Path) -> None:
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer
    from exllamav3.cache import CacheLayer_quant

    init_cuda()
    t0 = time.perf_counter()
    config = Config.from_directory(str(MODEL_DIR))
    model = Model.from_config(config)

    draft_model = None
    draft_cache = None
    if mode == "exl3_tp2_q4kv_mtp":
        cache_size, max_bsz, max_hist = 131072, 4, 8
        draft_model = Model.from_config(config, component="mtp")
    elif mode == "exl3_tp2_q4kv_dflash2":
        cache_size, max_bsz, max_hist = 131072, 4, 16
        draft_model = Model.from_config(Config.from_directory(str(DFLASH_DIR)))
    elif mode == "exl3_tp2_q4kv_262k_dflash2":
        cache_size, max_bsz, max_hist = 262144, 1, 16
        draft_model = Model.from_config(Config.from_directory(str(DFLASH_DIR)))
    elif mode == "exl3_tp2_q4kv_262k_plain":
        cache_size, max_bsz, max_hist = 262144, 1, 0
    else:
        raise ValueError(f"Unknown mode {mode}")

    cache = Cache(
        model, max_num_tokens=cache_size, layer_type=CacheLayer_quant,
        k_bits=4, v_bits=4, max_history=max_hist, max_batch_size=max_bsz,
    )
    if draft_model is not None:
        draft_cache = Cache(
            draft_model, max_num_tokens=cache_size, layer_type=CacheLayer_quant,
            k_bits=4, v_bits=4, max_history=max_hist, max_batch_size=max_bsz,
        )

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
    vram_true = nvidia_smi_mib()

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        max_batch_size=max_bsz,
        max_chunk_size=2048,
        draft_model=draft_model,
        draft_cache=draft_cache,
        record_draft_stats=True,
    )
    print(f"[{mode}] Loaded in {load_s:.1f}s | true nvidia-smi VRAM={vram_true} MiB", flush=True)

    # Short 256t coding prompt (with warmup)
    short_p = (
        "<|im_start|>user\nWrite a clean, self-contained Python implementation of an LRU cache with O(1) get/put "
        "using a doubly linked list and hash map, plus unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    short_ids = tok.encode(short_p, encode_special_tokens=True)
    _ = run_timed_ids(gen, tok, short_ids, max_new_tokens=16)
    short_res = run_timed_ids(gen, tok, short_ids, max_new_tokens=256)
    print(
        f"  [{mode} SHORT 256t] pre={short_res['prefill_tok_s']:6.1f} | TTFT={short_res['ttft_ms']:6.1f}ms | "
        f"dec={short_res['decode_tok_s']:6.2f} t/s ({short_res['new_tokens']}t) | draft={short_res.get('draft_stats')}",
        flush=True,
    )

    result: dict[str, Any] = {
        "mode": mode,
        "cache_size": cache_size,
        "load_sec": round(load_s, 1),
        "nvidia_smi_mib_after_load": vram_true,
        "short_256t": short_res,
    }

    if mode in ("exl3_tp2_q4kv_mtp", "exl3_tp2_q4kv_dflash2"):
        base_ctx, questions = build_48k_httpx_context()
        q_out, hits = [], 0
        for q in questions:
            ids = tok.encode(format_q(base_ctx, q["prompt"]), encode_special_tokens=True)
            r = run_timed_ids(gen, tok, ids, max_new_tokens=q["max_tokens"])
            ok = all(exp.lower() in r["text"].lower() for exp in q["expect"])
            hits += int(ok)
            print(
                f"  [{mode} 48K {q['id']:22s}] {'HIT ' if ok else 'MISS'} | cached={r['cached_tokens']:5,d} | "
                f"pre={r['prefill_tok_s']:6.1f} | TTFT={r['ttft_ms']:7.1f}ms | dec={r['decode_tok_s']:6.2f} t/s ({r['new_tokens']:3d}t) | {r['text'][:48]!r}",
                flush=True,
            )
            q_out.append({"id": q["id"], "hit": ok, **r})
        b4 = run_batched(gen, tok, batch_size=4, max_new_tokens=256)
        print(f"  [{mode} BATCH B=4] agg={b4['aggregate_tok_s']} t/s | per_user={b4['per_user_tok_s']} t/s", flush=True)
        result["httpx_48k_hits"] = f"{hits}/{len(questions)}"
        result["httpx_48k"] = q_out
        result["batch_B4"] = b4
    else:
        # 260K Multi-Repo Stress Test (httpx + flask + HKV) completely IN-VRAM!
        base_ids, probes = build_262k_multirepo_exl3(tok, target_tokens=260000)
        print(f"  [{mode}] Built {base_ids.shape[-1]:,}-token 3-repo corpus with {len(probes)} probes", flush=True)
        p_out, hits = [], 0
        for p in probes:
            suf = f"\n\nQuestion: {p['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            suf_ids = tok.encode(suf, encode_special_tokens=True)
            full_q = torch.cat([base_ids, suf_ids], dim=-1)
            r = run_timed_ids(gen, tok, full_q, max_new_tokens=48)
            ok = p["expected"].lower() in r["text"].lower()
            hits += int(ok)
            print(
                f"  [{mode} 260K {p['id']:30s} ({p['depth_pct']:5.2f}%)] {'HIT ' if ok else 'MISS'} | "
                f"cached={r['cached_tokens']:6,d} | pre={r['prefill_tok_s']:6.1f} | TTFT={r['ttft_ms']:8.1f}ms | "
                f"dec={r['decode_tok_s']:6.2f} t/s | got={r['text'][:42]!r}",
                flush=True,
            )
            p_out.append({**p, "hit": ok, **r})

        # Also run a 256-token answer at 260K to measure sustained long-context decode speed!
        long_suf = (
            "\n\nQuestion: Summarize the high-level architecture of the three repositories provided above "
            "(httpx, flask, and horizonkv/palimpsest), citing key classes from each.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        long_q = torch.cat([base_ids, tok.encode(long_suf, encode_special_tokens=True)], dim=-1)
        long_r = run_timed_ids(gen, tok, long_q, max_new_tokens=256)
        print(
            f"  [{mode} 260K SUSTAINED 256t] cached={long_r['cached_tokens']:,} | TTFT={long_r['ttft_ms']:.1f}ms | "
            f"dec={long_r['decode_tok_s']:.2f} t/s ({long_r['new_tokens']}t)",
            flush=True,
        )
        result["multirepo_260k_tokens"] = int(base_ids.shape[-1])
        result["multirepo_260k_hits"] = f"{hits}/{len(probes)}"
        result["multirepo_260k_probes"] = p_out
        result["multirepo_260k_sustained_256t"] = long_r

    result["nvidia_smi_mib_peak_end"] = nvidia_smi_mib()
    out_file.write_text(json.dumps(result, indent=2))
    model.unload()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-mode", type=str, default=None)
    ap.add_argument("--worker-out", type=str, default=None)
    args = ap.parse_args()

    if args.worker_mode:
        worker_run(args.worker_mode, Path(args.worker_out))
        return

    receipt: dict[str, Any] = {
        "model": "r0b0tlab/Qwen3.8-27B-EXL3-4.00bpw",
        "dflash2_model": "r0b0tlab/Qwen3.8-27B-DFlash2-EXL3-4.00bpw",
        "hardware": "2x NVIDIA Tesla T4 (15 GiB each, sm_75, TP=2 native)",
        "engine": "ExLlamaV3 v1.7.6",
        "modes": {},
    }

    modes = ["exl3_tp2_q4kv_mtp", "exl3_tp2_q4kv_dflash2", "exl3_tp2_q4kv_262k_dflash2"]
    for m in modes:
        print("\n" + "#" * 105, flush=True)
        print(f"LAUNCHING ISOLATED SUBPROCESS: {m} | free/used VRAM={nvidia_smi_mib()} MiB", flush=True)
        print("#" * 105, flush=True)
        tmp_out = Path(f"/tmp/exl3_worker_{m}.json")
        if tmp_out.exists():
            tmp_out.unlink()
        proc = subprocess.run([sys.executable, "-u", __file__, "--worker-mode", m, "--worker-out", str(tmp_out)])
        if proc.returncode == 0 and tmp_out.exists():
            receipt["modes"][m] = json.loads(tmp_out.read_text())
        else:
            receipt["modes"][m] = {"error": f"Worker exited with code {proc.returncode}"}
            # If 262k_dflash2 OOMed due to draft cache, automatically fall back to 262k_plain!
            if m == "exl3_tp2_q4kv_262k_dflash2":
                print("  -> Falling back to exl3_tp2_q4kv_262k_plain (without DFlash2 cache)...", flush=True)
                fb_out = Path("/tmp/exl3_worker_262k_plain.json")
                p2 = subprocess.run([sys.executable, "-u", __file__, "--worker-mode", "exl3_tp2_q4kv_262k_plain", "--worker-out", str(fb_out)])
                if p2.returncode == 0 and fb_out.exists():
                    receipt["modes"]["exl3_tp2_q4kv_262k_plain"] = json.loads(fb_out.read_text())
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        time.sleep(2)

    print("\n" + "=" * 105, flush=True)
    print("FINAL EXLLAMAV3 TP=2 SPECULATIVE + 260K IN-VRAM SUMMARY", flush=True)
    print("=" * 105, flush=True)
    for k, v in receipt["modes"].items():
        if "error" in v:
            print(f"  {k:28s} | ERROR: {v['error']}", flush=True)
            continue
        sh = v["short_256t"]["decode_tok_s"]
        vram = v["nvidia_smi_mib_after_load"]
        if "httpx_48k" in v:
            pre = v["httpx_48k"][0]["prefill_tok_s"]
            dec = v["httpx_48k"][-1]["decode_tok_s"]
            b4 = v["batch_B4"]["aggregate_tok_s"]
            print(f"  {k:28s} | VRAM={vram} MiB | short={sh:5.2f} | 48K_pre={pre:5.1f} | 48K_dec={dec:5.2f} | hits={v['httpx_48k_hits']} | B4_agg={b4:5.2f} t/s", flush=True)
        else:
            pre = v["multirepo_260k_probes"][0]["prefill_tok_s"]
            dec = v["multirepo_260k_sustained_256t"]["decode_tok_s"]
            print(f"  {k:28s} | VRAM={vram} MiB | short={sh:5.2f} | 260K_pre={pre:5.1f} | 260K_dec={dec:5.2f} | hits={v['multirepo_260k_hits']}", flush=True)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
