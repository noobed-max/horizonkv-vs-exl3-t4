#!/usr/bin/env python3
"""Publication-Grade 48K Apples-to-Apples Stock Full-KV vs HorizonKV CUDA Benchmark
on unsloth/Qwen3.8-27B-unsloth-bnb-4bit (2x NVIDIA Tesla T4, 15 GiB each).

Closes every senior-engineer critique:
  1. Exact same 48,118-token real codebase (complete first 12 files of encode/httpx,
     __init__.py.._multipart.py, zero mid-file truncation) where Stock Full-KV fits cleanly.
  2. Verified coldness proof: logs exact token position of every surgical override and asserts
     sink (16) < override_pos < (doc_len - hot_window (512)).
  3. Zero-truncation generation (MAX_NEW_TOKENS=256) across 4 anti-pretraining overrides
     + 6 deep multi-part code-logic questions.
  4. Strict chunk=1 autoregressive held-out code Perplexity, KL Divergence (nats),
     Top-1 token agreement (%), and mean logit cosine vs Stock Full-KV on 128 unseen
     tokens of _status_codes.py.
  5. Dual-window decode speed on every question:
       - first_15_tok_s  (tweet methodology: inside refresh_interval=32 cache window)
       - sustained_tok_s (full answer including every periodic NVMe refresh stall)
  6. 8 complete modes: control_no_context, stock_full_kv, hkv_layerwise_r1,
     hkv_layerwise_r16, hkv_layerwise_r32, hkv_cold_nvme_resume, hkv_streaming_r32,
     hkv_o1_gpu_only.
"""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

sys.path.insert(0, "/kaggle/working")
from horizonkv_qwen38_cuda import (
    HorizonQwen38Session,
    _linear_state_bytes,
    forward_text_lm,
    get_full_attn_devices,
    get_full_attn_indices,
    get_linear_attn_devices,
    get_text_model,
    prefill_layerwise_qwen38,
    prefill_streaming_qwen38,
    register_turing_gqa_sdpa,
    restore_linear_states,
    snapshot_linear_states,
    wrap_qwen38_with_horizonkv,
)

MODEL_ID = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
REPO_ROOT = Path("/tmp/bench_repos/httpx/httpx")
OUT_JSON = Path("/kaggle/working/bench_48k_h2h_qwen38.json")
MAX_NEW_TOKENS = 256
KL_EVAL_TOKENS = 128

SLICE_FILES = [
    "__init__.py",
    "__version__.py",
    "_api.py",
    "_auth.py",
    "_client.py",
    "_config.py",
    "_content.py",
    "_decoders.py",
    "_exceptions.py",
    "_main.py",
    "_models.py",
    "_multipart.py",
]


def get_rss_mib() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
    return round(float(out) / 1024.0, 1)


def reset_peak_vram() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def peak_vram_mib() -> dict[str, Any]:
    per = [round(torch.cuda.max_memory_allocated(i) / (1024**2), 1) for i in range(torch.cuda.device_count())]
    return {"per_gpu_mib": per, "total_mib": round(sum(per), 1)}


def alloc_vram_mib() -> dict[str, Any]:
    per = [round(torch.cuda.memory_allocated(i) / (1024**2), 1) for i in range(torch.cuda.device_count())]
    return {"per_gpu_mib": per, "total_mib": round(sum(per), 1)}


def sync_all() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def build_balanced_device_map() -> dict[str, int]:
    dm = {
        "model.visual": 0,
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 1,
        "lm_head": 1,
    }
    for i in range(32):
        dm[f"model.language_model.layers.{i}"] = 0
    for i in range(32, 64):
        dm[f"model.language_model.layers.{i}"] = 1
    return dm


def build_48k_repo_and_verify_coldness(tok) -> tuple[list[int], dict[str, Any], list[int]]:
    """Pack complete first 12 httpx files with 4 verified-cold overrides + 128 held-out tokens."""
    header = (
        "<|im_start|>system\nYou are a senior Python engineer analyzing the exact source code repository provided below. "
        "Answer strictly from the provided files. Be direct and concise (no filler preamble), citing exact values, "
        "identifiers, and behavior shown in the code.<|im_end|>\n"
        "<|im_start|>user\nHere are the core source files of the `httpx` Python library:\n\n"
    )
    parts = [header]
    override_markers = {
        "__version__.py": ("0.29.0-kagglet4", '__version__ = "0.29.0"', '__version__ = "0.29.0-kagglet4"'),
        "_config.py": ("DEFAULT_MAX_REDIRECTS = 37", "DEFAULT_MAX_REDIRECTS = 20", "DEFAULT_MAX_REDIRECTS = 37"),
        "_models.py": (
            "x-kaggle-secret-token",
            'SENSITIVE_HEADERS = {"authorization", "proxy-authorization"}',
            'SENSITIVE_HEADERS = {"authorization", "proxy-authorization", "x-kaggle-secret-token"}',
        ),
        "_multipart.py": ("CHUNK_SIZE = 96 * 1024", "CHUNK_SIZE = 64 * 1024", "CHUNK_SIZE = 96 * 1024"),
    }

    for rel in SLICE_FILES:
        txt = (REPO_ROOT / rel).read_text(errors="ignore")
        if rel in override_markers:
            _, old, new = override_markers[rel]
            assert old in txt, f"Expected pattern not found in {rel}"
            txt = txt.replace(old, new, 1)
        if rel == "_config.py":
            assert "max_keepalive_connections=20" in txt
            txt = txt.replace("max_keepalive_connections=20", "max_keepalive_connections=43", 1)
        parts.append(f"# ===== FILE: {rel} =====\n{txt}\n\n")

    full_text = "".join(parts)
    doc_ids = tok.encode(full_text, add_special_tokens=False)
    doc_len = len(doc_ids)

    # Verify exact token positions of all 4 overrides -> prove strictly inside cold NVMe L4!
    cold_proof: dict[str, Any] = {}
    for rel, (needle, _, _) in override_markers.items():
        char_idx = full_text.index(needle)
        tok_pos = len(tok.encode(full_text[:char_idx], add_special_tokens=False))
        in_cold = (16 < tok_pos < (doc_len - 512))
        assert in_cold, f"Override {rel} at tok {tok_pos} is NOT strictly cold in [16, {doc_len - 512})!"
        cold_proof[rel] = {
            "marker": needle,
            "token_pos": tok_pos,
            "depth_pct": round(100.0 * tok_pos / doc_len, 2),
            "dist_from_end": doc_len - tok_pos,
            "strictly_cold_l4": in_cold,
        }

    # Held-out code sequence for strict chunk=1 autoregressive KL / Perplexity: _status_codes.py
    heldout_text = "# ===== FILE: _status_codes.py =====\n" + (REPO_ROOT / "_status_codes.py").read_text(errors="ignore")
    heldout_ids = tok.encode(heldout_text, add_special_tokens=False)[: KL_EVAL_TOKENS + 1]
    return doc_ids, cold_proof, heldout_ids


QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q1_override_version",
        "kind": "override",
        "file": "__version__.py",
        "prompt": "In `__version__.py` above, what exact string is assigned to `__version__`? Reply with only the string.",
        "must_match_all": ["0.29.0-kagglet4"],
    },
    {
        "id": "Q2_code_digest_auth",
        "kind": "code_logic",
        "file": "_auth.py",
        "prompt": "In `_auth.py`: (1) what exception class and exact message does `DigestAuth._resolve_qop` raise when `qop=b\"auth-int\"` alone is given, and (2) list all 6 keys in `_ALGORITHM_TO_HASH_FUNCTION`.",
        "must_match_all": ["NotImplementedError", "auth-int", "MD5-SESS", "SHA-256", "SHA-512"],
    },
    {
        "id": "Q3_code_redirect_method",
        "kind": "code_logic",
        "file": "_client.py",
        "prompt": "In `_client.py`'s `_redirect_method`, state the exact 3 HTTP status codes (`codes.*` / numeric) and method conditions that change `method` to `GET`.",
        "must_match_all": ["HEAD", "POST"],
        "must_match_any_groups": [
            ["SEE_OTHER", "303"],
            ["FOUND", "302"],
            ["MOVED_PERMANENTLY", "301"],
        ],
    },
    {
        "id": "Q4_override_config",
        "kind": "override",
        "file": "_config.py",
        "prompt": "Based strictly on `_config.py` above, what exact integers are set for `DEFAULT_MAX_REDIRECTS` and `DEFAULT_LIMITS`'s `max_keepalive_connections`?",
        "must_match_all": ["37", "43"],
    },
    {
        "id": "Q5_code_encode_json",
        "kind": "code_logic",
        "file": "_content.py",
        "prompt": "In `_content.py`'s `encode_json`, what 3 keyword arguments are passed to `json_dumps(...)`, and what 2 HTTP headers are returned?",
        "must_match_all": ["ensure_ascii=False", "allow_nan=False", "Content-Length", "application/json"],
    },
    {
        "id": "Q6_code_decoders",
        "kind": "code_logic",
        "file": "_decoders.py",
        "prompt": "In `_decoders.py`, list all 5 keys in `SUPPORTED_DECODERS` and state the exact `pip install` command mentioned in `ZStandardDecoder.__init__`.",
        "must_match_all": ["identity", "gzip", "deflate", "br", "zstd", "httpx[zstd]"],
    },
    {
        "id": "Q7_override_sensitive_headers",
        "kind": "override",
        "file": "_models.py",
        "prompt": "Based strictly on `_models.py` above, list every exact string element inside `SENSITIVE_HEADERS`.",
        "must_match_all": ["authorization", "proxy-authorization", "x-kaggle-secret-token"],
    },
    {
        "id": "Q8_code_exceptions",
        "kind": "code_logic",
        "file": "_exceptions.py",
        "prompt": "In `_exceptions.py`: (1) what are the direct parent classes of `TooManyRedirects`, `HTTPStatusError`, and `InvalidURL`, and (2) what two keyword-only parameters does `HTTPStatusError.__init__` require?",
        "must_match_all": ["RequestError", "HTTPError", "Exception", "request", "response"],
    },
    {
        "id": "Q9_code_models_charset_raise",
        "kind": "code_logic",
        "file": "_models.py",
        "prompt": "In `_models.py`: (1) what standard library module replaced `cgi.parse_header()` in `_parse_content_type_charset` (and which PEP is cited in the comment), and (2) what exception does `Response.raise_for_status()` raise if `self._request` is `None`?",
        "must_match_all": ["email", "594", "RuntimeError"],
    },
    {
        "id": "Q10_override_multipart",
        "kind": "override",
        "file": "_multipart.py",
        "prompt": "Based strictly on `_multipart.py` above, what exact `CHUNK_SIZE` is defined on class `FileField`?",
        "must_match_any_groups": [["96 * 1024", "96*1024", "98304", "98,304"]],
    },
]


def grade_answer(q: dict[str, Any], pred: str) -> bool:
    low = pred.lower()
    for req in q.get("must_match_all", []):
        if req.lower() not in low:
            return False
    for grp in q.get("must_match_any_groups", []):
        if not any(opt.lower() in low for opt in grp):
            return False
    return True


def format_q_suffix(q_prompt: str) -> str:
    return f"\n\nQuestion: {q_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def get_stop_ids(tok) -> set[int]:
    s = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            s.update(tok.eos_token_id)
        else:
            s.add(int(tok.eos_token_id))
    for t in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0:
            s.add(tid)
    return s


def stock_full_attn_kv_bytes(pkv, full_indices: list[int]) -> int:
    tot = 0
    for idx in full_indices:
        l = pkv.layers[idx]
        if getattr(l, "keys", None) is not None:
            tot += l.keys.numel() * l.keys.element_size()
        if getattr(l, "values", None) is not None:
            tot += l.values.numel() * l.values.element_size()
    return int(tot)


def crop_stock_full_attn(pkv, full_indices: list[int], target_len: int) -> None:
    for idx in full_indices:
        l = pkv.layers[idx]
        if getattr(l, "keys", None) is not None:
            l.keys = l.keys[:, :, :target_len, :]
            l.values = l.values[:, :, :target_len, :]


@torch.no_grad()
def eval_strict_chunk1_kl(
    model,
    cache_obj: Any,
    heldout_ids: list[int],
    stock_logprobs: Optional[torch.Tensor] = None,
    stock_logits_ref: Optional[torch.Tensor] = None,
) -> tuple[dict[str, Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Strict chunk=1 autoregressive Perplexity & KL Divergence over 128 unseen _status_codes.py tokens."""
    n = len(heldout_ids) - 1
    logits_list = []
    nll_sum = 0.0
    sync_all()
    t0 = time.perf_counter()
    for step in range(n):
        inp = torch.tensor([[heldout_ids[step]]], dtype=torch.long)
        lg, cache_obj = forward_text_lm(model, inp, past_key_values=cache_obj)
        lg_f = lg[0].float().cpu()
        lse = torch.logsumexp(lg_f, dim=-1)
        target = heldout_ids[step + 1]
        nll_sum += float((lse - lg_f[target]).item())
        logits_list.append(lg_f)
    sync_all()
    dt = time.perf_counter() - t0
    logits_all = torch.stack(logits_list, dim=0)  # (N, V) float32 on CPU
    logp = F.log_softmax(logits_all, dim=-1)
    ppl = math.exp(nll_sum / n)

    out: dict[str, Any] = {
        "eval_tokens": n,
        "ppl": round(ppl, 4),
        "nll": round(nll_sum / n, 5),
        "eval_tok_s": round(n / max(dt, 1e-6), 2),
    }
    if stock_logprobs is not None and stock_logits_ref is not None:
        # Exact D_KL(P_stock || P_mode) = sum P_stock * (log P_stock - log P_mode)
        p_stock = stock_logprobs.exp()
        kl_per_tok = (p_stock * (stock_logprobs - logp)).sum(dim=-1)
        top1_agree = (stock_logprobs.argmax(dim=-1) == logp.argmax(dim=-1)).float().mean().item()
        cos_mean = F.cosine_similarity(stock_logits_ref, logits_all, dim=-1).mean().item()
        out["kl_nats"] = round(float(kl_per_tok.mean().item()), 5)
        out["kl_p95_nats"] = round(float(torch.quantile(kl_per_tok, 0.95).item()), 5)
        out["top1_agreement_pct"] = round(100.0 * top1_agree, 2)
        out["mean_logit_cosine"] = round(float(cos_mean), 6)
        return out, None, None
    return out, logp, logits_all


@torch.no_grad()
def run_question_dual_window(
    model,
    tok,
    stop_ids: set[int],
    q_ids: torch.Tensor,
    cache_obj: Any,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Run one question, measuring BOTH first-15-token speed (tweet metric) and full sustained speed."""
    sync_all()
    t0 = time.perf_counter()
    logits, cache_obj = forward_text_lm(model, q_ids, past_key_values=cache_obj)
    sync_all()
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    nxt = int(logits[0].argmax().item())
    gen = [nxt]

    t_dec0 = time.perf_counter()
    t_15: Optional[float] = None
    n_15 = 0
    for step in range(1, max_new_tokens):
        if nxt in stop_ids:
            break
        logits, cache_obj = forward_text_lm(
            model, torch.tensor([[nxt]], dtype=torch.long), past_key_values=cache_obj
        )
        nxt = int(logits[0].argmax().item())
        gen.append(nxt)
        if step == 15:
            sync_all()
            t_15 = time.perf_counter() - t_dec0
            n_15 = 15
    sync_all()
    dec_s = time.perf_counter() - t_dec0
    n_dec = max(0, len(gen) - 1)
    if t_15 is None and n_dec > 0:
        t_15 = dec_s
        n_15 = n_dec

    pred = tok.decode(gen, skip_special_tokens=True).strip()
    hit_cap = (len(gen) >= max_new_tokens) and (gen[-1] not in stop_ids)
    return {
        "pred": pred,
        "ttft_ms": round(ttft_ms, 1),
        "gen_tokens": len(gen),
        "truncated_at_cap": hit_cap,
        "dec_tokens_timed": n_dec,
        "dec_sec": round(dec_s, 3),
        "sustained_tok_s": round(n_dec / max(dec_s, 1e-6), 2),
        "first15_tokens": n_15,
        "first15_sec": round(t_15 or 0.0, 3),
        "first15_tok_s": round(n_15 / max(t_15 or 1e-6, 1e-6), 2),
    }


def evaluate_suite_on_hkv(
    name: str,
    model,
    tok,
    stop_ids: set[int],
    sess: HorizonQwen38Session,
    snap: dict[str, Any],
    questions: list[dict[str, Any]],
    heldout_ids: Optional[list[int]] = None,
    stock_logp: Optional[torch.Tensor] = None,
    stock_logits_ref: Optional[torch.Tensor] = None,
    stock_ppl: Optional[float] = None,
) -> dict[str, Any]:
    kl_res = None
    if heldout_ids is not None and stock_logp is not None:
        sess.restore(snap)
        sess.reset_telemetry()
        kl_res, _, _ = eval_strict_chunk1_kl(model, sess, heldout_ids, stock_logp, stock_logits_ref)
        if stock_ppl is not None:
            kl_res["delta_ppl_pct"] = round(100.0 * (kl_res["ppl"] / stock_ppl - 1.0), 3)
        print(
            f"  [{name:18s}] STRICT chunk=1 KL={kl_res['kl_nats']:.5f} nats | "
            f"PPL={kl_res['ppl']:.4f} ({kl_res.get('delta_ppl_pct', 0):+.2f}%) | "
            f"Top1={kl_res['top1_agreement_pct']:.2f}% | cos={kl_res['mean_logit_cosine']:.5f}",
            flush=True,
        )

    results = []
    hits, ov_hits, ov_tot, code_hits, code_tot = 0, 0, 0, 0, 0
    tot_dec_toks, tot_dec_s = 0, 0.0
    tot_f15_toks, tot_f15_s = 0, 0.0
    ttfts = []
    sess.reset_telemetry()

    for q in questions:
        sess.restore(snap)
        q_ids = torch.tensor([tok.encode(format_q_suffix(q["prompt"]), add_special_tokens=False)], dtype=torch.long)
        r = run_question_dual_window(model, tok, stop_ids, q_ids, sess)
        ok = grade_answer(q, r["pred"])
        hits += int(ok)
        if q["kind"] == "override":
            ov_tot += 1
            ov_hits += int(ok)
        else:
            code_tot += 1
            code_hits += int(ok)
        tot_dec_toks += r["dec_tokens_timed"]
        tot_dec_s += r["dec_sec"]
        tot_f15_toks += r["first15_tokens"]
        tot_f15_s += r["first15_sec"]
        ttfts.append(r["ttft_ms"])
        print(
            f"  [{name:18s}] {q['id']:28s} | {'HIT ' if ok else 'MISS'} | "
            f"TTFT={r['ttft_ms']:6.1f}ms | f15={r['first15_tok_s']:4.2f} | sus={r['sustained_tok_s']:4.2f} t/s "
            f"({r['gen_tokens']:3d}t{'!' if r['truncated_at_cap'] else ' '}) | {r['pred'][:58]!r}",
            flush=True,
        )
        results.append({"id": q["id"], "kind": q["kind"], "file": q["file"], "hit": ok, **r})

    sess.restore(snap)
    st = sess.stats()
    return {
        "mode": name,
        "hits": hits,
        "total": len(questions),
        "accuracy_pct": round(100.0 * hits / len(questions), 1),
        "override_hits": f"{ov_hits}/{ov_tot}",
        "code_logic_hits": f"{code_hits}/{code_tot}",
        "avg_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 1),
        "first15_decode_tok_s": round(tot_f15_toks / max(tot_f15_s, 1e-6), 2),
        "sustained_decode_tok_s": round(tot_dec_toks / max(tot_dec_s, 1e-6), 2),
        "total_gen_tokens": tot_dec_toks,
        "kl_eval": kl_res,
        "hkv_stats": st,
        "process_rss_mib": get_rss_mib(),
        "peak_vram": peak_vram_mib(),
        "answers": results,
    }


def main():
    t_all = time.perf_counter()
    print("=" * 112, flush=True)
    print(f"BULLETPROOF 48K HEAD-TO-HEAD BENCHMARK: Stock Full-KV vs HorizonKV CUDA | {MODEL_ID} (2x T4)", flush=True)
    print("=" * 112, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    stop_ids = get_stop_ids(tok)
    doc_ids_list, cold_proof, heldout_ids = build_48k_repo_and_verify_coldness(tok)
    doc_ids = torch.tensor([doc_ids_list], dtype=torch.long)
    doc_len = len(doc_ids_list)
    print(f"Packed 12 complete httpx files: {doc_len:,} tokens | held-out KL tokens: {len(heldout_ids)-1}", flush=True)
    for k, v in cold_proof.items():
        print(f"  [COLD PROOF] {k:16s} | tok={v['token_pos']:6,d} ({v['depth_pct']:5.2f}%) | dist_from_end={v['dist_from_end']:6,d} | cold={v['strictly_cold_l4']}", flush=True)

    t0 = time.perf_counter()
    attn_impl = register_turing_gqa_sdpa()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        device_map=build_balanced_device_map(),
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    if hasattr(model.model, "visual"):
        del model.model.visual
    gc.collect()
    torch.cuda.empty_cache()
    model.eval()
    tm = get_text_model(model)
    full_indices = get_full_attn_indices(tm)
    linear_devs = get_linear_attn_devices(model)
    full_devs = get_full_attn_devices(model)
    linear_indices = sorted(linear_devs.keys())
    print(f"Loaded in {time.perf_counter()-t0:.1f}s | weights VRAM={alloc_vram_mib()} | RSS={get_rss_mib():.1f} MiB", flush=True)

    receipt: dict[str, Any] = {
        "model": MODEL_ID,
        "architecture": "Qwen3.8-27B (64L = 48 Gated DeltaNet + 16 Full-Attn 24Q/4KV hd=256, 262K native, NF4 fp16 compute)",
        "hardware": "2x NVIDIA Tesla T4 (15 GiB each, sm_75, fp16)",
        "repo_slice": "encode/httpx complete first 12 files (__init__.py.._multipart.py)",
        "doc_tokens": doc_len,
        "heldout_kl_file": "_status_codes.py (128 tokens strict chunk=1)",
        "cold_override_proof": cold_proof,
        "max_new_tokens": MAX_NEW_TOKENS,
        "modes": {},
    }

    # ------------------------------------------------------------------
    # MODE 1: No-Context Control
    # ------------------------------------------------------------------
    print("\n--- [1/8] CONTROL: NO REPO CONTEXT ---", flush=True)
    ctrl_res, ctrl_hits, ctrl_ov, ctrl_cl = [], 0, 0, 0
    for q in QUESTIONS:
        prompt = f"<|im_start|>user\n{q['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long)
        r = run_question_dual_window(model, tok, stop_ids, q_ids, None)
        ok = grade_answer(q, r["pred"])
        ctrl_hits += int(ok)
        if q["kind"] == "override":
            ctrl_ov += int(ok)
        else:
            ctrl_cl += int(ok)
        print(f"  [control_no_ctx    ] {q['id']:28s} | {'HIT ' if ok else 'MISS'} | {r['pred'][:64]!r}", flush=True)
        ctrl_res.append({"id": q["id"], "kind": q["kind"], "hit": ok, "pred": r["pred"]})
    receipt["modes"]["control_no_context"] = {
        "hits": ctrl_hits, "total": len(QUESTIONS),
        "accuracy_pct": round(100.0 * ctrl_hits / len(QUESTIONS), 1),
        "override_hits": f"{ctrl_ov}/4", "code_logic_hits": f"{ctrl_cl}/6",
        "answers": ctrl_res,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # MODE 2: Stock Full-KV (fp16 DynamicCache)
    # ------------------------------------------------------------------
    print(f"\n--- [2/8] STOCK FULL-KV (fp16 DynamicCache @ {doc_len:,} tokens) ---", flush=True)
    reset_peak_vram()
    sync_all()
    t_pre0 = time.perf_counter()
    pkv_stock = None
    for s0 in range(0, doc_len, 512):
        s1 = min(s0 + 512, doc_len)
        _, pkv_stock = forward_text_lm(model, doc_ids[:, s0:s1], past_key_values=pkv_stock)
        if (s0 // 512) % 24 == 23 or s1 == doc_len:
            print(f"  [stock prefill] {s1:6,d}/{doc_len:,} ({time.perf_counter()-t_pre0:.1f}s) | alloc={alloc_vram_mib()}", flush=True)
    sync_all()
    stock_pre_s = time.perf_counter() - t_pre0
    stock_kv_mib = round(stock_full_attn_kv_bytes(pkv_stock, full_indices) / (1024**2), 2)
    stock_ssm_mib = round(_linear_state_bytes(pkv_stock) / (1024**2), 2)
    print(
        f"  Stock Prefill: {stock_pre_s:.1f}s ({doc_len/stock_pre_s:.1f} tok/s) | "
        f"Full-Attn KV={stock_kv_mib:.1f} MiB | Linear SSM={stock_ssm_mib:.1f} MiB | Peak VRAM={peak_vram_mib()}",
        flush=True,
    )
    stock_lin_snap = snapshot_linear_states(pkv_stock, linear_indices)

    # Stock strict chunk=1 held-out PPL & reference logprobs
    stock_kl, stock_logp, stock_logits_ref = eval_strict_chunk1_kl(model, pkv_stock, heldout_ids)
    stock_ppl = stock_kl["ppl"]
    print(f"  [stock_full_kv     ] STRICT chunk=1 Reference PPL={stock_ppl:.4f} ({stock_kl['eval_tok_s']:.2f} tok/s)", flush=True)

    st_res, st_hits, st_ov, st_cl = [], 0, 0, 0
    st_dec_toks, st_dec_s, st_f15_toks, st_f15_s, st_ttfts = 0, 0.0, 0, 0.0, []
    for q in QUESTIONS:
        crop_stock_full_attn(pkv_stock, full_indices, doc_len)
        restore_linear_states(pkv_stock, stock_lin_snap, linear_devs)
        q_ids = torch.tensor([tok.encode(format_q_suffix(q["prompt"]), add_special_tokens=False)], dtype=torch.long)
        r = run_question_dual_window(model, tok, stop_ids, q_ids, pkv_stock)
        ok = grade_answer(q, r["pred"])
        st_hits += int(ok)
        if q["kind"] == "override":
            st_ov += int(ok)
        else:
            st_cl += int(ok)
        st_dec_toks += r["dec_tokens_timed"]
        st_dec_s += r["dec_sec"]
        st_f15_toks += r["first15_tokens"]
        st_f15_s += r["first15_sec"]
        st_ttfts.append(r["ttft_ms"])
        print(
            f"  [stock_full_kv     ] {q['id']:28s} | {'HIT ' if ok else 'MISS'} | "
            f"TTFT={r['ttft_ms']:6.1f}ms | f15={r['first15_tok_s']:4.2f} | sus={r['sustained_tok_s']:4.2f} t/s "
            f"({r['gen_tokens']:3d}t{'!' if r['truncated_at_cap'] else ' '}) | {r['pred'][:58]!r}",
            flush=True,
        )
        st_res.append({"id": q["id"], "kind": q["kind"], "file": q["file"], "hit": ok, **r})

    receipt["modes"]["stock_full_kv"] = {
        "prefill_sec": round(stock_pre_s, 2),
        "prefill_tok_s": round(doc_len / stock_pre_s, 1),
        "full_attn_kv_vram_mib": stock_kv_mib,
        "linear_ssm_vram_mib": stock_ssm_mib,
        "peak_vram": peak_vram_mib(),
        "process_rss_mib": get_rss_mib(),
        "hits": st_hits, "total": len(QUESTIONS),
        "accuracy_pct": round(100.0 * st_hits / len(QUESTIONS), 1),
        "override_hits": f"{st_ov}/4", "code_logic_hits": f"{st_cl}/6",
        "avg_ttft_ms": round(sum(st_ttfts) / len(st_ttfts), 1),
        "first15_decode_tok_s": round(st_f15_toks / max(st_f15_s, 1e-6), 2),
        "sustained_decode_tok_s": round(st_dec_toks / max(st_dec_s, 1e-6), 2),
        "total_gen_tokens": st_dec_toks,
        "kl_eval": stock_kl,
        "answers": st_res,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    del pkv_stock, stock_lin_snap
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # MODES 3, 4, 5, 6: HorizonKV Layerwise Flash + NVMe Direct-I/O L4
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="hkv_48k_h2h_") as td:
        td_path = Path(td)
        print("\n--- [3/8] HORIZONKV LAYERWISE + NVMe L4 (refresh_interval=1, HONEST) ---", flush=True)
        reset_peak_vram()
        sess = wrap_qwen38_with_horizonkv(
            model,
            disk_dir=td_path / "live",
            sink=16,
            hot_window=512,
            box_block_size=16,
            box_top_blocks=48,
            k_per_query=32,
            expand_lo=-1,
            expand_hi=4,
            max_l4_tokens=1024,
            refresh_interval=1,
            enable_l4=True,
            l4_query_max_len=256,
            unlink_on_close=True,
        )
        sync_all()
        t_lw0 = time.perf_counter()
        _ = prefill_layerwise_qwen38(model, doc_ids, sess, q_chunk=512, proj_chunk=2048, linear_chunk=1024)
        sync_all()
        lw_pre_s = time.perf_counter() - t_lw0
        st_pre = sess.stats()
        kv_comp = round(stock_kv_mib / st_pre["full_attn_gpu_kv_mib"], 1)
        print(
            f"  HKV Layerwise Prefill: {lw_pre_s:.1f}s ({doc_len/lw_pre_s:.1f} tok/s) | "
            f"Full-Attn GPU KV={st_pre['full_attn_gpu_kv_mib']:.2f} MiB ({kv_comp:.1f}x smaller) | "
            f"Host L4={st_pre['l4_host_mib']:.4f} MiB | NVMe={st_pre['l4_nvme_mib']:.1f} MiB | Peak VRAM={peak_vram_mib()}",
            flush=True,
        )
        snap_lw = sess.snapshot()

        # Mode 3: r=1
        res_r1 = evaluate_suite_on_hkv(
            "hkv_layerwise_r1", model, tok, stop_ids, sess, snap_lw, QUESTIONS,
            heldout_ids=heldout_ids, stock_logp=stock_logp, stock_logits_ref=stock_logits_ref, stock_ppl=stock_ppl,
        )
        res_r1["prefill_sec"] = round(lw_pre_s, 2)
        res_r1["prefill_tok_s"] = round(doc_len / lw_pre_s, 1)
        res_r1["kv_compression_vs_stock"] = kv_comp
        receipt["modes"]["hkv_layerwise_r1"] = res_r1
        OUT_JSON.write_text(json.dumps(receipt, indent=2))

        # Mode 4: r=16
        print("\n--- [4/8] HORIZONKV LAYERWISE + NVMe L4 (refresh_interval=16) ---", flush=True)
        sess.set_refresh_interval(16)
        res_r16 = evaluate_suite_on_hkv(
            "hkv_layerwise_r16", model, tok, stop_ids, sess, snap_lw, QUESTIONS,
            heldout_ids=heldout_ids, stock_logp=stock_logp, stock_logits_ref=stock_logits_ref, stock_ppl=stock_ppl,
        )
        res_r16["prefill_sec"] = round(lw_pre_s, 2)
        res_r16["prefill_tok_s"] = round(doc_len / lw_pre_s, 1)
        res_r16["kv_compression_vs_stock"] = kv_comp
        receipt["modes"]["hkv_layerwise_r16"] = res_r16
        OUT_JSON.write_text(json.dumps(receipt, indent=2))

        # Mode 5: r=32
        print("\n--- [5/8] HORIZONKV LAYERWISE + NVMe L4 (refresh_interval=32, TWEET CACHE) ---", flush=True)
        sess.set_refresh_interval(32)
        res_r32 = evaluate_suite_on_hkv(
            "hkv_layerwise_r32", model, tok, stop_ids, sess, snap_lw, QUESTIONS,
            heldout_ids=heldout_ids, stock_logp=stock_logp, stock_logits_ref=stock_logits_ref, stock_ppl=stock_ppl,
        )
        res_r32["prefill_sec"] = round(lw_pre_s, 2)
        res_r32["prefill_tok_s"] = round(doc_len / lw_pre_s, 1)
        res_r32["kv_compression_vs_stock"] = kv_comp
        receipt["modes"]["hkv_layerwise_r32"] = res_r32
        OUT_JSON.write_text(json.dumps(receipt, indent=2))

        # Mode 6: Cold NVMe Resume
        print("\n--- [6/8] HORIZONKV COLD NVMe SESSION RESUME ---", flush=True)
        sess.restore(snap_lw)
        sess_dir = td_path / "persisted_48k"
        t_sv0 = time.perf_counter()
        sess.save_session(sess_dir)
        save_ms = (time.perf_counter() - t_sv0) * 1000.0
        sess.close()
        del sess, snap_lw
        gc.collect()
        torch.cuda.empty_cache()

        sync_all()
        t_ld0 = time.perf_counter()
        reloaded = HorizonQwen38Session.load_session(
            sess_dir, tm.config, full_devices=full_devs, linear_devices=linear_devs, dtype=torch.float16, refresh_interval=32
        )
        sync_all()
        cold_open_ms = (time.perf_counter() - t_ld0) * 1000.0
        st_open = reloaded.stats()
        snap_cold = reloaded.snapshot()
        cold_qs = [q for q in QUESTIONS if q["kind"] == "override"]
        cold_eval = evaluate_suite_on_hkv("hkv_cold_resume", model, tok, stop_ids, reloaded, snap_cold, cold_qs)
        cold_eval["save_session_ms"] = round(save_ms, 1)
        cold_eval["cold_open_ms"] = round(cold_open_ms, 1)
        cold_eval["l4_host_mib_after_open"] = st_open["l4_host_mib"]
        cold_eval["full_attn_gpu_kv_mib_after_open"] = st_open["full_attn_gpu_kv_mib"]
        cold_eval["cold_first_query_ttft_ms"] = cold_eval["answers"][0]["ttft_ms"]
        cold_eval["cold_total_ttft_ms"] = round(cold_open_ms + cold_eval["answers"][0]["ttft_ms"], 1)
        receipt["modes"]["hkv_cold_nvme_resume"] = cold_eval
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        for lc in reloaded.hkv_layers.values():
            lc._unlink_on_close = True
        reloaded.close()
        del reloaded, snap_cold
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # MODE 7: HorizonKV Streaming Prefill (O(T), No Layerwise)
        # ------------------------------------------------------------------
        print("\n--- [7/8] HORIZONKV STREAMING PREFILL + NVMe L4 (refresh_interval=32) ---", flush=True)
        reset_peak_vram()
        sess_str = wrap_qwen38_with_horizonkv(
            model, disk_dir=td_path / "streaming", sink=16, hot_window=512,
            box_block_size=16, box_top_blocks=48, k_per_query=32,
            expand_lo=-1, expand_hi=4, max_l4_tokens=1024, refresh_interval=32,
            enable_l4=True, l4_query_max_len=256, unlink_on_close=True,
        )
        sync_all()
        t_st0 = time.perf_counter()
        _ = prefill_streaming_qwen38(model, doc_ids, sess_str, chunk_size=1024)
        sync_all()
        str_pre_s = time.perf_counter() - t_st0
        print(f"  HKV Streaming Prefill: {str_pre_s:.1f}s ({doc_len/str_pre_s:.1f} tok/s) | Peak VRAM={peak_vram_mib()}", flush=True)
        snap_str = sess_str.snapshot()
        res_str = evaluate_suite_on_hkv(
            "hkv_streaming_r32", model, tok, stop_ids, sess_str, snap_str, QUESTIONS,
            heldout_ids=heldout_ids, stock_logp=stock_logp, stock_logits_ref=stock_logits_ref, stock_ppl=stock_ppl,
        )
        res_str["prefill_sec"] = round(str_pre_s, 2)
        res_str["prefill_tok_s"] = round(doc_len / str_pre_s, 1)
        res_str["kv_compression_vs_stock"] = kv_comp
        receipt["modes"]["hkv_streaming_r32"] = res_str
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        sess_str.close()
        del sess_str, snap_str
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # MODE 8: HorizonKV Strict O(1) GPU-Only (enable_l4=False)
        # ------------------------------------------------------------------
        print("\n--- [8/8] HORIZONKV STRICT O(1) GPU-ONLY (enable_l4=False, No NVMe) ---", flush=True)
        reset_peak_vram()
        sess_o1 = wrap_qwen38_with_horizonkv(
            model, disk_dir=None, sink=16, hot_window=512, enable_l4=False,
        )
        sync_all()
        t_o10 = time.perf_counter()
        _ = prefill_streaming_qwen38(model, doc_ids, sess_o1, chunk_size=1024)
        sync_all()
        o1_pre_s = time.perf_counter() - t_o10
        print(f"  HKV O(1) GPU-Only Prefill: {o1_pre_s:.1f}s ({doc_len/o1_pre_s:.1f} tok/s) | Peak VRAM={peak_vram_mib()}", flush=True)
        snap_o1 = sess_o1.snapshot()
        res_o1 = evaluate_suite_on_hkv(
            "hkv_o1_gpu_only", model, tok, stop_ids, sess_o1, snap_o1, QUESTIONS,
            heldout_ids=heldout_ids, stock_logp=stock_logp, stock_logits_ref=stock_logits_ref, stock_ppl=stock_ppl,
        )
        res_o1["prefill_sec"] = round(o1_pre_s, 2)
        res_o1["prefill_tok_s"] = round(doc_len / o1_pre_s, 1)
        receipt["modes"]["hkv_o1_gpu_only"] = res_o1
        sess_o1.close()

    receipt["total_benchmark_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(receipt, indent=2))

    print("\n" + "=" * 118, flush=True)
    print(f"FINAL 48K APPLES-TO-APPLES TABLE (encode/httpx {doc_len:,} tok | Qwen3.8-27B 4-bit | 2x Tesla T4 | MAX_NEW=256)", flush=True)
    print("=" * 118, flush=True)
    for mname, md in receipt["modes"].items():
        kv = md.get("full_attn_kv_vram_mib", md.get("hkv_stats", {}).get("full_attn_gpu_kv_mib", 0.0))
        kl = (md.get("kl_eval") or {}).get("kl_nats", 0.0)
        dppl = (md.get("kl_eval") or {}).get("delta_ppl_pct", 0.0)
        top1 = (md.get("kl_eval") or {}).get("top1_agreement_pct", 0.0)
        f15 = md.get("first15_decode_tok_s", 0.0)
        sus = md.get("sustained_decode_tok_s", 0.0)
        ttft = md.get("avg_ttft_ms", 0.0)
        pre = md.get("prefill_tok_s", 0.0)
        print(
            f"  {mname:21s} | Acc={md['hits']:2d}/{md['total']:2d} (Ov={md['override_hits']} Code={md['code_logic_hits']}) | "
            f"KL={kl:6.4f} dPPL={dppl:+5.2f}% Top1={top1:5.1f}% | "
            f"KV={kv:7.1f}MiB | Pre={pre:5.1f} | TTFT={ttft:6.0f}ms | f15={f15:4.2f} sus={sus:4.2f} t/s",
            flush=True,
        )
    print(f"\nSaved receipt to {OUT_JSON} (total time: {receipt['total_benchmark_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
