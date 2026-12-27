#!/usr/bin/env python3
"""Raw-Code 48K Strict chunk=1 Perplexity & KL Divergence Addendum (No Chat Tags).

Eliminates the open-chat-turn PPL distortion (where an instruct model expects `<|im_end|>`
inside an open `<|im_start|>user` block) by feeding raw Python repository files directly and
evaluating strict chunk=1 next-token NLL, Perplexity, KL Divergence (nats), Top-1 agreement,
and mean logit cosine over 256 unseen tokens of `_status_codes.py` on Qwen3.8-27B (2x T4).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

sys.path.insert(0, "/kaggle/working")
from horizonkv_qwen38_cuda import (
    forward_text_lm,
    get_full_attn_indices,
    get_linear_attn_devices,
    get_text_model,
    prefill_layerwise_qwen38,
    prefill_streaming_qwen38,
    register_turing_gqa_sdpa,
    wrap_qwen38_with_horizonkv,
)

MODEL_ID = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
REPO_ROOT = Path("/tmp/bench_repos/httpx/httpx")
OUT_JSON = Path("/kaggle/working/bench_48k_raw_ppl_qwen38.json")
KL_EVAL_TOKENS = 256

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


@torch.no_grad()
def eval_strict_chunk1(
    model,
    cache_obj: Any,
    heldout_ids: list[int],
    stock_logp: Optional[torch.Tensor] = None,
    stock_logits_ref: Optional[torch.Tensor] = None,
    stock_ppl: Optional[float] = None,
) -> tuple[dict[str, Any], Optional[torch.Tensor], Optional[torch.Tensor]]:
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
        nll_sum += float((lse - lg_f[heldout_ids[step + 1]]).item())
        logits_list.append(lg_f)
    sync_all()
    dt = time.perf_counter() - t0
    logits_all = torch.stack(logits_list, dim=0)
    logp = F.log_softmax(logits_all, dim=-1)
    ppl = math.exp(nll_sum / n)

    res: dict[str, Any] = {
        "eval_tokens": n,
        "ppl": round(ppl, 4),
        "nll": round(nll_sum / n, 5),
        "eval_tok_s": round(n / max(dt, 1e-6), 2),
    }
    if stock_logp is not None and stock_logits_ref is not None:
        p_s = stock_logp.exp()
        kl_tok = (p_s * (stock_logp - logp)).sum(dim=-1)
        top1 = (stock_logp.argmax(dim=-1) == logp.argmax(dim=-1)).float().mean().item()
        cos_m = F.cosine_similarity(stock_logits_ref, logits_all, dim=-1).mean().item()
        res["kl_nats"] = round(float(kl_tok.mean().item()), 5)
        res["kl_median_nats"] = round(float(torch.median(kl_tok).item()), 5)
        res["kl_p95_nats"] = round(float(torch.quantile(kl_tok, 0.95).item()), 5)
        res["top1_agreement_pct"] = round(100.0 * top1, 2)
        res["mean_logit_cosine"] = round(float(cos_m), 6)
        if stock_ppl is not None:
            res["delta_ppl_pct"] = round(100.0 * (ppl / stock_ppl - 1.0), 3)
        return res, None, None
    return res, logp, logits_all


def main():
    t_all = time.perf_counter()
    print("=" * 100, flush=True)
    print(f"RAW-CODE 48K STRICT CHUNK=1 PPL & KL ADDENDUM (No Chat Tags, N={KL_EVAL_TOKENS}) | {MODEL_ID}", flush=True)
    print("=" * 100, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    raw_doc = "".join(
        f"# ===== FILE: {rel} =====\n" + (REPO_ROOT / rel).read_text(errors="ignore") + "\n\n"
        for rel in SLICE_FILES
    )
    doc_ids_list = tok.encode(raw_doc, add_special_tokens=False)
    doc_ids = torch.tensor([doc_ids_list], dtype=torch.long)
    doc_len = len(doc_ids_list)

    held_raw = "# ===== FILE: _status_codes.py =====\n" + (REPO_ROOT / "_status_codes.py").read_text(errors="ignore")
    heldout_ids = tok.encode(held_raw, add_special_tokens=False)[: KL_EVAL_TOKENS + 1]
    print(f"Raw Python context: {doc_len:,} tokens | held-out _status_codes.py: {len(heldout_ids)-1} tokens", flush=True)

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

    receipt: dict[str, Any] = {
        "model": MODEL_ID,
        "context_type": "raw_python_code_no_chat_tags",
        "doc_tokens": doc_len,
        "heldout_file": "_status_codes.py",
        "eval_tokens": KL_EVAL_TOKENS,
        "modes": {},
    }

    # 1. Stock Full-KV
    print("\n--- [1/6] STOCK FULL-KV (fp16) ---", flush=True)
    pkv = None
    t0 = time.perf_counter()
    for s0 in range(0, doc_len, 512):
        _, pkv = forward_text_lm(model, doc_ids[:, s0 : min(s0 + 512, doc_len)], past_key_values=pkv)
    sync_all()
    print(f"  Stock prefill: {time.perf_counter()-t0:.1f}s", flush=True)
    st_res, stock_logp, stock_logits_ref = eval_strict_chunk1(model, pkv, heldout_ids)
    stock_ppl = st_res["ppl"]
    receipt["modes"]["stock_full_kv"] = st_res
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    print(f"  [stock_full_kv    ] PPL={st_res['ppl']:.4f} | NLL={st_res['nll']:.5f} | {st_res['eval_tok_s']:.2f} t/s", flush=True)
    del pkv
    gc.collect()
    torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(prefix="hkv_raw_ppl_") as td:
        td_p = Path(td)
        # 2-4. HKV Layerwise r=1, r=16, r=32
        print("\n--- [2-4/6] HORIZONKV LAYERWISE + NVMe L4 (r=1, r=16, r=32) ---", flush=True)
        sess = wrap_qwen38_with_horizonkv(
            model, disk_dir=td_p / "lw", sink=16, hot_window=512,
            box_block_size=16, box_top_blocks=48, k_per_query=32,
            expand_lo=-1, expand_hi=4, max_l4_tokens=1024,
            refresh_interval=1, enable_l4=True, l4_query_max_len=256, unlink_on_close=True,
        )
        t1 = time.perf_counter()
        _ = prefill_layerwise_qwen38(model, doc_ids, sess, q_chunk=512, proj_chunk=2048, linear_chunk=1024)
        sync_all()
        print(f"  HKV Layerwise prefill: {time.perf_counter()-t1:.1f}s", flush=True)
        snap = sess.snapshot()

        for r_int in [1, 16, 32]:
            sess.set_refresh_interval(r_int)
            sess.restore(snap)
            sess.reset_telemetry()
            r_res, _, _ = eval_strict_chunk1(model, sess, heldout_ids, stock_logp, stock_logits_ref, stock_ppl)
            r_res["hkv_stats"] = sess.stats()
            key = f"hkv_layerwise_r{r_int}"
            receipt["modes"][key] = r_res
            OUT_JSON.write_text(json.dumps(receipt, indent=2))
            print(
                f"  [{key:17s}] PPL={r_res['ppl']:.4f} ({r_res['delta_ppl_pct']:+.2f}%) | "
                f"KL={r_res['kl_nats']:.5f} (med={r_res['kl_median_nats']:.5f}, p95={r_res['kl_p95_nats']:.5f}) | "
                f"Top1={r_res['top1_agreement_pct']:.2f}% | cos={r_res['mean_logit_cosine']:.5f} | {r_res['eval_tok_s']:.2f} t/s",
                flush=True,
            )
        sess.close()
        del sess, snap
        gc.collect()
        torch.cuda.empty_cache()

        # 5. HKV Streaming r=32
        print("\n--- [5/6] HORIZONKV STREAMING + NVMe L4 (r=32) ---", flush=True)
        sess_s = wrap_qwen38_with_horizonkv(
            model, disk_dir=td_p / "str", sink=16, hot_window=512,
            box_block_size=16, box_top_blocks=48, k_per_query=32,
            expand_lo=-1, expand_hi=4, max_l4_tokens=1024,
            refresh_interval=32, enable_l4=True, l4_query_max_len=256, unlink_on_close=True,
        )
        _ = prefill_streaming_qwen38(model, doc_ids, sess_s, chunk_size=1024)
        sess_s.reset_telemetry()
        s_res, _, _ = eval_strict_chunk1(model, sess_s, heldout_ids, stock_logp, stock_logits_ref, stock_ppl)
        s_res["hkv_stats"] = sess_s.stats()
        receipt["modes"]["hkv_streaming_r32"] = s_res
        OUT_JSON.write_text(json.dumps(receipt, indent=2))
        print(
            f"  [hkv_streaming_r32] PPL={s_res['ppl']:.4f} ({s_res['delta_ppl_pct']:+.2f}%) | "
            f"KL={s_res['kl_nats']:.5f} | Top1={s_res['top1_agreement_pct']:.2f}% | cos={s_res['mean_logit_cosine']:.5f}",
            flush=True,
        )
        sess_s.close()
        del sess_s
        gc.collect()
        torch.cuda.empty_cache()

        # 6. HKV Strict O(1) GPU-Only
        print("\n--- [6/6] HORIZONKV STRICT O(1) GPU-ONLY (enable_l4=False) ---", flush=True)
        sess_o = wrap_qwen38_with_horizonkv(model, disk_dir=None, sink=16, hot_window=512, enable_l4=False)
        _ = prefill_streaming_qwen38(model, doc_ids, sess_o, chunk_size=1024)
        o_res, _, _ = eval_strict_chunk1(model, sess_o, heldout_ids, stock_logp, stock_logits_ref, stock_ppl)
        receipt["modes"]["hkv_o1_gpu_only"] = o_res
        print(
            f"  [hkv_o1_gpu_only  ] PPL={o_res['ppl']:.4f} ({o_res['delta_ppl_pct']:+.2f}%) | "
            f"KL={o_res['kl_nats']:.5f} | Top1={o_res['top1_agreement_pct']:.2f}% | cos={o_res['mean_logit_cosine']:.5f}",
            flush=True,
        )
        sess_o.close()

    receipt["total_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved raw-code PPL/KL receipt to {OUT_JSON} ({receipt['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
