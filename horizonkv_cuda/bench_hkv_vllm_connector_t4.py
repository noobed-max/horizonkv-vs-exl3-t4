#!/usr/bin/env python3
"""Live NVIDIA CUDA (Tesla T4, sm_75) Audit of ashhart/HKV v0.4.1:
  1. `horizonkv.vllm_connector.HorizonKVConnector` (both `full_restore` and `dc_box_demand`)
     with real CUDA fp16/bf16 paged KV tensors at DeepSeek-V2-Lite geometry (27 layers, d_c=512, d_pe=64)
     across 16K, 64K, and 131K tokens.
  2. `horizonkv.flash_decode_cuda` (newly merged `csrc/flash_decode_int8.cu` Split-K INT8 kernel on sm_75).

Saves full JSON receipt to /kaggle/working/bench_hkv_vllm_connector_t4.json.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, "/tmp/HKV")

OUT_JSON = Path("/kaggle/working/bench_hkv_vllm_connector_t4.json")


@dataclass
class MockRequest:
    request_id: str
    prompt_token_ids: list[int]
    kv_transfer_params: dict[str, str] = field(default_factory=dict)


@dataclass
class MockBlocks:
    block_ids: list[int]

    def get_block_ids(self) -> tuple[list[int]]:
        return (self.block_ids,)


def get_rss_mib() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
    return round(float(out) / 1024.0, 1)


def vram_mib() -> float:
    return round(torch.cuda.memory_allocated(0) / (1024**2), 2)


def peak_vram_mib() -> float:
    return round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)


def test_flash_decode_sm75() -> dict[str, Any]:
    print("\n=== [1/3] AUDIT: horizonkv.flash_decode_cuda (csrc/flash_decode_int8.cu on sm_75) ===", flush=True)
    res: dict[str, Any] = {}
    try:
        import horizonkv.flash_decode_cuda as fdc

        t0 = time.perf_counter()
        has_ext = fdc.has_native_flash_decode_ext()
        res["compile_sec"] = round(time.perf_counter() - t0, 2)
        res["has_native_ext"] = bool(has_ext)
        print(f"  has_native_flash_decode_ext={has_ext} (compile={res['compile_sec']}s)", flush=True)

        # Benchmark head_dim=128 (supported) vs head_dim=256 (Qwen3.8-27B — check fallback!)
        for hd, nq, nkv, n_act in [(128, 32, 8, 1024), (128, 32, 8, 2048), (256, 24, 4, 1024)]:
            torch.manual_seed(42)
            q = torch.randn((nq, hd), device="cuda:0", dtype=torch.float16)
            k_q = torch.randint(-127, 127, (n_act, nkv, hd), device="cuda:0", dtype=torch.int8)
            v_q = torch.randint(-127, 127, (n_act, nkv, hd), device="cuda:0", dtype=torch.int8)
            k_sc = torch.rand((n_act, nkv), device="cuda:0", dtype=torch.float16) * 0.05 + 0.01
            v_sc = torch.rand((n_act, nkv), device="cuda:0", dtype=torch.float16) * 0.05 + 0.01

            ref = fdc.flash_decode_int8_reference(q, k_q, v_q, k_sc, v_sc)
            out = fdc.flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc)
            max_diff = float((out.float() - ref.float()).abs().max().item())

            # Warmup & time 200 iters
            for _ in range(20):
                _ = fdc.flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc)
            torch.cuda.synchronize(0)
            t1 = time.perf_counter()
            for _ in range(200):
                _ = fdc.flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc)
            torch.cuda.synchronize(0)
            us = ((time.perf_counter() - t1) / 200.0) * 1e6

            # Compare vs fp32 reference timing
            for _ in range(10):
                _ = fdc.flash_decode_int8_reference(q, k_q, v_q, k_sc, v_sc)
            torch.cuda.synchronize(0)
            t2 = time.perf_counter()
            for _ in range(50):
                _ = fdc.flash_decode_int8_reference(q, k_q, v_q, k_sc, v_sc)
            torch.cuda.synchronize(0)
            ref_us = ((time.perf_counter() - t2) / 50.0) * 1e6

            key = f"hd{hd}_q{nq}_kv{nkv}_n{n_act}"
            res[key] = {
                "max_abs_diff": round(max_diff, 6),
                "cuda_us": round(us, 1),
                "ref_us": round(ref_us, 1),
                "speedup_x": round(ref_us / max(us, 1e-3), 2),
            }
            print(
                f"  {key:20s} | cuda={us:7.1f}us vs ref={ref_us:8.1f}us ({ref_us/max(us,1e-3):5.2f}x) | max_diff={max_diff:.6f}",
                flush=True,
            )
    except Exception as e:
        import traceback
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-1000:]
        print(f"  ERROR: {res['error']}", flush=True)
    return res


def bench_vllm_connector_cuda(num_tokens: int, num_layers: int) -> dict[str, Any]:
    from horizonkv.vllm_connector import (
        HAS_VLLM,
        HorizonKVConnector,
        HorizonKVConnectorConfig,
        KVConnectorRole,
    )

    d_c, d_pe = 512, 64  # Exact DeepSeek-V2 / V3 / V2-Lite MLA latent dims!
    latent_dim = d_c + d_pe  # 576
    block_size = 16
    assert num_tokens % block_size == 0
    num_blocks = num_tokens // block_size
    layer_names = [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]
    token_ids = list(range(10000, 10000 + num_tokens))

    print(
        f"\n--- vLLM Connector CUDA Bench: T={num_tokens:,} x {num_layers} MLA layers "
        f"(d_c={d_c}, d_pe={d_pe}, fp16 on Tesla T4) | HAS_VLLM={HAS_VLLM} ---",
        flush=True,
    )

    rec: dict[str, Any] = {
        "num_tokens": num_tokens,
        "num_layers": num_layers,
        "latent_dim": latent_dim,
        "dtype": "float16",
        "has_vllm_installed": HAS_VLLM,
    }

    with tempfile.TemporaryDirectory(prefix=f"hkv_vllm_{num_tokens}_") as td:
        nvme_dir = Path(td) / "store"
        # ---- 1. SAVE LIFECYCLE (chunked streaming from CUDA -> NVMe) ----
        cfg_save = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=num_layers,
            box_block_size=16,
            box_top_blocks=64,
            top_tokens=256,
            hot_window=512,
            sink=16,
            mode="full_restore",
            device="cuda:0",
            dtype=torch.float16,
            box_scan_device="cuda:0",
            score_device="cuda:0",
            vllm_block_size=block_size,
            model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
        )

        # Plant a strong synthetic needle at ~30% depth across every layer so we verify exact recall!
        torch.manual_seed(777)
        needle_pos = (num_tokens // 3 // 16) * 16 + 7  # strictly inside cold L4!
        needle_c = torch.randn((d_c,), device="cuda:0", dtype=torch.float16)
        needle_c = needle_c / needle_c.norm() * (d_c ** 0.5) * 2.0
        needle_pe = torch.randn((d_pe,), device="cuda:0", dtype=torch.float16)
        needle_pe = needle_pe / needle_pe.norm() * (d_pe ** 0.5) * 2.0

        torch.cuda.reset_peak_memory_stats(0)
        t_save0 = time.perf_counter()
        with HorizonKVConnector(cfg_save, role=KVConnectorRole.WORKER) as conn:
            conn.schedule_save("req-save", token_ids, session_id="sess-t4")
            meta = conn.build_connector_meta(scheduler_output=None)
            conn.bind_connector_metadata(meta)

            chunk = 4096
            for s0 in range(0, num_tokens, chunk):
                s1 = min(s0 + chunk, num_tokens)
                clen = s1 - s0
                c_chunk = torch.randn((clen, d_c), device="cuda:0", dtype=torch.float16)
                pe_chunk = torch.randn((clen, d_pe), device="cuda:0", dtype=torch.float16)
                if s0 <= needle_pos < s1:
                    c_chunk[needle_pos - s0] = needle_c
                    pe_chunk[needle_pos - s0] = needle_pe
                for lname in layer_names:
                    conn.save_kv_layer(lname, (c_chunk, pe_chunk), attn_metadata={"request_id": "req-save"})
            save_tel = conn.wait_for_save()
            conn.clear_connector_metadata()
        torch.cuda.synchronize(0)
        save_wall_s = time.perf_counter() - t_save0
        rec["save"] = {
            "wall_sec": round(save_wall_s, 3),
            "save_tok_s": round(num_tokens / max(save_wall_s, 1e-6), 1),
            "host_bytes": int(save_tel["host_bytes"]),
            "nvme_mib": round(save_tel["nvme_bytes"] / (1024**2), 2),
            "dense_fp16_kv_mib": round(num_tokens * num_layers * latent_dim * 2 / (1024**2), 2),
            "peak_vram_mib": peak_vram_mib(),
            "rss_mib": get_rss_mib(),
        }
        print(
            f"  [SAVE] {save_wall_s:.2f}s ({num_tokens/save_wall_s:,.0f} tok/s) | "
            f"HostRAM={save_tel['host_bytes']} B | NVMe={rec['save']['nvme_mib']:.1f} MiB "
            f"(vs dense fp16 {rec['save']['dense_fp16_kv_mib']:.1f} MiB) | PeakVRAM={rec['save']['peak_vram_mib']:.1f} MiB",
            flush=True,
        )

        # ---- 2. LOAD MODE A: `full_restore` (standard vLLM paged KV tensor reload) ----
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        cfg_full = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=num_layers,
            box_block_size=16,
            hot_window=512,
            sink=16,
            mode="full_restore",
            device="cuda:0",
            dtype=torch.float16,
            vllm_block_size=block_size,
            model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
        )
        # Allocate standard vLLM paged KV cache on GPU: (num_blocks, block_size, latent_dim) per layer
        t_alloc0 = time.perf_counter()
        kv_caches = {
            lname: torch.zeros((num_blocks, block_size, latent_dim), device="cuda:0", dtype=torch.float16)
            for lname in layer_names
        }
        torch.cuda.synchronize(0)
        vram_full_kv = vram_mib()
        req = MockRequest("req-load-full", token_ids)
        with HorizonKVConnector(cfg_full, role=KVConnectorRole.WORKER) as conn:
            matched, is_async = conn.get_num_new_matched_tokens(req, num_computed_tokens=0)
            conn.update_state_after_alloc(req, MockBlocks(list(range(num_blocks))), num_external_tokens=matched)
            meta = conn.build_connector_meta(scheduler_output=None)
            conn.bind_connector_metadata(meta)

            torch.cuda.synchronize(0)
            t_ld0 = time.perf_counter()
            conn.start_load_kv({"kv_caches": kv_caches})
            for lname in layer_names:
                conn.wait_for_layer_load(lname)
            torch.cuda.synchronize(0)
            load_full_s = time.perf_counter() - t_ld0
            conn.clear_connector_metadata()

        # Verify restored needle cosine similarity in vLLM's paged GPU buffer!
        nb_i, bo_i = needle_pos // block_size, needle_pos % block_size
        restored_c = kv_caches[layer_names[0]][nb_i, bo_i, :d_c].float()
        needle_cos = float(torch.nn.functional.cosine_similarity(restored_c.unsqueeze(0), needle_c.float().unsqueeze(0)).item())
        rec["full_restore"] = {
            "matched_tokens": int(matched),
            "load_sec": round(load_full_s, 3),
            "effective_gb_s": round((rec["save"]["dense_fp16_kv_mib"] / 1024.0) / max(load_full_s, 1e-6), 2),
            "gpu_kv_vram_mib": vram_full_kv,
            "peak_vram_mib": peak_vram_mib(),
            "needle_int8_cosine": round(needle_cos, 6),
        }
        print(
            f"  [FULL_RESTORE] matched={matched:,} | load={load_full_s:.3f}s "
            f"({rec['full_restore']['effective_gb_s']:.2f} GiB/s) | GPU_KV_VRAM={vram_full_kv:.1f} MiB (DENSE!) | "
            f"needle_cos={needle_cos:.5f}",
            flush=True,
        )
        del kv_caches
        gc.collect()
        torch.cuda.empty_cache()

        # ---- 3. LOAD MODE B: `dc_box_demand` (O(1) GPU VRAM + NVMe DC-Box lookup on CUDA!) ----
        torch.cuda.reset_peak_memory_stats(0)
        cfg_dem = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=num_layers,
            box_block_size=16,
            box_top_blocks=64,
            top_tokens=256,
            hot_window=512,
            sink=16,
            mode="dc_box_demand",
            allow_external_demand_attention=True,
            device="cuda:0",
            dtype=torch.float16,
            box_scan_device="cuda:0",
            score_device="cuda:0",
            vllm_block_size=block_size,
            model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
        )
        req_d = MockRequest("req-load-demand", token_ids)
        # Single-token query matching needle_c + needle_pe (16 MLA heads -> (16, 1, d_c), (16, 1, d_pe))
        q_c = needle_c[None, None, :].expand(16, 1, d_c).contiguous()
        q_pe = needle_pe[None, None, :].expand(16, 1, d_pe).contiguous()
        queries = {lname: (q_c, q_pe) for lname in layer_names}

        with HorizonKVConnector(cfg_dem, role=KVConnectorRole.WORKER) as conn:
            matched_d, _ = conn.get_num_new_matched_tokens(req_d, num_computed_tokens=0)
            conn.update_state_after_alloc(req_d, MockBlocks([]), num_external_tokens=matched_d)
            meta_d = conn.build_connector_meta(scheduler_output=None)
            conn.bind_connector_metadata(meta_d)

            torch.cuda.synchronize(0)
            t_open0 = time.perf_counter()
            conn.start_load_kv({"queries": queries})
            torch.cuda.synchronize(0)
            open_ms = (time.perf_counter() - t_open0) * 1000.0
            vram_after_open = vram_mib()

            t_q0 = time.perf_counter()
            hits = 0
            fetched_lens = []
            prune_ratios = []
            pcie_bytes_sum = 0
            for lname in layer_names:
                c_kv, k_pe, pos_t, st_l = conn.wait_for_layer_load(
                    lname,
                    q_nope_abs=q_c,
                    q_pe=q_pe,
                )
                pos_cpu = pos_t.detach().cpu() if isinstance(pos_t, torch.Tensor) else torch.as_tensor(pos_t)
                fetched_lens.append(int(pos_cpu.numel()))
                if bool((pos_cpu == needle_pos).any().item()):
                    hits += 1
                if isinstance(st_l, dict):
                    if "prune_ratio" in st_l:
                        prune_ratios.append(float(st_l["prune_ratio"]))
                    pcie_bytes_sum += int(st_l.get("pcie_bytes_transferred", 0))
            torch.cuda.synchronize(0)
            query_ms = (time.perf_counter() - t_q0) * 1000.0
            host_b = conn.host_bytes()
            conn.clear_connector_metadata()

        rec["dc_box_demand"] = {
            "matched_tokens": int(matched_d),
            "open_ms": round(open_ms, 2),
            "all_layers_query_ms": round(query_ms, 2),
            "per_layer_query_ms": round(query_ms / num_layers, 2),
            "implied_lookup_only_tok_s": round(1000.0 / max(query_ms, 1e-3), 2),
            "gpu_vram_after_open_mib": vram_after_open,
            "peak_vram_mib": peak_vram_mib(),
            "vram_compression_vs_full_restore_x": round(vram_full_kv / max(vram_after_open, 0.01), 1),
            "host_bytes": int(host_b),
            "needle_hits": f"{hits}/{num_layers}",
            "mean_fetched_tokens": round(sum(fetched_lens) / max(len(fetched_lens), 1), 1),
            "mean_prune_ratio_pct": round(100.0 * sum(prune_ratios) / max(len(prune_ratios), 1), 2) if prune_ratios else None,
            "pcie_mib_total": round(pcie_bytes_sum / (1024**2), 3),
        }
        print(
            f"  [DC_BOX_DEMAND] open={open_ms:.1f}ms | query({num_layers}L)={query_ms:.1f}ms "
            f"({query_ms/num_layers:.2f}ms/L, lookup-only={1000.0/max(query_ms,1e-3):.2f} t/s) | "
            f"VRAM={vram_after_open:.1f} MiB ({rec['dc_box_demand']['vram_compression_vs_full_restore_x']:.1f}x smaller) | "
            f"prune={rec['dc_box_demand']['mean_prune_ratio_pct']}% | PCIe={rec['dc_box_demand']['pcie_mib_total']} MiB | "
            f"HostRAM={host_b} B | needle_hits={hits}/{num_layers}",
            flush=True,
        )
    return rec


def main():
    print("=" * 105, flush=True)
    print("LIVE CUDA TESLA T4 AUDIT OF ashhart/HKV v0.4.1 (vLLM v1 KVConnector + FlashDecode INT8)", flush=True)
    print("=" * 105, flush=True)

    receipt: dict[str, Any] = {
        "hkv_commit": subprocess.check_output(["git", "-C", "/tmp/HKV", "rev-parse", "--short", "HEAD"]).decode().strip(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "flash_decode_cuda": {},
        "pytest_summary": {},
        "vllm_connector_cuda": {},
    }

    # 1. Native FlashDecode INT8 kernel audit on sm_75
    receipt["flash_decode_cuda"] = test_flash_decode_sm75()

    # 2. Run upstream test_flash_decode_cuda.py + quick subset of test_vllm_connector.py
    print("\n=== [2/3] UPSTREAM PYTEST VERIFICATION ON KAGGLE T4 ===", flush=True)
    for tfile in ("tests/test_flash_decode_cuda.py", "tests/test_vllm_connector.py"):
        t0 = time.perf_counter()
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", tfile],
            cwd="/tmp/HKV",
            capture_output=True,
            text=True,
        )
        tail = "\n".join((p.stdout + "\n" + p.stderr).strip().splitlines()[-6:])
        receipt["pytest_summary"][tfile] = {
            "returncode": p.returncode,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "summary_tail": tail,
        }
        print(f"  {tfile}: rc={p.returncode} ({time.perf_counter()-t0:.1f}s) | {tail.splitlines()[-1] if tail else ''}", flush=True)

    # 3. Real CUDA T4 benchmark of HorizonKVConnector at DeepSeek-V2-Lite (27 layers) @ 16K, 64K, 131K!
    print("\n=== [3/3] LIVE CUDA TESLA T4 vLLM v1 CONNECTOR BENCHMARK (27 MLA layers) ===", flush=True)
    for T in (16384, 65536, 131072):
        receipt["vllm_connector_cuda"][f"{T // 1024}K_27L"] = bench_vllm_connector_cuda(T, num_layers=27)
        OUT_JSON.write_text(json.dumps(receipt, indent=2))

    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved complete CUDA audit receipt -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
