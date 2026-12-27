# HorizonKV vs. ExLlamaV3 on 2× Tesla T4 (48K → 262K → 700K Tokens)

**33 MiB instead of 16.0 GiB (495× smaller at 262K tokens, 1,326× smaller at 700K)** — tested head-to-head against **in-VRAM 4-bit Hadamard KV + Tensor Parallelism + DFlash2** on two 2018 NVIDIA Tesla T4 GPUs (`sm_75`, 30 GiB total VRAM) using 100% real Python codebases (`encode/httpx`, `pallets/flask`, `psf/requests`, `pallets/werkzeug`, `fastapi/fastapi`, `ashhart/HKV`).

Includes the **first live NVIDIA CUDA T4 audit of `ashhart/HKV v0.4.1`'s vLLM v1 `KVConnector`** + `flash_decode_int8.cu`, a **Turing `sm_75` PyTorch GQA SDPA bugfix** (`3.56×` speedup / `-3.76 GiB` scratch VRAM), and a **`277.8 tok/s` MoE ceiling** on the exact same T4s.

![KV Cache VRAM Scaling](assets/kv_scaling_700k.png)

![Real Decode Throughput on 2x T4](assets/speed_showdown_t4.png)

---

## Key Takeaways (TL;DR)

1. **You don't need NVMe offloading at 262K on a 27B hybrid model — even on 2× T4s.**
   With **ExLlamaV3 `v1.7.6` (`TP=2` + 4-bit Hadamard KV + DFlash2)** on `Qwen3.8-27B`, the entire **260,000-token** 3-repo codebase (`httpx` + `flask` + `HKV`) fits **100% inside VRAM** (`10.6 / 9.8 GiB` per T4, leaving `8+ GiB` free), hitting **`8/8 (100%)` recall** and **`9.55 tok/s` sustained at 260K** (**25.8× faster** than honest HorizonKV `r=1`, zero disk stalls, zero cache-freeze loops).
2. **HorizonKV's `O(1)` GPU memory breakthrough is 100% real.**
   Our PyTorch/CUDA port held full-attention GPU KV flat at **`33.0 MiB`** across `48K` (`91×`), `70.8K` (`134×`, where Stock fp16 OOMs at `56,320` tokens), `262K` (**`495×`**), and `700K` (**`1,326×`** vs. `42.8 GiB` fp16), with `0.00 MiB` Host L4 RAM, **`98.05%` top-1 token match** (`+0.05%` PPL, `KL = 0.0125 nats`) vs. Stock at 48K, and **`8/8 (100%)` recall** + **`300 ms` cold NVMe open** at 262K.
3. **Three catches viral demos leave out:**
   - **Honest per-token lookup (`r=1`) is `O(T)`, not `O(1)`:** Linear `.box` index scanning grew from **`33.6%`** of lookup time at 48K → **`69.0%`** at 262K → **`76.7%`** at 700K, dropping honest decode to **`0.37 tok/s`** at 262K and **`0.17 tok/s`** at 700K. Even `ashhart/HKV v0.4.1`'s official vLLM v1 connector (`dc_box_demand`, 27 MLA layers on T4) took **`1,058.5 ms/token`** lookup-only at 128K despite `99.4%` block pruning.
   - **Freezing the working set (`r=32`) silently breaks multi-part answers:** Boosts speed to `4.5–4.65 tok/s`, *but* triggered a 256-token self-contradiction loop on a 2-location code question (`_decoders.py`) that both Stock and honest `r=1` solved cleanly in 77 tokens.
   - **Infinite memory ≠ infinite context:** Pushing to **700,416 tokens** (7 real Python repos with disclosed YaRN 4×) kept GPU KV flat at `33.0 MiB`, but exact recall dropped to **`1/10`** due to RoPE extrapolation drift past Qwen3.8's native 262K window.

---

## 1. 262K → 700K Head-to-Head (`Qwen3.8-27B` on 2× Tesla T4)

| Engine & KV Strategy | Context | Full-Attn GPU KV | Peak VRAM (`GPU0/GPU1`) | Recall | Prefill (`tok/s`) | Decode (`tok/s`) | Cold Disk Reload |
|---|---|---:|---:|---:|---:|---:|---|
| **Stock PyTorch `fp16` KV** | `48K` / `70.8K` | `3.01 GiB` / **OOM @ 56K** | `12.1 / 12.1 GiB` | `9/10` *(48K)* | `158.5` | `3.81` | — |
| **ExLlamaV3 `TP=2` + Q4 KV + DFlash2** | **`260,000`** *(3 repos)* | **`~4.3 GiB` (IN-VRAM)** | **`10.6 / 9.8 GiB`** | **`8/8 (100%)`** | **`263.1`** | **`9.55`** *(72.4 short)* | **`2.32 s`** *(48K, 50× vs prefill)* |
| **HorizonKV CUDA (`r=1` honest)** | **`261,632`** *(3 repos)* | **`33.0 MiB` (`495×`)** | `10.35 / 10.35 GiB` | **`3/3 (100%)`** | `220.6` | **`0.37`** | — |
| **HorizonKV CUDA (`r=32` cached)** | **`261,632`** *(3 repos)* | **`33.0 MiB` (`495×`)** | `10.35 / 10.35 GiB` | **`8/8 (100%)`** | `220.6` | `4.65` | `299.6 ms` open / `24.7 s` TTFT (`3/3`) |
| **HorizonKV GPU-Only (`enable_l4=False`)** | **`261,632`** *(48 DeltaNet intact)* | `33.0 MiB` | `10.35 / 10.35 GiB` | **`0/3 (0%)`** | `220.6` | `5.34` | Proves DeltaNet ≠ exact recall |
| **HorizonKV CUDA (YaRN 4×)** | **`700,416`** *(7 repos)* | **`33.0 MiB` (`1,326×`)** | `10.35 / 10.35 GiB` | `1/10` (`r=32`) / `1/3` (`r=1`) | `220.4` | `4.60` / **`0.17`** | `321.6 ms` open (`0/3`) |

---

## 2. Speed Ceiling on the Same 2× Tesla T4s (`ExLlamaV3 v1.7.6 TP=2`)

| Model & Mode (`2× Tesla T4`, `sm_75`) | Short `B=1` (`256t`) | 48K Prefill | 48K Decode (`B=1`) | Batched (`B=4` / `B=8`) | 48K Repo Recall | Peak VRAM (`GPU0/GPU1`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B` EXL3 4bpw · `fp16` KV | `16.02 t/s` | `449.8 t/s` | `9.70 t/s` | `57.0` / **`97.93 t/s`** | `4/4` ov | `~9.6 / 9.3 GiB` |
| `Qwen3.8-27B` EXL3 4bpw · `Q4` KV (`262K`) | `15.43 t/s` | `449.8 t/s` | `12.77 t/s` | `55.5` / `96.66 t/s` | `4/4` ov | `~9.7 / 9.4 GiB` |
| `Qwen3.8-27B` EXL3 4bpw · `Q4` KV + **MTP** | `18.80 t/s` | `430.2 t/s` | `30.2–34.3 t/s` | `72.33 t/s` (`B=4`) | **`5/5`** | `9.2 / 8.8 GiB` |
| `Qwen3.8-27B` EXL3 4bpw · `Q4` KV + **DFlash2** | **`72.41 t/s`** | `436.7 t/s` | `30.2–52.9 t/s` | `75.24 t/s` (`B=4`) | **`5/5`** | `10.1 / 9.2 GiB` |
| `Qwen3.6-35B-A3B` MoE EXL3 4bpw · `Q4` KV | **`72.76 t/s`** | **`1,526.9 t/s`** | `50.3–57.6 t/s` | `198.3` / **`277.80 t/s`** | **`5/5`** | `10.0 / 9.8 GiB` |
| `Qwen3.6-35B-A3B` MoE EXL3 4bpw · `Q4` KV + **MTP** | `36.92 t/s`* | `1,394.5 t/s` | **`64.1–84.4 t/s`** | **`223.08 t/s`** (`B=4`) | **`5/5`** | `9.8 / 9.6 GiB` |

*\*MTP helped heavily on 48K repo-grounded answers (`57 → 84.4 tok/s`), while lowering short unconstrained coding speed due to draft verification overhead.*

---

## 3. Token-Level Mathematical Fidelity (`48K` Raw Python, Strict `chunk=1`, `N=256` Unseen Tokens)

Evaluated on `_status_codes.py` immediately after `48,053` tokens of raw `encode/httpx` source (no chat tags) using our Turing zero-copy GQA SDPA fix (`turing_gqa_sdpa`, which avoids PyTorch `sm_75`'s `3.76 GiB` Math-SDPA fallback):

| Mode | Perplexity | ΔPPL vs. Stock | Mean KL (`nats`) | Top-1 Agreement | Logit Cosine | Eval Speed | PCIe H2D (`256t`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock_full_kv`** (`3,008 MiB` KV) | **`1.4035`** | `0.00%` | `0.00000` | `100.00%` | `1.00000` | `3.78 t/s` | `0 MiB` |
| **`hkv_layerwise_r1`** (`33 MiB`, honest) | **`1.4042`** | **`+0.05%`** | **`0.01247`** | **`98.05%`** | **`0.99669`** | `1.06 t/s` | `14,097 MiB` |
| **`hkv_layerwise_r16`** | `1.3724` | `-2.21%` | `0.02522` | `97.27%` | `0.99076` | `3.89 t/s` | `881 MiB` |
| **`hkv_layerwise_r32`** | `1.3664` | `-2.64%` | `0.02639` | `97.27%` | `0.98974` | `4.30 t/s` | `440 MiB` |
| **`hkv_streaming_r32`** (no layerwise) | `1.4279` | `+1.74%` | `0.05046` | `97.27%` | `0.97786` | `4.34 t/s` | `440 MiB` |
| **`hkv_o1_gpu_only`** (no NVMe L4) | **`1.6960`** | **`+20.84%`** | **`0.31447`** | **`85.55%`** | `0.92644` | — | `0 MiB` |

---

## 4. Live NVIDIA CUDA T4 Audit of `ashhart/HKV v0.4.1` (`5ebf527`)

First live GPU measurements of `horizonkv.vllm_connector.HorizonKVConnector` (DeepSeek MLA geometry: `27` layers, `d_c=512, d_pe=64`, `fp16` on `cuda:0`) and `horizonkv/csrc/flash_decode_int8.cu`:

| Context (`27` MLA Layers) | Save (`0 B` Host RAM) | `full_restore` (Default vLLM) | `dc_box_demand` (`O(1)` VRAM Opt-in) | Lookup-Only Latency |
|---|---:|---:|---:|---:|
| **`16K`** (`486 MiB` dense) | `4.18 s` (`268 MiB` disk) | `0.91 s` (`499 MiB` GPU VRAM, `0.99997` cos) | `49.1 MiB` (`10.2×`), `27/27` hits, `95.0%` pruned | `561.7 ms` (`1.78 t/s`) |
| **`64K`** (`1,944 MiB` dense) | `12.78 s` (`1.07 GiB` disk) | `3.59 s` (`1,957 MiB` GPU VRAM) | `49.4 MiB` (`39.6×`), `27/27` hits, `98.8%` pruned | `686.8 ms` (`1.46 t/s`) |
| **`128K`** (`3,888 MiB` dense) | `25.72 s` (`2.15 GiB` disk) | `7.50 s` (`3,901 MiB` GPU VRAM) | **`49.4 MiB` (`79.0×`)**, **`27/27` hits**, `99.4%` pruned | **`1,058.5 ms` (`0.94 t/s`)** |

* **Native `flash_decode_int8.cu` on `sm_75`:** Compiled cleanly; **`4.23×` faster** than reference at `head_dim=128, n=1024` (`130.2 µs`, `max_diff=6e-6`), **`3.56×`** at `n=2048` (`290.2 µs`). Silently falls back to fp32 PyTorch for `head_dim=256` (`Qwen3.8`).
* **Architectural notes:** `HorizonKVConnector` is currently **MLA-only** (DeepSeek-V2/V3 geometry, not GQA). Its default `full_restore` mode is a persistent prefix cache (allocates full dense GPU KV), while `dc_box_demand` achieves true `O(1)` GPU VRAM but requires a custom sparse attention backend in vLLM.

---

## Repository Structure & Raw Receipts

```text
├── assets/
│   ├── kv_scaling_700k.png                  # KV cache footprint 48K -> 700K (1600x900)
│   └── speed_showdown_t4.png                # 262K showdown + T4 throughput ceiling (1600x900)
├── exllamav3/
│   ├── setup_exl3_kaggle.py                 # ExLlamaV3 v1.7.6 setup on Kaggle sm_75 (torch 2.11+cu130)
│   ├── bench_exl3_t4.py                     # Qwen3.8-27B TP=2: fp16 KV vs Q4 KV @ 262K + B=4/B=8
│   ├── bench_exl3_spec_and_262k.py          # Subprocess-isolated MTP, DFlash2 & 260K 3-repo in-VRAM
│   └── bench_exl3_disk_and_moe.py           # Persistent 3-tier disk_cache (2.32s) + Qwen3.6-35B-A3B MoE
├── horizonkv_cuda/
│   ├── horizonkv_cuda_gqa.py                # CUDA GQA DC-Box + NVMe L4 engine
│   ├── horizonkv_qwen38_cuda.py             # Qwen3.8 hybrid wrapper + Turing sm_75 zero-copy GQA SDPA fix
│   ├── bench_48k_h2h_qwen38.py              # 8-mode 48K head-to-head + DeltaNet ablation
│   ├── bench_48k_raw_ppl.py                 # Raw-code strict chunk=1 PPL & KL divergence (N=256)
│   ├── bench_262k_multirepo_qwen38.py       # 262K 3-repo scaling + cold NVMe resume
│   ├── bench_700k_yarn_qwen38.py            # 700K YaRN 4x stress test (exposes O(T) .box scan + RoPE drift)
│   └── bench_hkv_vllm_connector_t4.py       # Live CUDA T4 audit of ashhart/HKV v0.4.1 vLLM v1 connector
└── results/                                 # All 9 raw JSON receipts
    ├── bench_48k_h2h_qwen38.json
    ├── bench_48k_raw_ppl_qwen38.json
    ├── httpx_qwen38_hkv_receipt.json
    ├── bench_262k_multirepo_qwen38.json
    ├── bench_700k_yarn_qwen38.json
    ├── bench_exl3_t4_receipt.json
    ├── bench_exl3_spec_262k_receipt.json
    ├── bench_exl3_disk_and_moe_receipt.json
    └── bench_hkv_vllm_connector_t4.json
```

## Quick Reproduce (Kaggle 2× Tesla T4)

```bash
# 1. Install ExLlamaV3 v1.7.6 on sm_75 (Python 3.13, torch 2.11+cu130)
python3 exllamav3/setup_exl3_kaggle.py

# 2. Run Qwen3.8-27B TP=2 + DFlash2 + 260K 3-repo in-VRAM benchmark
python3 exllamav3/bench_exl3_spec_and_262k.py

# 3. Run persistent disk_cache cold reload + Qwen3.6-35B-A3B MoE (277.8 tok/s B=8)
python3 exllamav3/bench_exl3_disk_and_moe.py

# 4. Run HorizonKV CUDA 48K H2H, raw PPL, 262K, and 700K YaRN stress tests
python3 horizonkv_cuda/bench_48k_h2h_qwen38.py
python3 horizonkv_cuda/bench_48k_raw_ppl.py
python3 horizonkv_cuda/bench_262k_multirepo_qwen38.py
python3 horizonkv_cuda/bench_700k_yarn_qwen38.py
```

## Caveats & Transparency

* **Hardware & Disk:** All runs executed on Kaggle's free **2× NVIDIA Tesla T4** (`14.56 GiB` usable each, `sm_75`, 4 vCPU, 31 GiB RAM, virtualized cloud SSD). Absolute NVMe latencies reflect cloud disk + Python/PyTorch orchestration rather than fused C++/CUDA on local NVMe—the architectural signals are the VRAM ceilings, token-level KL parity, `r=1` vs. `r=32` failure modes, and the `O(T)` `.box` scan scaling curve.
* **RoPE Disclosure:** All `48K`, `70.8K`, and `260K–262K` runs use Qwen3.8-27B's **native `262,144` RoPE horizon** with zero extrapolation. Only `bench_700k_yarn_qwen38.py` enables YaRN `factor=4.0` (`262,144 → 1,048,576`).
