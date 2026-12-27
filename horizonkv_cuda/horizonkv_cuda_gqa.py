"""HorizonKV PyTorch / CUDA Port for Standard GQA Transformers (Qwen2 / Qwen3 / Llama).

Faithful NVIDIA CUDA translation of Ash Hart's MLX HorizonKV (`palimpsest/mlx_x0/l4_archive.py`
+ `horizonkv/gqa_cache.py` + `horizonkv/torch_mla.py`), engineered specifically for multi-GPU
NVIDIA Turing (`sm_75`, Tesla T4) and newer GPUs:

  1. Strictly O(1) GPU KV VRAM per layer (on that layer's exact CUDA device):
       - `L0` sinks: first `sink` tokens in `fp16` on GPU
       - `L1_hot` chronological ring: most recent `hot_window` tokens in `fp16` on GPU
  2. Strictly O(1) Permanent Host RAM (`0.000 MiB` after flush):
       - Cold evicted K/V tokens spilled in `B=16` packed `int8` blocks to NVMe Direct-I/O
         using `O_RDWR` + `fdatasync` + `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux.
  3. Dual-Channel Exact Box-Bound + Midpoint Centroid (`DC-Box`, zero extra disk bytes):
       - Per-block exact `[floor(min), ceil(max)]` int8 bounds with `_fp16_scale_ceil`
         guaranteeing zero underestimation on post-RoPE keys (`UB(q, b) >= max_{t in b} q·k_t`).
       - Combined with box midpoint centroid `q · ((bmin + bmax) / 2)` for multi-token spans.
       - Batched across all `G` KV groups and `H` query heads in a single CUDA matmul!
  4. Per-KV-group independent top-K exact verification + `[-1..+4]` span expansion across
     `B=16` block boundaries, executed in a single masked CUDA SDPA call.
  5. Supports BOTH:
       - Zero-drift Layer-by-Layer Flash Prefill (`prefill_layerwise_l4`), matching MLX's
         exact causal prefill with 1/L transient GPU memory.
       - Standard chunked streaming prefill (`prefill_streaming_l4`) for direct comparison.
       - Cold NVMe session persistence (`save_session` / `load_session`) with zero re-prefill.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_IS_LINUX = sys.platform.startswith("linux")
_NOFILE_BUMPED = False
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        _NVME_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="hkv-gqa-nvme"
        )
    return _NVME_POOL


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    _NOFILE_BUMPED = True


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if _HAS_FADVISE and fd >= 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _fdatasync_and_drop_cache(fd: int) -> None:
    if fd < 0:
        return
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except Exception:
        pass
    _fadvise_dontneed(fd, 0, 0)


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> int:
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n
    if _IS_LINUX:
        _fadvise_dontneed(fd, offset, total)
    return total


def _pread_all(fd: int, size: int, offset: int, *, drop_cache: bool = True) -> bytes:
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    got = 0
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
        chunks.append(chunk)
        got += len(chunk)
    if drop_cache and _IS_LINUX:
        _fadvise_dontneed(fd, offset, size)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale s so `126.5 * float32(s) >= amax` (zero box clipping)."""
    amax_f = np.maximum(np.asarray(amax, dtype=np.float32), 1e-6)
    raw = (amax_f / 126.5).astype(np.float16)
    under = (raw.astype(np.float32) * 126.5) < amax_f
    if np.any(under):
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _quant_int8_gqa_torch(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric int8 quantization on GPU: (G, M, D) -> (G, M, D) int8, (G, M) fp16."""
    xf = x.detach().to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 127.0).to(torch.float16)
    scale_f32 = scale.to(torch.float32).clamp(min=1e-8)
    q = torch.round(xf / scale_f32).clamp(-127.0, 127.0).to(torch.int8)
    return q.cpu().numpy(), scale.squeeze(-1).cpu().numpy()


def _compute_box_bounds_gqa(
    k_i8: np.ndarray,   # (nb, G, B, D) int8
    ks_f16: np.ndarray, # (nb, G, B) float16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact `[floor(min), ceil(max)]` int8 bounding box over B-token blocks per KV group."""
    x = k_i8.astype(np.float32) * ks_f16.astype(np.float32)[:, :, :, None]  # (nb, G, B, D)
    xmin = x.min(axis=2)  # (nb, G, D)
    xmax = x.max(axis=2)  # (nb, G, D)
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=-1)  # (nb, G)
    bscale = _fp16_scale_ceil(amax)  # (nb, G) fp16
    inv_s = 1.0 / np.maximum(bscale.astype(np.float32)[:, :, None], 1e-8)
    bmin = np.clip(np.floor(xmin * inv_s), -127.0, 127.0).astype(np.int8)
    bmax = np.clip(np.ceil(xmax * inv_s), -127.0, 127.0).astype(np.int8)
    return bmin, bmax, bscale


class HorizonGQACudaLayerCache:
    """Strictly O(1)-VRAM & O(1)-Host-RAM NVMe Direct-I/O cache for one GQA layer on CUDA."""

    def __init__(
        self,
        layer_idx: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        sink: int = 16,
        hot_window: int = 512,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.float16,
        disk_prefix: Optional[Path] = None,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_l4_tokens: int = 1024,
        refresh_interval: int = 1,
        enable_l4: bool = True,
        unlink_on_close: bool = True,
    ):
        self.layer_idx = int(layer_idx)
        self.n_q_heads = int(n_q_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.head_dim = int(head_dim)
        self.sink = int(sink)
        self.hot_window = int(hot_window)
        self.device = torch.device(device)
        self.dtype = dtype
        self.disk_prefix = Path(disk_prefix) if disk_prefix is not None else None
        self.box_block_size = int(box_block_size)
        self.box_top_blocks = int(box_top_blocks)
        self.k_per_query = int(k_per_query)
        self.expand_lo = int(expand_lo)
        self.expand_hi = int(expand_hi)
        self.max_l4_tokens = int(max_l4_tokens)
        self.refresh_interval = max(1, int(refresh_interval))
        self.enable_l4 = bool(enable_l4)
        self._unlink_on_close = bool(unlink_on_close)

        # Sequence tracking
        self.offset: int = 0
        self.n_sink: int = 0
        self.n_hot: int = 0
        self.n_cold_tok: int = 0
        self.n_blocks: int = 0
        self._tail_n: int = 0

        # O(1) GPU buffers on self.device: L0 sinks & L1 hot ring (chronological)
        G, D = self.n_kv_heads, self.head_dim
        self.sink_k = torch.empty((G, self.sink, D), device=self.device, dtype=self.dtype)
        self.sink_v = torch.empty((G, self.sink, D), device=self.device, dtype=self.dtype)
        self.hot_k = torch.empty((G, self.hot_window, D), device=self.device, dtype=self.dtype)
        self.hot_v = torch.empty((G, self.hot_window, D), device=self.device, dtype=self.dtype)
        self.hot_pos = torch.full((self.hot_window,), -1, device="cpu", dtype=torch.int32)

        # Cached decode L4 working set (only reused when refresh_interval > 1)
        self._dec_l4_k: Optional[torch.Tensor] = None       # (G, M, D)
        self._dec_l4_v: Optional[torch.Tensor] = None       # (G, M, D)
        self._dec_l4_valid: Optional[torch.Tensor] = None   # (G, M) bool
        self._dec_l4_age: int = 0

        # Packed on-disk layouts:
        #   .blk stores per-(block, kv_group) record so each KV group reads ONLY its own blocks!
        #   .box stores per-block all-G record so Stage-1 DC-Box reads all G groups in 1 sequential pread!
        B = self.box_block_size
        self._blk_rec_dtype = np.dtype(
            [
                ("k", np.int8, (B, D)),
                ("v", np.int8, (B, D)),
                ("ks", np.float16, (B,)),
                ("vs", np.float16, (B,)),
                ("pos", np.int32, (B,)),
            ],
            align=False,
        )
        self._box_rec_dtype = np.dtype(
            [
                ("bmin", np.int8, (G, D)),
                ("bmax", np.int8, (G, D)),
                ("bscale", np.float16, (G,)),
                ("pad", np.uint16, (G,)),
            ],
            align=False,
        )
        self._blk_rec_bytes = int(self._blk_rec_dtype.itemsize)
        self._box_rec_bytes = int(self._box_rec_dtype.itemsize)

        # Tiny <B tail staging buffer in RAM (< 1 block = < 17 KiB/layer)
        self._tail_k = np.empty((G, B, D), dtype=np.int8)
        self._tail_v = np.empty((G, B, D), dtype=np.int8)
        self._tail_ks = np.empty((G, B), dtype=np.float16)
        self._tail_vs = np.empty((G, B), dtype=np.float16)
        self._tail_pos = np.full((B,), -1, dtype=np.int32)

        # NVMe Direct-I/O file descriptors (1 contiguous .blk per KV group + 1 shared .box per layer)
        self._blk_fds: list[int] = [-1] * G
        self._box_fd: int = -1
        self._blk_files: list[Optional[Path]] = [None] * G
        self._box_file: Optional[Path] = None

        if self.disk_prefix is not None and self.enable_l4:
            _ensure_nofile(4096)
            self.disk_prefix.parent.mkdir(parents=True, exist_ok=True)
            for g in range(G):
                bf = Path(f"{self.disk_prefix}_g{g}.blk")
                self._blk_files[g] = bf
                self._blk_fds[g] = os.open(str(bf), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            self._box_file = Path(f"{self.disk_prefix}.box")
            self._box_fd = os.open(str(self._box_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)

        # Telemetry counters
        self.stat_l4_queries: int = 0
        self.stat_l4_cache_hits: int = 0
        self.stat_blocks_total_scanned: int = 0
        self.stat_blocks_read: int = 0
        self.stat_pcie_bytes: int = 0
        self.stat_box_scan_sec: float = 0.0
        self.stat_nvme_read_sec: float = 0.0
        self.stat_exact_score_sec: float = 0.0

    def reset_telemetry(self) -> None:
        self.stat_l4_queries = 0
        self.stat_l4_cache_hits = 0
        self.stat_blocks_total_scanned = 0
        self.stat_blocks_read = 0
        self.stat_pcie_bytes = 0
        self.stat_box_scan_sec = 0.0
        self.stat_nvme_read_sec = 0.0
        self.stat_exact_score_sec = 0.0

    def close(self) -> None:
        for i, fd in enumerate(getattr(self, "_blk_fds", [])):
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
                self._blk_fds[i] = -1
        if getattr(self, "_box_fd", -1) >= 0:
            try:
                os.close(self._box_fd)
            except Exception:
                pass
            self._box_fd = -1
        if self._unlink_on_close:
            for p in list(getattr(self, "_blk_files", [])) + [getattr(self, "_box_file", None)]:
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def gpu_kv_bytes(self) -> int:
        # Permanent O(1) GPU buffers (L0 sinks + L1 hot)
        return int(
            self.sink_k.numel() * self.sink_k.element_size()
            + self.sink_v.numel() * self.sink_v.element_size()
            + self.hot_k.numel() * self.hot_k.element_size()
            + self.hot_v.numel() * self.hot_v.element_size()
        )

    def host_bytes(self) -> int:
        # Only <B staging tail if any; 0 bytes when flushed on B=16 boundary!
        if not self.enable_l4 or self._tail_n == 0:
            return 0
        B = self._tail_n
        G, D = self.n_kv_heads, self.head_dim
        return int(G * B * (2 * D + 4) + B * 4)

    def disk_bytes(self) -> int:
        if not self.enable_l4 or self._box_fd < 0:
            return 0
        return int(self.n_blocks * (self.n_kv_heads * self._blk_rec_bytes + self._box_rec_bytes))

    def _write_blocks_disk(
        self,
        k_i8: np.ndarray,   # (nb, G, B, D)
        v_i8: np.ndarray,   # (nb, G, B, D)
        ks_f16: np.ndarray, # (nb, G, B)
        vs_f16: np.ndarray, # (nb, G, B)
        pos_i32: np.ndarray,# (nb, B)
    ) -> None:
        nb = int(k_i8.shape[0])
        if nb == 0 or not self.enable_l4 or self._box_fd < 0:
            return
        G = self.n_kv_heads
        blk_off = self.n_blocks * self._blk_rec_bytes
        for g in range(G):
            blks_g = np.empty((nb,), dtype=self._blk_rec_dtype)
            blks_g["k"] = k_i8[:, g]
            blks_g["v"] = v_i8[:, g]
            blks_g["ks"] = ks_f16[:, g]
            blks_g["vs"] = vs_f16[:, g]
            blks_g["pos"] = pos_i32
            _pwrite_all(self._blk_fds[g], blks_g.tobytes(), blk_off)

        bmin, bmax, bscale = _compute_box_bounds_gqa(k_i8, ks_f16)
        boxes = np.empty((nb,), dtype=self._box_rec_dtype)
        boxes["bmin"] = bmin
        boxes["bmax"] = bmax
        boxes["bscale"] = bscale
        boxes["pad"] = 0

        box_off = self.n_blocks * self._box_rec_bytes
        _pwrite_all(self._box_fd, boxes.tobytes(), box_off)
        self.n_blocks += nb

    def _append_cold_tensors(self, k_ev: torch.Tensor, v_ev: torch.Tensor, pos_ev: np.ndarray) -> None:
        """Quantize evicted (G, M, D) K/V on GPU and spill full B=16 blocks to NVMe."""
        m = int(k_ev.shape[1])
        if m == 0 or not self.enable_l4:
            return
        k_i8, ks_f16 = _quant_int8_gqa_torch(k_ev)  # (G, M, D), (G, M)
        v_i8, vs_f16 = _quant_int8_gqa_torch(v_ev)
        B = self.box_block_size
        G, D = self.n_kv_heads, self.head_dim

        if self._tail_n > 0:
            tn = self._tail_n
            k_all = np.concatenate([self._tail_k[:, :tn, :], k_i8], axis=1)
            v_all = np.concatenate([self._tail_v[:, :tn, :], v_i8], axis=1)
            ks_all = np.concatenate([self._tail_ks[:, :tn], ks_f16], axis=1)
            vs_all = np.concatenate([self._tail_vs[:, :tn], vs_f16], axis=1)
            p_all = np.concatenate([self._tail_pos[:tn], pos_ev], axis=0)
        else:
            k_all, v_all, ks_all, vs_all, p_all = k_i8, v_i8, ks_f16, vs_f16, pos_ev

        tot = int(k_all.shape[1])
        nb = tot // B
        rem = tot % B
        if nb > 0:
            n_fl = nb * B
            # (G, nb*B, D) -> (nb, G, B, D)
            kb = k_all[:, :n_fl, :].reshape(G, nb, B, D).transpose(1, 0, 2, 3)
            vb = v_all[:, :n_fl, :].reshape(G, nb, B, D).transpose(1, 0, 2, 3)
            ksb = ks_all[:, :n_fl].reshape(G, nb, B).transpose(1, 0, 2)
            vsb = vs_all[:, :n_fl].reshape(G, nb, B).transpose(1, 0, 2)
            pb = p_all[:n_fl].reshape(nb, B)
            self._write_blocks_disk(kb, vb, ksb, vsb, pb)
            if rem > 0:
                self._tail_k[:, :rem, :] = k_all[:, n_fl:, :]
                self._tail_v[:, :rem, :] = v_all[:, n_fl:, :]
                self._tail_ks[:, :rem] = ks_all[:, n_fl:]
                self._tail_vs[:, :rem] = vs_all[:, n_fl:]
                self._tail_pos[:rem] = p_all[n_fl:]
        elif rem > 0:
            self._tail_k[:, :rem, :] = k_all
            self._tail_v[:, :rem, :] = v_all
            self._tail_ks[:, :rem] = ks_all
            self._tail_vs[:, :rem] = vs_all
            self._tail_pos[:rem] = p_all
        self._tail_n = rem
        self.n_cold_tok = self.n_blocks * B + self._tail_n

    def flush_nvme(self) -> None:
        for fd in self._blk_fds:
            if fd >= 0:
                _fdatasync_and_drop_cache(fd)
        if self._box_fd >= 0:
            _fdatasync_and_drop_cache(self._box_fd)

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append new post-RoPE (G, L, D) K/V into disjoint L0_sink / L1_hot / L4_cold tiers."""
        L = int(k_new.shape[1])
        if L == 0:
            return
        k_new = k_new.to(device=self.device, dtype=self.dtype)
        v_new = v_new.to(device=self.device, dtype=self.dtype)
        start_pos = self.offset
        cur_idx = 0

        # 1. Fill L0 sinks first
        if self.n_sink < self.sink:
            take = min(self.sink - self.n_sink, L)
            self.sink_k[:, self.n_sink : self.n_sink + take, :] = k_new[:, :take, :]
            self.sink_v[:, self.n_sink : self.n_sink + take, :] = v_new[:, :take, :]
            self.n_sink += take
            cur_idx += take

        # 2. Push remaining tokens into L1_hot, spilling oldest overflow to L4_cold
        rem = L - cur_idx
        if rem > 0:
            k_rem = k_new[:, cur_idx:, :]
            v_rem = v_new[:, cur_idx:, :]
            p_rem = np.arange(start_pos + cur_idx, start_pos + L, dtype=np.int32)
            W = self.hot_window

            if self.n_hot + rem <= W:
                self.hot_k[:, self.n_hot : self.n_hot + rem, :] = k_rem
                self.hot_v[:, self.n_hot : self.n_hot + rem, :] = v_rem
                self.hot_pos[self.n_hot : self.n_hot + rem] = torch.from_numpy(p_rem)
                self.n_hot += rem
            else:
                # Combine existing hot + incoming, spill oldest (n_hot + rem - W) to L4
                comb_k = torch.cat([self.hot_k[:, : self.n_hot, :], k_rem], dim=1) if self.n_hot > 0 else k_rem
                comb_v = torch.cat([self.hot_v[:, : self.n_hot, :], v_rem], dim=1) if self.n_hot > 0 else v_rem
                comb_p = np.concatenate([self.hot_pos[: self.n_hot].numpy(), p_rem]) if self.n_hot > 0 else p_rem
                evict_n = int(comb_k.shape[1]) - W
                if evict_n > 0:
                    self._append_cold_tensors(comb_k[:, :evict_n, :], comb_v[:, :evict_n, :], comb_p[:evict_n])
                self.hot_k[:, :W, :] = comb_k[:, evict_n:, :]
                self.hot_v[:, :W, :] = comb_v[:, evict_n:, :]
                self.hot_pos[:W] = torch.from_numpy(comb_p[evict_n:])
                self.n_hot = W

        self.offset += L

    def populate_from_full_layer(self, k_full: torch.Tensor, v_full: torch.Tensor) -> None:
        """Bulk-populate layer cache from exact full-sequence (G, T, D) K/V during layerwise prefill."""
        T = int(k_full.shape[1])
        self.offset = 0
        self.n_sink = 0
        self.n_hot = 0
        self.n_cold_tok = 0
        self.n_blocks = 0
        self._tail_n = 0
        self._dec_l4_k = None
        self._dec_l4_v = None
        self._dec_l4_valid = None
        self._dec_l4_age = 0

        s_n = min(self.sink, T)
        if s_n > 0:
            self.sink_k[:, :s_n, :] = k_full[:, :s_n, :].to(self.device, self.dtype)
            self.sink_v[:, :s_n, :] = v_full[:, :s_n, :].to(self.device, self.dtype)
            self.n_sink = s_n

        rem = T - s_n
        if rem > 0:
            cold_n = max(0, rem - self.hot_window)
            hot_start = s_n + cold_n
            # Spill cold range [s_n .. hot_start) in bounded chunks to keep transient RAM tiny
            if cold_n > 0 and self.enable_l4:
                chunk_c = 4096
                for c0 in range(s_n, hot_start, chunk_c):
                    c1 = min(c0 + chunk_c, hot_start)
                    pos_c = np.arange(c0, c1, dtype=np.int32)
                    self._append_cold_tensors(k_full[:, c0:c1, :], v_full[:, c0:c1, :], pos_c)
                self.flush_nvme()
            hot_n = T - hot_start
            self.hot_k[:, :hot_n, :] = k_full[:, hot_start:T, :].to(self.device, self.dtype)
            self.hot_v[:, :hot_n, :] = v_full[:, hot_start:T, :].to(self.device, self.dtype)
            self.hot_pos[:hot_n] = torch.arange(hot_start, T, dtype=torch.int32)
            self.n_hot = hot_n
        self.offset = T

    def _read_group_blocks(self, g: int, blk_ids: np.ndarray) -> np.ndarray:
        """Read sorted unique block IDs for KV group `g` from contiguous group .blk via coalesced QD=16 pread."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_rec_dtype)
        bsz = self._blk_rec_bytes
        fd = self._blk_fds[g]

        # Coalesce consecutive block IDs into contiguous runs (matches GroupL4Archive)
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, nb):
            if int(blk_ids[i]) != int(blk_ids[i - 1]) + 1:
                runs.append((s0, i, int(blk_ids[s0]), int(blk_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, nb, int(blk_ids[s0]), int(blk_ids[nb - 1]) + 1))

        if len(runs) <= 4:
            out = np.empty((nb,), dtype=self._blk_rec_dtype)
            for os0, os1, b_lo, b_hi in runs:
                cnt = b_hi - b_lo
                raw = _pread_all(fd, cnt * bsz, b_lo * bsz, drop_cache=True)
                out[os0:os1] = np.frombuffer(raw, dtype=self._blk_rec_dtype, count=cnt)
            return out

        # Single-level contiguous run reads (caller already parallelizes across all G KV groups!)
        raw_all = b"".join(_pread_all(fd, (bh - bl) * bsz, bl * bsz, drop_cache=True) for _, _, bl, bh in runs)
        return np.frombuffer(raw_all, dtype=self._blk_rec_dtype, count=nb).copy()

    @torch.no_grad()
    def _query_l4(
        self,
        q_rot: torch.Tensor,  # (H, L, D) post-RoPE queries on self.device
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Dual-Channel Exact Box-Bound + Midpoint NVMe L4 lookup returning (G, M, D) K/V + (G, M) valid mask."""
        if not self.enable_l4 or self.n_cold_tok == 0:
            return None, None, None

        L = int(q_rot.shape[1])
        # Decode working-set caching (when refresh_interval > 1, matching Ash Hart's MLX design)
        if L == 1 and self.refresh_interval > 1 and self._dec_l4_k is not None and self._dec_l4_age < self.refresh_interval:
            self._dec_l4_age += 1
            self.stat_l4_cache_hits += 1
            return self._dec_l4_k, self._dec_l4_v, self._dec_l4_valid

        self.stat_l4_queries += 1
        G, R, D = self.n_kv_heads, self.n_rep, self.head_dim
        B = self.box_block_size
        nb = self.n_blocks
        # Group queries: (G, R*L, D) in fp32 for exact overflow-free dot products on sm_75
        q_grp = q_rot.view(G, R, L, D).reshape(G, R * L, D).to(torch.float32)
        q_pos = torch.clamp(q_grp, min=0.0)
        q_neg = torch.clamp(q_grp, max=0.0)

        # ---- Stage 1: Batched Dual-Channel DC-Box scan across all G groups ----
        t0 = time.perf_counter()
        cand_per_group: list[np.ndarray] = [np.empty((0,), dtype=np.int32) for _ in range(G)]
        if nb > 0:
            self.stat_blocks_total_scanned += nb * G
            top_b = max(self.box_top_blocks, 2 * self.k_per_query)
            if top_b >= nb:
                all_b = np.arange(nb, dtype=np.int32)
                cand_per_group = [all_b for _ in range(G)]
            else:
                k_ub = max(1, top_b // 2)
                k_mid = max(1, top_b - k_ub)
                # Read entire .box file sequentially (only ~1-4 MiB at 64K!) in chunks of 16384 blocks
                chunk_b = 16384
                ub_vals_l: list[torch.Tensor] = []
                ub_idxs_l: list[torch.Tensor] = []
                md_vals_l: list[torch.Tensor] = []
                md_idxs_l: list[torch.Tensor] = []

                for b0 in range(0, nb, chunk_b):
                    b1 = min(b0 + chunk_b, nb)
                    cnt = b1 - b0
                    raw = _pread_all(self._box_fd, cnt * self._box_rec_bytes, b0 * self._box_rec_bytes)
                    boxes = np.frombuffer(raw, dtype=self._box_rec_dtype, count=cnt)
                    # (cnt, G, D) -> (G, D, cnt) on GPU
                    bmin = torch.from_numpy(boxes["bmin"].copy()).to(self.device, torch.float32).permute(1, 2, 0)
                    bmax = torch.from_numpy(boxes["bmax"].copy()).to(self.device, torch.float32).permute(1, 2, 0)
                    bs = torch.from_numpy(boxes["bscale"].copy()).to(self.device, torch.float32).permute(1, 0)[:, None, :]  # (G, 1, cnt)

                    # Channel A: Exact Zero-Underestimation Upper Bound
                    ub = (torch.bmm(q_pos, bmax) + torch.bmm(q_neg, bmin)) * bs  # (G, N_Q, cnt)
                    # Channel B: Box Midpoint Semantic Centroid (zero extra disk bytes)
                    bmid = (bmin + bmax) * 0.5
                    mid = torch.bmm(q_grp, bmid) * bs

                    ku_c = min(k_ub, cnt)
                    km_c = min(k_mid, cnt)
                    vu, iu = torch.topk(ub, ku_c, dim=-1)
                    vm, im = torch.topk(mid, km_c, dim=-1)
                    ub_vals_l.append(vu)
                    ub_idxs_l.append(iu + b0)
                    md_vals_l.append(vm)
                    md_idxs_l.append(im + b0)

                if len(ub_vals_l) == 1:
                    sel_u = ub_idxs_l[0]  # (G, N_Q, k_ub)
                    sel_m = md_idxs_l[0]
                else:
                    all_uv = torch.cat(ub_vals_l, dim=-1)
                    all_ui = torch.cat(ub_idxs_l, dim=-1)
                    _, pi = torch.topk(all_uv, min(k_ub, all_uv.shape[-1]), dim=-1)
                    sel_u = torch.gather(all_ui, -1, pi)

                    all_mv = torch.cat(md_vals_l, dim=-1)
                    all_mi = torch.cat(md_idxs_l, dim=-1)
                    _, pm = torch.topk(all_mv, min(k_mid, all_mv.shape[-1]), dim=-1)
                    sel_m = torch.gather(all_mi, -1, pm)

                sel_both = torch.cat([sel_u, sel_m], dim=-1).cpu().numpy()  # (G, N_Q, top_b)
                for g in range(G):
                    cand_per_group[g] = np.unique(sel_both[g]).astype(np.int32)
        self.stat_box_scan_sec += time.perf_counter() - t0

        # ---- Stage 2: Parallel across all G groups NVMe pread + Exact int8 verification + [-1..+4] span expansion ----
        t_io_all = time.perf_counter()
        pool = _get_nvme_pool()
        group_futs = [
            pool.submit(self._read_group_blocks, g, cand_per_group[g]) if cand_per_group[g].size > 0 else None
            for g in range(G)
        ]
        group_recs: list[np.ndarray] = [
            (fut.result() if fut is not None else np.empty((0,), dtype=self._blk_rec_dtype))
            for fut in group_futs
        ]
        self.stat_nvme_read_sec += time.perf_counter() - t_io_all
        for g in range(G):
            self.stat_blocks_read += int(cand_per_group[g].size)

        k_out_list: list[torch.Tensor] = []
        v_out_list: list[torch.Tensor] = []
        max_m = 0

        for g in range(G):
            c_blks = cand_per_group[g]
            recs = group_recs[g]

            t_sc = time.perf_counter()
            blk_map: dict[int, np.ndarray] = {int(b): recs[i] for i, b in enumerate(c_blks.tolist())}

            # Assemble candidate exact keys (disk blocks + <B RAM tail)
            k_parts, v_parts, ks_parts, vs_parts, gidx_parts = [], [], [], [], []
            if c_blks.size > 0:
                k_parts.append(recs["k"].reshape(-1, D))
                v_parts.append(recs["v"].reshape(-1, D))
                ks_parts.append(recs["ks"].reshape(-1))
                vs_parts.append(recs["vs"].reshape(-1))
                gidx_parts.append((c_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
            if self._tail_n > 0:
                tn = self._tail_n
                k_parts.append(self._tail_k[g, :tn, :])
                v_parts.append(self._tail_v[g, :tn, :])
                ks_parts.append(self._tail_ks[g, :tn])
                vs_parts.append(self._tail_vs[g, :tn])
                gidx_parts.append(np.arange(nb * B, self.n_cold_tok, dtype=np.int32))

            if not k_parts:
                k_out_list.append(torch.empty((0, D), device=self.device, dtype=self.dtype))
                v_out_list.append(torch.empty((0, D), device=self.device, dtype=self.dtype))
                continue

            k_cand_np = k_parts[0] if len(k_parts) == 1 else np.concatenate(k_parts, axis=0)
            ks_cand_np = ks_parts[0] if len(ks_parts) == 1 else np.concatenate(ks_parts, axis=0)
            gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            nc = int(k_cand_np.shape[0])

            # Transfer int8 keys to GPU and score exact per-query-head top-K
            self.stat_pcie_bytes += k_cand_np.nbytes + ks_cand_np.nbytes
            k_gpu = torch.from_numpy(k_cand_np).to(self.device, torch.float32)
            ks_gpu = torch.from_numpy(ks_cand_np).to(self.device, torch.float32)
            scores = torch.matmul(q_grp[g], k_gpu.T) * ks_gpu[None, :]  # (N_Q, nc)
            k_take = min(self.k_per_query, nc)
            top_v, top_i = torch.topk(scores, k_take, dim=-1)
            top_gidx = gidx_cand[top_i.cpu().numpy()]  # (N_Q, k_take)
            top_sc = top_v.cpu().numpy()

            # Rank candidate centers by max score across queries so max_l4_tokens keeps highest-scoring spans
            flat_idx = top_gidx.reshape(-1)
            flat_sc = top_sc.reshape(-1)
            order = np.argsort(-flat_sc)
            flat_idx = flat_idx[order]

            # Expand [-1..+4] contiguous spans around top hits (vectorized priority dedup!)
            offsets = np.arange(self.expand_lo, self.expand_hi + 1, dtype=np.int32)
            expanded = np.clip(flat_idx[:, None] + offsets[None, :], 0, self.n_cold_tok - 1).reshape(-1)
            uniq_vals, first_pos = np.unique(expanded, return_index=True)
            if self.max_l4_tokens > 0 and uniq_vals.size > self.max_l4_tokens:
                # Keep top `max_l4_tokens` earliest-appearing (highest-score) unique token indices
                top_order = np.argpartition(first_pos, self.max_l4_tokens - 1)[: self.max_l4_tokens]
                sel_idx = np.sort(uniq_vals[top_order]).astype(np.int32)
            else:
                sel_idx = uniq_vals.astype(np.int32)
            self.stat_exact_score_sec += time.perf_counter() - t_sc

            # Gather exact int8 K/V for sel_idx (fetching any neighbor block missed in Stage 1)
            n_disk_tok = nb * B
            disk_sel = sel_idx[sel_idx < n_disk_tok]
            tail_sel = sel_idx[sel_idx >= n_disk_tok] - n_disk_tok

            gk_l, gv_l, gks_l, gvs_l = [], [], [], []
            if disk_sel.size > 0:
                need_b = np.unique(disk_sel // B).astype(np.int32)
                miss_b = np.array([b for b in need_b.tolist() if b not in blk_map], dtype=np.int32)
                if miss_b.size > 0:
                    t_io2 = time.perf_counter()
                    self.stat_blocks_read += int(miss_b.size)
                    extra = self._read_group_blocks(g, miss_b)
                    self.stat_nvme_read_sec += time.perf_counter() - t_io2
                    for ii, b in enumerate(miss_b.tolist()):
                        blk_map[b] = extra[ii]
                m_d = disk_sel.size
                kd = np.empty((m_d, D), dtype=np.int8)
                vd = np.empty((m_d, D), dtype=np.int8)
                ksd = np.empty((m_d,), dtype=np.float16)
                vsd = np.empty((m_d,), dtype=np.float16)
                b_ids = disk_sel // B
                t_offs = disk_sel % B
                ptr = 0
                for b in need_b.tolist():
                    rec = blk_map[b]
                    end = ptr
                    while end < m_d and int(b_ids[end]) == b:
                        end += 1
                    offs = t_offs[ptr:end]
                    kd[ptr:end] = rec["k"][offs]
                    vd[ptr:end] = rec["v"][offs]
                    ksd[ptr:end] = rec["ks"][offs]
                    vsd[ptr:end] = rec["vs"][offs]
                    ptr = end
                gk_l.append(kd); gv_l.append(vd); gks_l.append(ksd); gvs_l.append(vsd)

            if tail_sel.size > 0:
                gk_l.append(self._tail_k[g, tail_sel, :])
                gv_l.append(self._tail_v[g, tail_sel, :])
                gks_l.append(self._tail_ks[g, tail_sel])
                gvs_l.append(self._tail_vs[g, tail_sel])

            fk = gk_l[0] if len(gk_l) == 1 else np.concatenate(gk_l, axis=0)
            fv = gv_l[0] if len(gv_l) == 1 else np.concatenate(gv_l, axis=0)
            fks = gks_l[0] if len(gks_l) == 1 else np.concatenate(gks_l, axis=0)
            fvs = gvs_l[0] if len(gvs_l) == 1 else np.concatenate(gvs_l, axis=0)
            self.stat_pcie_bytes += fk.nbytes + fv.nbytes + fks.nbytes + fvs.nbytes

            # Dequantize paged K/V on GPU
            kt = torch.from_numpy(fk).to(self.device, self.dtype) * torch.from_numpy(fks).to(self.device, self.dtype)[:, None]
            vt = torch.from_numpy(fv).to(self.device, self.dtype) * torch.from_numpy(fvs).to(self.device, self.dtype)[:, None]
            k_out_list.append(kt)
            v_out_list.append(vt)
            max_m = max(max_m, int(kt.shape[0]))

        if max_m == 0:
            return None, None, None

        k_pad = torch.zeros((G, max_m, D), device=self.device, dtype=self.dtype)
        v_pad = torch.zeros((G, max_m, D), device=self.device, dtype=self.dtype)
        valid = torch.zeros((G, max_m), device=self.device, dtype=torch.bool)
        for g in range(G):
            mg = int(k_out_list[g].shape[0])
            if mg > 0:
                k_pad[g, :mg, :] = k_out_list[g]
                v_pad[g, :mg, :] = v_out_list[g]
                valid[g, :mg] = True

        # Prime decode L4 cache (for refresh_interval > 1)
        if self.refresh_interval > 1:
            self._dec_l4_k = k_pad
            self._dec_l4_v = v_pad
            self._dec_l4_valid = valid
            self._dec_l4_age = 0

        return k_pad, v_pad, valid

    def fetch_active_kv(
        self,
        q_rot: torch.Tensor,   # (H, L, D)
        k_cur: torch.Tensor,   # (G, L, D)
        v_cur: torch.Tensor,   # (G, L, D)
        *,
        query_l4: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Assemble active [L0_sink, L4_paged, L1_hot, cur] K/V and optional (1, H, L, K_tot) additive/bool mask."""
        G, L, D = k_cur.shape
        parts_k: list[torch.Tensor] = []
        parts_v: list[torch.Tensor] = []
        valid_parts: list[torch.Tensor] = []
        has_pad = False

        if self.n_sink > 0:
            parts_k.append(self.sink_k[:, : self.n_sink, :])
            parts_v.append(self.sink_v[:, : self.n_sink, :])
            valid_parts.append(torch.ones((G, self.n_sink), device=self.device, dtype=torch.bool))

        if query_l4 and self.enable_l4 and self.n_cold_tok > 0:
            kl4, vl4, vmask = self._query_l4(q_rot)
            if kl4 is not None:
                parts_k.append(kl4)
                parts_v.append(vl4)
                valid_parts.append(vmask)
                if not bool(vmask.all()):
                    has_pad = True

        if self.n_hot > 0:
            parts_k.append(self.hot_k[:, : self.n_hot, :])
            parts_v.append(self.hot_v[:, : self.n_hot, :])
            valid_parts.append(torch.ones((G, self.n_hot), device=self.device, dtype=torch.bool))

        parts_k.append(k_cur)
        parts_v.append(v_cur)
        valid_parts.append(torch.ones((G, L), device=self.device, dtype=torch.bool))

        K_all = torch.cat(parts_k, dim=1)  # (G, K_tot, D)
        V_all = torch.cat(parts_v, dim=1)
        K_tot = int(K_all.shape[1])

        if not has_pad and L == 1:
            return K_all, V_all, None

        # Build exact (1, H, L, K_tot) boolean mask: valid past slots + causal lower-triangle on cur L tokens
        v_all = torch.cat(valid_parts, dim=1)  # (G, K_tot)
        mask_g = v_all[:, None, :].expand(G, L, K_tot).clone()
        if L > 1:
            past_len = K_tot - L
            causal_cur = torch.tril(torch.ones((L, L), device=self.device, dtype=torch.bool))
            mask_g[:, :, past_len:] = causal_cur[None, :, :]
        # Expand G -> H (= G * n_rep)
        mask_h = mask_g[:, None, :, :].expand(G, self.n_rep, L, K_tot).reshape(1, self.n_q_heads, L, K_tot)
        return K_all, V_all, mask_h

    def snapshot_meta(self) -> dict[str, Any]:
        """Lightweight snapshot for read-only multi-question probing over the exact same prefilled repo."""
        return {
            "offset": self.offset,
            "n_sink": self.n_sink,
            "n_hot": self.n_hot,
            "n_cold_tok": self.n_cold_tok,
            "n_blocks": self.n_blocks,
            "tail_n": self._tail_n,
            "sink_k": self.sink_k[:, : self.n_sink, :].clone().cpu(),
            "sink_v": self.sink_v[:, : self.n_sink, :].clone().cpu(),
            "hot_k": self.hot_k[:, : self.n_hot, :].clone().cpu(),
            "hot_v": self.hot_v[:, : self.n_hot, :].clone().cpu(),
            "hot_pos": self.hot_pos[: self.n_hot].clone(),
            "tail_k": self._tail_k[:, : self._tail_n, :].copy(),
            "tail_v": self._tail_v[:, : self._tail_n, :].copy(),
            "tail_ks": self._tail_ks[:, : self._tail_n].copy(),
            "tail_vs": self._tail_vs[:, : self._tail_n].copy(),
            "tail_pos": self._tail_pos[: self._tail_n].copy(),
        }

    def restore_meta(self, snap: dict[str, Any]) -> None:
        self.offset = int(snap["offset"])
        self.n_sink = int(snap["n_sink"])
        self.n_hot = int(snap["n_hot"])
        self.n_cold_tok = int(snap["n_cold_tok"])
        self.n_blocks = int(snap["n_blocks"])
        self._tail_n = int(snap["tail_n"])
        if self.n_sink > 0:
            self.sink_k[:, : self.n_sink, :] = snap["sink_k"].to(self.device, self.dtype)
            self.sink_v[:, : self.n_sink, :] = snap["sink_v"].to(self.device, self.dtype)
        if self.n_hot > 0:
            self.hot_k[:, : self.n_hot, :] = snap["hot_k"].to(self.device, self.dtype)
            self.hot_v[:, : self.n_hot, :] = snap["hot_v"].to(self.device, self.dtype)
            self.hot_pos[: self.n_hot] = snap["hot_pos"]
        if self._tail_n > 0:
            tn = self._tail_n
            self._tail_k[:, :tn, :] = snap["tail_k"]
            self._tail_v[:, :tn, :] = snap["tail_v"]
            self._tail_ks[:, :tn] = snap["tail_ks"]
            self._tail_vs[:, :tn] = snap["tail_vs"]
            self._tail_pos[:tn] = snap["tail_pos"]
        self._dec_l4_k = None
        self._dec_l4_v = None
        self._dec_l4_valid = None
        self._dec_l4_age = 0


class HorizonGQACudaSession:
    """Multi-layer, multi-GPU HorizonKV CUDA session compatible with HF Transformers `past_key_values`."""

    def __init__(self, layers: list[HorizonGQACudaLayerCache], disk_dir: Optional[Path] = None):
        self.layers = layers
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx: int) -> HorizonGQACudaLayerCache:
        return self.layers[idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        idx = 0 if layer_idx is None else int(layer_idx)
        return int(self.layers[idx].offset)

    def get_query_offset(self, layer_idx: int | None = 0) -> int:
        return self.get_seq_length(0 if layer_idx is None else layer_idx)

    def get_mask_sizes(self, q_length: int, layer_idx: int | None = 0) -> tuple[int, int]:
        # HorizonGQACudaAttention builds its own exact sparse mask internally; return tiny (q_length, 0)
        # so transformers' create_causal_mask never allocates an O(T) mask tensor!
        return (int(q_length), 0)

    def get_max_cache_shape(self, layer_idx: int | None = 0) -> int | None:
        return None

    def set_refresh_interval(self, interval: int) -> None:
        for lc in self.layers:
            lc.refresh_interval = max(1, int(interval))
            lc._dec_l4_k = None
            lc._dec_l4_v = None
            lc._dec_l4_valid = None
            lc._dec_l4_age = 0

    def reset_telemetry(self) -> None:
        for lc in self.layers:
            lc.reset_telemetry()

    def stats(self) -> dict[str, Any]:
        gpu_b = sum(lc.gpu_kv_bytes() for lc in self.layers)
        host_b = sum(lc.host_bytes() for lc in self.layers)
        disk_b = sum(lc.disk_bytes() for lc in self.layers)
        scanned = sum(lc.stat_blocks_total_scanned for lc in self.layers)
        read_b = sum(lc.stat_blocks_read for lc in self.layers)
        pcie_b = sum(lc.stat_pcie_bytes for lc in self.layers)
        return {
            "offset": self.get_seq_length(),
            "gpu_kv_mib": round(gpu_b / (1024**2), 3),
            "l4_host_mib": round(host_b / (1024**2), 4),
            "l4_nvme_mib": round(disk_b / (1024**2), 2),
            "l4_queries": sum(lc.stat_l4_queries for lc in self.layers),
            "l4_cache_hits": sum(lc.stat_l4_cache_hits for lc in self.layers),
            "blocks_scanned": scanned,
            "blocks_read": read_b,
            "prune_ratio_pct": round(100.0 * (1.0 - read_b / max(1, scanned)), 2) if scanned > 0 else 0.0,
            "pcie_mib": round(pcie_b / (1024**2), 3),
            "box_scan_ms": round(sum(lc.stat_box_scan_sec for lc in self.layers) * 1000.0, 2),
            "nvme_read_ms": round(sum(lc.stat_nvme_read_sec for lc in self.layers) * 1000.0, 2),
            "exact_score_ms": round(sum(lc.stat_exact_score_sec for lc in self.layers) * 1000.0, 2),
        }

    def snapshot(self) -> list[dict[str, Any]]:
        return [lc.snapshot_meta() for lc in self.layers]

    def restore(self, snaps: list[dict[str, Any]]) -> None:
        for lc, s in zip(self.layers, snaps):
            lc.restore_meta(s)

    def save_session(self, session_dir: str | Path) -> Path:
        """Persist tiny hot GPU state + metadata while keeping NVMe .blk/.box files intact."""
        sdir = Path(session_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        meta_layers = []
        state_tensors: dict[str, Any] = {}
        for i, lc in enumerate(self.layers):
            lc.flush_nvme()
            lc._unlink_on_close = False
            for g in range(lc.n_kv_heads):
                blk_dst = sdir / f"layer_{i:03d}_g{g}.blk"
                if lc._blk_files[g] is not None and lc._blk_files[g].resolve() != blk_dst.resolve():
                    shutil.copy2(lc._blk_files[g], blk_dst)
            box_dst = sdir / f"layer_{i:03d}.box"
            if lc._box_file is not None and lc._box_file.resolve() != box_dst.resolve():
                shutil.copy2(lc._box_file, box_dst)
            meta_layers.append({
                "layer_idx": lc.layer_idx,
                "n_q_heads": lc.n_q_heads,
                "n_kv_heads": lc.n_kv_heads,
                "head_dim": lc.head_dim,
                "sink": lc.sink,
                "hot_window": lc.hot_window,
                "box_block_size": lc.box_block_size,
                "box_top_blocks": lc.box_top_blocks,
                "k_per_query": lc.k_per_query,
                "expand_lo": lc.expand_lo,
                "expand_hi": lc.expand_hi,
                "max_l4_tokens": lc.max_l4_tokens,
                "refresh_interval": lc.refresh_interval,
                "enable_l4": lc.enable_l4,
                "offset": lc.offset,
                "n_sink": lc.n_sink,
                "n_hot": lc.n_hot,
                "n_cold_tok": lc.n_cold_tok,
                "n_blocks": lc.n_blocks,
                "tail_n": lc._tail_n,
            })
            state_tensors[f"L{i}"] = {
                "sink_k": lc.sink_k[:, : lc.n_sink, :].cpu(),
                "sink_v": lc.sink_v[:, : lc.n_sink, :].cpu(),
                "hot_k": lc.hot_k[:, : lc.n_hot, :].cpu(),
                "hot_v": lc.hot_v[:, : lc.n_hot, :].cpu(),
                "hot_pos": lc.hot_pos[: lc.n_hot].clone(),
                "tail_k": torch.from_numpy(lc._tail_k[:, : lc._tail_n, :].copy()),
                "tail_v": torch.from_numpy(lc._tail_v[:, : lc._tail_n, :].copy()),
                "tail_ks": torch.from_numpy(lc._tail_ks[:, : lc._tail_n].copy()),
                "tail_vs": torch.from_numpy(lc._tail_vs[:, : lc._tail_n].copy()),
                "tail_pos": torch.from_numpy(lc._tail_pos[: lc._tail_n].copy()),
            }
        (sdir / "session_meta.json").write_text(json.dumps({"layers": meta_layers}, indent=2))
        torch.save(state_tensors, sdir / "hot_state.pt")
        return sdir

    @classmethod
    def load_session(
        cls,
        session_dir: str | Path,
        devices: list[torch.device],
        dtype: torch.dtype = torch.float16,
        refresh_interval: Optional[int] = None,
    ) -> "HorizonGQACudaSession":
        """Cold-open persisted NVMe session in milliseconds (zero cold bytes read into RAM/VRAM!)."""
        sdir = Path(session_dir)
        meta = json.loads((sdir / "session_meta.json").read_text())
        hot_blob = torch.load(sdir / "hot_state.pt", map_location="cpu", weights_only=True)
        layers: list[HorizonGQACudaLayerCache] = []
        _ensure_nofile(4096)
        for i, lm in enumerate(meta["layers"]):
            dev = devices[i] if i < len(devices) else devices[0]
            lc = HorizonGQACudaLayerCache(
                layer_idx=lm["layer_idx"],
                n_q_heads=lm["n_q_heads"],
                n_kv_heads=lm["n_kv_heads"],
                head_dim=lm["head_dim"],
                sink=lm["sink"],
                hot_window=lm["hot_window"],
                device=dev,
                dtype=dtype,
                disk_prefix=None,
                box_block_size=lm["box_block_size"],
                box_top_blocks=lm["box_top_blocks"],
                k_per_query=lm["k_per_query"],
                expand_lo=lm["expand_lo"],
                expand_hi=lm["expand_hi"],
                max_l4_tokens=lm["max_l4_tokens"],
                refresh_interval=refresh_interval if refresh_interval is not None else lm["refresh_interval"],
                enable_l4=lm["enable_l4"],
                unlink_on_close=False,
            )
            lc.disk_prefix = sdir / f"layer_{i:03d}"
            lc._box_file = sdir / f"layer_{i:03d}.box"
            if lc.enable_l4 and lc._box_file.exists():
                for g in range(lc.n_kv_heads):
                    bf = sdir / f"layer_{i:03d}_g{g}.blk"
                    lc._blk_files[g] = bf
                    lc._blk_fds[g] = os.open(str(bf), os.O_RDWR)
                    _fadvise_dontneed(lc._blk_fds[g], 0, 0)
                lc._box_fd = os.open(str(lc._box_file), os.O_RDWR)
                _fadvise_dontneed(lc._box_fd, 0, 0)
            lc.offset = lm["offset"]
            lc.n_sink = lm["n_sink"]
            lc.n_hot = lm["n_hot"]
            lc.n_cold_tok = lm["n_cold_tok"]
            lc.n_blocks = lm["n_blocks"]
            lc._tail_n = lm["tail_n"]
            st = hot_blob[f"L{i}"]
            if lc.n_sink > 0:
                lc.sink_k[:, : lc.n_sink, :] = st["sink_k"].to(dev, dtype)
                lc.sink_v[:, : lc.n_sink, :] = st["sink_v"].to(dev, dtype)
            if lc.n_hot > 0:
                lc.hot_k[:, : lc.n_hot, :] = st["hot_k"].to(dev, dtype)
                lc.hot_v[:, : lc.n_hot, :] = st["hot_v"].to(dev, dtype)
                lc.hot_pos[: lc.n_hot] = st["hot_pos"]
            if lc._tail_n > 0:
                tn = lc._tail_n
                lc._tail_k[:, :tn, :] = st["tail_k"].numpy()
                lc._tail_v[:, :tn, :] = st["tail_v"].numpy()
                lc._tail_ks[:, :tn] = st["tail_ks"].numpy()
                lc._tail_vs[:, :tn] = st["tail_vs"].numpy()
                lc._tail_pos[:tn] = st["tail_pos"].numpy()
            layers.append(lc)
        return cls(layers, disk_dir=sdir)

    def close(self) -> None:
        for lc in self.layers:
            lc.close()


class HorizonGQACudaAttention(nn.Module):
    """Zero-weight-copy drop-in wrapper around HF `Qwen2Attention` (multi-GPU safe)."""

    def __init__(self, orig_attn: nn.Module, layer_idx: int, l4_query_max_len: int = 256):
        super().__init__()
        self.orig = orig_attn
        self.layer_idx = int(layer_idx)
        self.l4_query_max_len = int(l4_query_max_len)
        self.head_dim = int(orig_attn.head_dim)
        self.n_q_heads = int(orig_attn.config.num_attention_heads)
        self.n_kv_heads = int(orig_attn.config.num_key_value_heads)
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.scaling = float(orig_attn.scaling)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not isinstance(past_key_values, HorizonGQACudaSession):
            return self.orig(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

        B, L, _ = hidden_states.shape
        assert B == 1, "HorizonGQACudaAttention expects batch size B=1"
        lc = past_key_values[self.layer_idx]
        hidden_shape = (B, L, -1, self.head_dim)

        q = self.orig.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # (1, H, L, D)
        k = self.orig.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # (1, G, L, D)
        v = self.orig.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)  # (1, G, L, D)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        do_l4 = (self.l4_query_max_len <= 0) or (L <= self.l4_query_max_len)
        K_all, V_all, attn_mask = lc.fetch_active_kv(q[0], k[0], v[0], query_l4=do_l4)

        # Expand G -> H zero-copy view for SDPA
        K_exp = K_all[:, None, :, :].expand(self.n_kv_heads, self.n_rep, -1, self.head_dim).reshape(1, self.n_q_heads, -1, self.head_dim)
        V_exp = V_all[:, None, :, :].expand(self.n_kv_heads, self.n_rep, -1, self.head_dim).reshape(1, self.n_q_heads, -1, self.head_dim)

        out = F.scaled_dot_product_attention(
            q, K_exp, V_exp, attn_mask=attn_mask, dropout_p=0.0, scale=self.scaling, is_causal=False
        )
        lc.update(k[0], v[0])

        out = out.transpose(1, 2).reshape(B, L, -1).contiguous()
        out = self.orig.o_proj(out)
        return out, None


def wrap_qwen2_with_horizonkv(
    model: nn.Module,
    *,
    disk_dir: Optional[str | Path] = None,
    sink: int = 16,
    hot_window: int = 512,
    box_block_size: int = 16,
    box_top_blocks: int = 48,
    k_per_query: int = 32,
    expand_lo: int = -1,
    expand_hi: int = 4,
    max_l4_tokens: int = 1024,
    refresh_interval: int = 1,
    enable_l4: bool = True,
    l4_query_max_len: int = 256,
    unlink_on_close: bool = True,
) -> HorizonGQACudaSession:
    """Wrap all Qwen2Attention layers in-place (zero weight copies, multi-GPU device aware)."""
    dec_layers = model.model.layers
    ddir = Path(disk_dir) if disk_dir is not None else None
    caches: list[HorizonGQACudaLayerCache] = []

    for i, layer in enumerate(dec_layers):
        attn = layer.self_attn
        orig = attn.orig if isinstance(attn, HorizonGQACudaAttention) else attn
        dev = orig.q_proj.weight.device
        dt = orig.q_proj.weight.dtype
        lc = HorizonGQACudaLayerCache(
            layer_idx=i,
            n_q_heads=int(orig.config.num_attention_heads),
            n_kv_heads=int(orig.config.num_key_value_heads),
            head_dim=int(orig.head_dim),
            sink=sink,
            hot_window=hot_window,
            device=dev,
            dtype=dt,
            disk_prefix=(ddir / f"layer_{i:03d}") if ddir is not None else None,
            box_block_size=box_block_size,
            box_top_blocks=box_top_blocks,
            k_per_query=k_per_query,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            max_l4_tokens=max_l4_tokens,
            refresh_interval=refresh_interval,
            enable_l4=enable_l4,
            unlink_on_close=unlink_on_close,
        )
        caches.append(lc)
        if not isinstance(attn, HorizonGQACudaAttention):
            layer.self_attn = HorizonGQACudaAttention(orig, layer_idx=i, l4_query_max_len=l4_query_max_len)

    return HorizonGQACudaSession(caches, disk_dir=ddir)


def get_layer_devices(model: nn.Module) -> list[torch.device]:
    devs = []
    for layer in model.model.layers:
        attn = layer.self_attn
        orig = attn.orig if isinstance(attn, HorizonGQACudaAttention) else attn
        devs.append(orig.q_proj.weight.device)
    return devs


@torch.no_grad()
def prefill_layerwise_l4(
    model: nn.Module,
    input_ids: torch.Tensor,  # (1, T) on CPU or GPU
    session: HorizonGQACudaSession,
    *,
    q_chunk: int = 1024,
    proj_chunk: int = 2048,
) -> torch.Tensor:
    """Zero-drift Layer-by-Layer Flash Prefill on multi-GPU CUDA (1/L transient GPU KV VRAM!).

    Computes 100% exact causal full-context attention one layer at a time, immediately spills
    cold KV blocks to NVMe Direct-I/O L4, frees the layer's full KV, and advances to the next layer.
    Returns final last-token logits `(1, vocab_size)` on CPU/last GPU.
    """
    m = model.model
    T = int(input_ids.shape[1])
    emb_dev = m.embed_tokens.weight.device
    # Keep running hidden states on CPU in fp16 (~210 MiB at 32K, ~420 MiB at 64K) so GPU VRAM stays flat!
    h_cpu = m.embed_tokens(input_ids.to(emb_dev)).to("cpu", non_blocking=False)  # (1, T, hidden)
    pos_ids_cpu = torch.arange(T, dtype=torch.long).unsqueeze(0)

    # Precompute RoPE (cos, sin) on CPU once (tiny: 2 * T * head_dim * 2B = ~32 MiB at 64K)
    rot_dev = next(m.rotary_emb.buffers()).device if list(m.rotary_emb.buffers()) else emb_dev
    cos_all, sin_all = m.rotary_emb(
        torch.empty((1, T, 1), device=rot_dev, dtype=h_cpu.dtype),
        pos_ids_cpu.to(rot_dev),
    )
    cos_cpu = cos_all.cpu()
    sin_cpu = sin_all.cpu()
    del cos_all, sin_all

    for i, layer in enumerate(m.layers):
        attn_mod = layer.self_attn
        orig = attn_mod.orig if isinstance(attn_mod, HorizonGQACudaAttention) else attn_mod
        dev = orig.q_proj.weight.device
        dt = orig.q_proj.weight.dtype
        n_q = int(orig.config.num_attention_heads)
        n_kv = int(orig.config.num_key_value_heads)
        n_rep = n_q // n_kv
        dh = int(orig.head_dim)
        scale = float(orig.scaling)

        # Pass 1: Project full K, V for this single layer ONLY (transient 1/28 of full KV!)
        # For 64K tokens, 1 layer K+V = 128 MiB -> easily fits on one T4!
        K_layer = torch.empty((1, n_kv, T, dh), device=dev, dtype=dt)
        V_layer = torch.empty((1, n_kv, T, dh), device=dev, dtype=dt)

        for s0 in range(0, T, proj_chunk):
            s1 = min(s0 + proj_chunk, T)
            x_c = h_cpu[:, s0:s1, :].to(dev, dt)
            x_norm = layer.input_layernorm(x_c)
            k_c = orig.k_proj(x_norm).view(1, s1 - s0, n_kv, dh).transpose(1, 2)
            v_c = orig.v_proj(x_norm).view(1, s1 - s0, n_kv, dh).transpose(1, 2)
            cos_c = cos_cpu[:, s0:s1, :].to(dev, dt)
            sin_c = sin_cpu[:, s0:s1, :].to(dev, dt)
            # Rotate k_c using dummy q of same shape or apply directly
            _, k_c = apply_rotary_pos_emb(k_c, k_c, cos_c, sin_c)
            K_layer[:, :, s0:s1, :] = k_c
            V_layer[:, :, s0:s1, :] = v_c

        # Pass 2: Exact causal chunked attention + MLP, updating h_cpu in-place!
        K_exp = K_layer[:, :, None, :, :].expand(1, n_kv, n_rep, T, dh).reshape(1, n_q, T, dh)
        V_exp = V_layer[:, :, None, :, :].expand(1, n_kv, n_rep, T, dh).reshape(1, n_q, T, dh)

        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            clen = s1 - s0
            x_c = h_cpu[:, s0:s1, :].to(dev, dt)
            residual = x_c
            x_norm = layer.input_layernorm(x_c)
            q_c = orig.q_proj(x_norm).view(1, clen, n_q, dh).transpose(1, 2)
            cos_c = cos_cpu[:, s0:s1, :].to(dev, dt)
            sin_c = sin_cpu[:, s0:s1, :].to(dev, dt)
            q_c, _ = apply_rotary_pos_emb(q_c, q_c, cos_c, sin_c)

            # Only attend to valid causal prefix [0 .. s1)
            k_pref = K_exp[:, :, :s1, :]
            v_pref = V_exp[:, :, :s1, :]
            # Exact causal mask for query positions [s0..s1) against keys [0..s1)
            q_pos = torch.arange(s0, s1, device=dev)[:, None]
            k_pos = torch.arange(0, s1, device=dev)[None, :]
            cmask = k_pos <= q_pos  # (clen, s1) bool
            att_out = F.scaled_dot_product_attention(
                q_c, k_pref, v_pref, attn_mask=cmask, dropout_p=0.0, scale=scale, is_causal=False
            )
            att_out = att_out.transpose(1, 2).reshape(1, clen, -1).contiguous()
            h_mid = residual + orig.o_proj(att_out)
            h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
            h_cpu[:, s0:s1, :] = h_out.cpu()

        # Pass 3: Populate O(1) GPU L0/L1 + spill cold blocks to NVMe L4, then immediately free full K/V!
        session[i].populate_from_full_layer(K_layer[0], V_layer[0])
        del K_exp, V_exp, K_layer, V_layer
        torch.cuda.empty_cache()

    # Final norm + lm_head on last token only
    norm_dev = m.norm.weight.device
    last_h = m.norm(h_cpu[:, -1:, :].to(norm_dev, m.norm.weight.dtype))
    logits = model.lm_head(last_h[:, -1, :])  # (1, vocab)
    return logits


@torch.no_grad()
def prefill_streaming_l4(
    model: nn.Module,
    input_ids: torch.Tensor,
    session: HorizonGQACudaSession,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Chunked streaming prefill (no layerwise prefill; L4 skipped when chunk > l4_query_max_len)."""
    T = int(input_ids.shape[1])
    emb_dev = model.model.embed_tokens.weight.device
    logits = None
    for s0 in range(0, T, chunk_size):
        s1 = min(s0 + chunk_size, T)
        out = model(
            input_ids=input_ids[:, s0:s1].to(emb_dev),
            past_key_values=session,
            use_cache=True,
        )
        logits = out.logits[:, -1, :]
    for lc in session.layers:
        lc.flush_nvme()
    return logits
