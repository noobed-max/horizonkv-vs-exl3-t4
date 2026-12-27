"""HorizonKV PyTorch / CUDA Port for Hybrid Gated-DeltaNet + Full-Attention Qwen3.5 / Qwen3.8-27B.

Adapts Ash Hart's HorizonKV (`DC-Box` NVMe Direct-I/O L4 + O(1) GPU L0/L1) directly onto
`Qwen3_5TextModel` (used by `unsloth/Qwen3.8-27B-unsloth-bnb-4bit`: 64 layers = 48 Gated
DeltaNet linear-attention layers + 16 full-attention GQA layers with output gating, QK-norm,
and partial RoPE).

  - All 48 Gated DeltaNet layers keep their native O(1) conv + recurrent states inside
    `DynamicCache` (and are cleanly snapshotted/restored/persisted alongside NVMe L4).
  - All 16 full-attention layers (`4 KV heads x 256 head_dim`, `24 Q heads`) are backed by
    `HorizonGQACudaLayerCache` (from `horizonkv_cuda_gqa.py`):
      * Strictly O(1) GPU KV VRAM: `16 sink + 512 hot` in `fp16` = **33.00 MiB** across all 16
        full-attention layers (vs ~4,037 MiB Stock Full-KV at 64.6K = **122.3x smaller**).
      * Strictly O(1) Permanent Host RAM (`0.000 MiB` after NVMe flush via `posix_fadvise`).
      * Batched CUDA `DC-Box` (`UB U Midpoint`, zero underestimation) + per-group contiguous
        QD=16 NVMe pread + exact int8 scoring + `[-1..+4]` span expansion.
  - Supports:
      1. Zero-drift Layer-by-Layer Flash Prefill (`prefill_layerwise_qwen38`, 1/16 transient KV)
      2. Standard Chunked Streaming Prefill (`prefill_streaming_qwen38`)
      3. Full Cold NVMe Session Persistence (`save_session` / `load_session`, including all 48
         DeltaNet recurrent states + 16 NVMe L4 indices)
      4. Multi-GPU `device_map="auto"` + 4-bit bitsandbytes weights (`compute_dtype=fp16`).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from horizonkv_cuda_gqa import (
    HorizonGQACudaLayerCache,
    _ensure_nofile,
    _fadvise_dontneed,
)


def gqa_sdpa_turing(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    scaling: float,
    is_causal: bool = False,
) -> torch.Tensor:
    """Memory-efficient GQA SDPA for NVIDIA Turing (sm_75).

    PyTorch's `F.scaled_dot_product_attention(..., enable_gqa=True)` silently drops out of
    xFormers `EFFICIENT_ATTENTION` on sm_75 into Math SDPA, materializing a 6x expanded K/V
    copy (~3.76 GiB @ 48K!). Grouping Q into `(B, G, R, D)` on L==1 or looping over G KV
    groups with zero-copy `.expand()` keeps xFormers active at <7 MiB extra VRAM & 3.5x faster.
    """
    B, H, Lq, D = query.shape
    G = key.shape[1]
    R = H // G
    if Lq == 1 and attn_mask is None and not is_causal:
        out = F.scaled_dot_product_attention(
            query.reshape(B, G, R, D), key, value, scale=scaling, is_causal=False
        )
        return out.reshape(B, H, 1, D)

    # Defense in depth: if attn_mask is None and kv_len > Lq during chunked causal prefill,
    # NEVER pass is_causal=True to PyTorch SDPA (which uses upper-left alignment!).
    # Build exact lower-right causal additive mask instead!
    kv_len = key.shape[2]
    eff_mask = attn_mask
    if eff_mask is None and is_causal and Lq > 1 and kv_len > Lq:
        q_pos = torch.arange(kv_len - Lq, kv_len, device=query.device)[:, None]
        k_pos = torch.arange(0, kv_len, device=query.device)[None, :]
        eff_mask = (k_pos <= q_pos)[None, None, :, :]
        is_causal = False

    # Convert bool mask to fp16/dtype additive mask so Turing EFFICIENT_ATTENTION accepts it
    if eff_mask is not None and eff_mask.dtype == torch.bool:
        eff_mask = torch.zeros(eff_mask.shape, device=query.device, dtype=query.dtype).masked_fill(
            ~eff_mask, float("-inf")
        )

    outs = []
    for g in range(G):
        qg = query[:, g * R : (g + 1) * R, :, :]
        kg = key[:, g : g + 1, :, :].expand(B, R, -1, D)
        vg = value[:, g : g + 1, :, :].expand(B, R, -1, D)
        mg = eff_mask[:, g * R : (g + 1) * R] if (eff_mask is not None and eff_mask.ndim == 4 and eff_mask.shape[1] == H) else eff_mask
        og = F.scaled_dot_product_attention(
            qg, kg, vg, attn_mask=mg, dropout_p=0.0, scale=scaling, is_causal=(is_causal and mg is None)
        )
        outs.append(og)
    return torch.cat(outs, dim=1)


def turing_gqa_sdpa_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    del dropout, kwargs
    q_len = query.shape[2]
    eff_causal = (is_causal if is_causal is not None else getattr(module, "is_causal", True))
    eff_causal = bool(q_len > 1 and attention_mask is None and eff_causal)
    sc = float(scaling) if scaling is not None else (query.shape[-1] ** -0.5)
    out = gqa_sdpa_turing(query, key, value, attention_mask, scaling=sc, is_causal=eff_causal)
    return out.transpose(1, 2).contiguous(), None


def register_turing_gqa_sdpa() -> str:
    """Register Turing-optimized zero-copy GQA SDPA in HF registries (including _global_mapping)."""
    ALL_ATTENTION_FUNCTIONS["turing_gqa_sdpa"] = turing_gqa_sdpa_forward
    ALL_MASK_ATTENTION_FUNCTIONS["turing_gqa_sdpa"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
    if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping"):
        ALL_MASK_ATTENTION_FUNCTIONS._global_mapping["turing_gqa_sdpa"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
    return "turing_gqa_sdpa"


def get_text_model(model: nn.Module) -> nn.Module:
    """Resolve `Qwen3_5TextModel` from either `Qwen3_5ForConditionalGeneration` or `Qwen3_5ForCausalLM`."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Could not resolve Qwen3_5TextModel from {type(model).__name__}")


def get_full_attn_indices(text_model: nn.Module) -> list[int]:
    return [
        i
        for i, layer in enumerate(text_model.layers)
        if getattr(layer, "block_type", None) == "full_attention"
    ]


def get_full_attn_devices(model: nn.Module) -> dict[int, torch.device]:
    tm = get_text_model(model)
    devs: dict[int, torch.device] = {}
    for i in get_full_attn_indices(tm):
        attn = tm.layers[i].self_attn
        orig = attn.orig if isinstance(attn, HorizonQwen38Attention) else attn
        devs[i] = orig.q_proj.weight.device
    return devs


def _linear_state_bytes(cache: DynamicCache) -> int:
    tot = 0
    for layer_c in cache.layers:
        for attr in ("conv_states", "recurrent_states"):
            st = getattr(layer_c, attr, None)
            if st is None:
                continue
            vals = st.values() if isinstance(st, dict) else (st if isinstance(st, (list, tuple)) else [st])
            for t in vals:
                if isinstance(t, torch.Tensor):
                    tot += t.numel() * t.element_size()
    return int(tot)


def snapshot_linear_states(cache: DynamicCache, linear_indices: list[int]) -> dict[int, dict[str, Any]]:
    """Clone all 48 Gated DeltaNet conv + recurrent state dicts to CPU so probes don't mutate shared state."""
    snap: dict[int, dict[str, Any]] = {}
    for idx in linear_indices:
        lc = cache.layers[idx]
        conv_src = getattr(lc, "conv_states", {})
        rec_src = getattr(lc, "recurrent_states", {})
        conv = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else None) for k, v in conv_src.items()}
        rec = {k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else None) for k, v in rec_src.items()}
        snap[idx] = {
            "conv_states": conv,
            "recurrent_states": rec,
            "is_conv_init": dict(getattr(lc, "is_conv_states_initialized", {})),
            "is_rec_init": dict(getattr(lc, "is_recurrent_states_initialized", {})),
            "has_prev": dict(getattr(lc, "has_previous_state", {})),
            "conv_kernel_size": dict(getattr(lc, "conv_kernel_size", {})),
        }
    return snap


def restore_linear_states(cache: DynamicCache, snap: dict[int, dict[str, Any]], layer_devs: dict[int, torch.device]) -> None:
    """Restore cloned DeltaNet state dicts back onto their exact CUDA devices (preserving static buffers)."""
    for idx, st in snap.items():
        lc = cache.layers[idx]
        dev = layer_devs.get(idx, getattr(lc, "device", None) or torch.device("cuda:0"))
        for k, v in st["conv_states"].items():
            if isinstance(v, torch.Tensor):
                cur = lc.conv_states.get(k)
                if isinstance(cur, torch.Tensor) and cur.shape == v.shape and cur.device == dev and cur.dtype == v.dtype:
                    cur.copy_(v, non_blocking=False)
                else:
                    lc.conv_states[k] = v.to(dev).clone()
                lc.device = dev
                lc.dtype = v.dtype
            else:
                lc.conv_states[k] = None
        for k, v in st["recurrent_states"].items():
            if isinstance(v, torch.Tensor):
                cur = lc.recurrent_states.get(k)
                if isinstance(cur, torch.Tensor) and cur.shape == v.shape and cur.device == dev and cur.dtype == v.dtype:
                    cur.copy_(v, non_blocking=False)
                else:
                    lc.recurrent_states[k] = v.to(dev).clone()
            else:
                lc.recurrent_states[k] = None
        for k, flag in st.get("is_conv_init", {}).items():
            lc.is_conv_states_initialized[k] = bool(flag)
        for k, flag in st.get("is_rec_init", {}).items():
            lc.is_recurrent_states_initialized[k] = bool(flag)
        for k, flag in st.get("has_prev", {}).items():
            lc.has_previous_state[k] = bool(flag)
        for k, ks in st.get("conv_kernel_size", {}).items():
            lc.conv_kernel_size[k] = ks


class HorizonQwen38Session(DynamicCache):
    """Hybrid DynamicCache: native O(1) DeltaNet linear states + HorizonKV NVMe L4 on full-attention layers."""

    def __init__(
        self,
        text_config: Any,
        hkv_layers: dict[int, HorizonGQACudaLayerCache],
        linear_devices: dict[int, torch.device],
        disk_dir: Optional[Path] = None,
    ):
        super().__init__(config=text_config)
        self.hkv_layers = hkv_layers
        self.full_indices = sorted(hkv_layers.keys())
        self.linear_indices = [
            i for i, t in enumerate(text_config.layer_types) if t == "linear_attention"
        ]
        self.linear_devices = linear_devices
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self.hkv_layers:
            return int(self.hkv_layers[layer_idx].offset)
        return int(self.hkv_layers[self.full_indices[0]].offset)

    def get_query_offset(self, layer_idx: int | None = 0) -> int:
        return self.get_seq_length(0 if layer_idx is None else layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int | None = 0) -> tuple[int, int]:
        # Full-attention layers build their own sparse mask internally; keep HF mask O(query_length)
        return (int(query_length), 0)

    def set_refresh_interval(self, interval: int) -> None:
        for lc in self.hkv_layers.values():
            lc.refresh_interval = max(1, int(interval))
            lc._dec_l4_k = None
            lc._dec_l4_v = None
            lc._dec_l4_valid = None
            lc._dec_l4_age = 0

    def reset_telemetry(self) -> None:
        for lc in self.hkv_layers.values():
            lc.reset_telemetry()

    def stats(self) -> dict[str, Any]:
        hkv_list = [self.hkv_layers[i] for i in self.full_indices]
        gpu_kv_b = sum(lc.gpu_kv_bytes() for lc in hkv_list)
        lin_b = _linear_state_bytes(self)
        host_b = sum(lc.host_bytes() for lc in hkv_list)
        disk_b = sum(lc.disk_bytes() for lc in hkv_list)
        scanned = sum(lc.stat_blocks_total_scanned for lc in hkv_list)
        read_b = sum(lc.stat_blocks_read for lc in hkv_list)
        pcie_b = sum(lc.stat_pcie_bytes for lc in hkv_list)
        return {
            "offset": self.get_seq_length(),
            "full_attn_gpu_kv_mib": round(gpu_kv_b / (1024**2), 3),
            "linear_ssm_gpu_mib": round(lin_b / (1024**2), 2),
            "total_gpu_state_mib": round((gpu_kv_b + lin_b) / (1024**2), 2),
            "l4_host_mib": round(host_b / (1024**2), 4),
            "l4_nvme_mib": round(disk_b / (1024**2), 2),
            "l4_queries": sum(lc.stat_l4_queries for lc in hkv_list),
            "l4_cache_hits": sum(lc.stat_l4_cache_hits for lc in hkv_list),
            "blocks_scanned": scanned,
            "blocks_read": read_b,
            "prune_ratio_pct": round(100.0 * (1.0 - read_b / max(1, scanned)), 2) if scanned > 0 else 0.0,
            "pcie_mib": round(pcie_b / (1024**2), 3),
            "box_scan_ms": round(sum(lc.stat_box_scan_sec for lc in hkv_list) * 1000.0, 2),
            "nvme_read_ms": round(sum(lc.stat_nvme_read_sec for lc in hkv_list) * 1000.0, 2),
            "exact_score_ms": round(sum(lc.stat_exact_score_sec for lc in hkv_list) * 1000.0, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "hkv": {i: self.hkv_layers[i].snapshot_meta() for i in self.full_indices},
            "linear": snapshot_linear_states(self, self.linear_indices),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        for i in self.full_indices:
            self.hkv_layers[i].restore_meta(snap["hkv"][i])
        restore_linear_states(self, snap["linear"], self.linear_devices)

    def save_session(self, session_dir: str | Path) -> Path:
        """Persist 48 DeltaNet states + 16 O(1) hot KV states while keeping NVMe .blk/.box intact."""
        sdir = Path(session_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        meta_layers = []
        state_tensors: dict[str, Any] = {
            "linear": snapshot_linear_states(self, self.linear_indices),
            "hkv": {},
        }
        for i in self.full_indices:
            lc = self.hkv_layers[i]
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
            state_tensors["hkv"][f"L{i}"] = {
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
        text_config: Any,
        full_devices: dict[int, torch.device],
        linear_devices: dict[int, torch.device],
        dtype: torch.dtype = torch.float16,
        refresh_interval: Optional[int] = None,
    ) -> "HorizonQwen38Session":
        """Cold-open persisted hybrid NVMe session in milliseconds (zero cold KV loaded!)."""
        sdir = Path(session_dir)
        meta = json.loads((sdir / "session_meta.json").read_text())
        hot_blob = torch.load(sdir / "hot_state.pt", map_location="cpu", weights_only=False)
        hkv_layers: dict[int, HorizonGQACudaLayerCache] = {}
        _ensure_nofile(4096)

        for lm in meta["layers"]:
            i = int(lm["layer_idx"])
            dev = full_devices[i]
            lc = HorizonGQACudaLayerCache(
                layer_idx=i,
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
            st = hot_blob["hkv"][f"L{i}"]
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
            hkv_layers[i] = lc

        sess = cls(text_config, hkv_layers, linear_devices, disk_dir=sdir)
        restore_linear_states(sess, hot_blob["linear"], linear_devices)
        return sess

    def close(self) -> None:
        for lc in self.hkv_layers.values():
            lc.close()


class HorizonQwen38Attention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around `Qwen3_5Attention` (handles output gate + QK-norm + partial RoPE)."""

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
        if not isinstance(past_key_values, HorizonQwen38Session):
            return self.orig(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )

        B, L, _ = hidden_states.shape
        assert B == 1, "HorizonQwen38Attention expects batch size B=1"
        lc = past_key_values.hkv_layers[self.layer_idx]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # Exact Qwen3.5 / Qwen3.8 QKV + output gate + QK-norm + partial RoPE
        q_raw, gate = torch.chunk(
            self.orig.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        q = self.orig.q_norm(q_raw.view(hidden_shape)).transpose(1, 2)             # (1, H, L, D)
        k = self.orig.k_norm(self.orig.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)  # (1, G, L, D)
        v = self.orig.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)     # (1, G, L, D)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        do_l4 = (self.l4_query_max_len <= 0) or (L <= self.l4_query_max_len)
        K_all, V_all, attn_mask = lc.fetch_active_kv(q[0], k[0], v[0], query_l4=do_l4)

        K_exp = K_all[:, None, :, :].expand(self.n_kv_heads, self.n_rep, -1, self.head_dim).reshape(1, self.n_q_heads, -1, self.head_dim)
        V_exp = V_all[:, None, :, :].expand(self.n_kv_heads, self.n_rep, -1, self.head_dim).reshape(1, self.n_q_heads, -1, self.head_dim)

        out = F.scaled_dot_product_attention(
            q, K_exp, V_exp, attn_mask=attn_mask, dropout_p=0.0, scale=self.scaling, is_causal=False
        )
        lc.update(k[0], v[0])

        out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        out = out * torch.sigmoid(gate)
        out = self.orig.o_proj(out)
        return out, None


def get_linear_attn_devices(model: nn.Module) -> dict[int, torch.device]:
    tm = get_text_model(model)
    devs: dict[int, torch.device] = {}
    for i, layer in enumerate(tm.layers):
        if getattr(layer, "block_type", None) == "linear_attention":
            devs[i] = layer.input_layernorm.weight.device
    return devs


def wrap_qwen38_with_horizonkv(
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
    kv_dtype: torch.dtype = torch.float16,
) -> HorizonQwen38Session:
    """Wrap all 16 full-attention layers of Qwen3.8-27B in-place (zero weight copies, 4-bit safe)."""
    tm = get_text_model(model)
    ddir = Path(disk_dir) if disk_dir is not None else None
    hkv_layers: dict[int, HorizonGQACudaLayerCache] = {}
    linear_devs = get_linear_attn_devices(model)

    for i in get_full_attn_indices(tm):
        layer = tm.layers[i]
        attn = layer.self_attn
        orig = attn.orig if isinstance(attn, HorizonQwen38Attention) else attn
        dev = layer.input_layernorm.weight.device
        lc = HorizonGQACudaLayerCache(
            layer_idx=i,
            n_q_heads=int(orig.config.num_attention_heads),
            n_kv_heads=int(orig.config.num_key_value_heads),
            head_dim=int(orig.head_dim),
            sink=sink,
            hot_window=hot_window,
            device=dev,
            dtype=kv_dtype,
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
        hkv_layers[i] = lc
        if not isinstance(attn, HorizonQwen38Attention):
            layer.self_attn = HorizonQwen38Attention(orig, layer_idx=i, l4_query_max_len=l4_query_max_len)

    return HorizonQwen38Session(tm.config, hkv_layers, linear_devs, disk_dir=ddir)


@torch.no_grad()
def prefill_layerwise_qwen38(
    model: nn.Module,
    input_ids: torch.Tensor,  # (1, T)
    session: HorizonQwen38Session,
    *,
    q_chunk: int = 1024,
    proj_chunk: int = 2048,
    linear_chunk: int = 1024,
    kv_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Zero-drift Layer-by-Layer Flash Prefill on hybrid 48-DeltaNet + 16-FullAttn Qwen3.8-27B.

    - Linear-attention layers stream through `linear_chunk` updating O(1) DeltaNet states natively.
    - Full-attention layers materialize ONLY 1 layer of full K/V transiently (`252 MiB` @ 64.6K),
      compute exact causal SDPA, spill cold `int8` blocks to NVMe L4, and immediately free K/V!
    """
    tm = get_text_model(model)
    T = int(input_ids.shape[1])
    emb_dev = tm.embed_tokens.weight.device
    # Embed in chunks so transient embed VRAM stays tiny
    h_chunks = []
    for s0 in range(0, T, proj_chunk):
        s1 = min(s0 + proj_chunk, T)
        h_chunks.append(tm.embed_tokens(input_ids[:, s0:s1].to(emb_dev)).to("cpu", kv_dtype))
    h_cpu = torch.cat(h_chunks, dim=1)  # (1, T, hidden_size) fp16 in CPU RAM
    del h_chunks

    # Precompute 3D mRoPE (cos, sin) for text positions on CPU once (~16 MiB @ 64.6K!)
    pos_1d = torch.arange(T, dtype=torch.long)
    pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)
    rot_dev = next(tm.rotary_emb.buffers()).device if list(tm.rotary_emb.buffers()) else emb_dev
    cos_all, sin_all = tm.rotary_emb(
        torch.empty((1, T, 1), device=rot_dev, dtype=kv_dtype),
        pos_3d.to(rot_dev),
    )
    cos_cpu = cos_all.cpu().to(kv_dtype)
    sin_cpu = sin_all.cpu().to(kv_dtype)
    del cos_all, sin_all

    for i, layer in enumerate(tm.layers):
        dev = layer.input_layernorm.weight.device
        if i % 8 == 0:
            print(f"  [hkv layerwise] layer {i:2d}/{len(tm.layers)} ...", flush=True)
        if getattr(layer, "block_type", None) == "linear_attention":
            # Stream O(1) Gated DeltaNet + MLP chunk by chunk
            for s0 in range(0, T, linear_chunk):
                s1 = min(s0 + linear_chunk, T)
                x_c = h_cpu[:, s0:s1, :].to(dev, kv_dtype)
                residual = x_c
                x_norm = layer.input_layernorm(x_c)
                h_lin = layer.linear_attn(
                    hidden_states=x_norm,
                    cache_params=session,
                    attention_mask=None,
                )
                h_mid = residual + h_lin
                h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
                h_cpu[:, s0:s1, :] = h_out.to("cpu", kv_dtype)
            continue

        # Full-attention layer: exact 3-pass layerwise flash prefill -> NVMe L4
        attn_mod = layer.self_attn
        orig = attn_mod.orig if isinstance(attn_mod, HorizonQwen38Attention) else attn_mod
        n_q = int(orig.config.num_attention_heads)
        n_kv = int(orig.config.num_key_value_heads)
        n_rep = n_q // n_kv
        dh = int(orig.head_dim)
        scale = float(orig.scaling)

        K_layer = torch.empty((1, n_kv, T, dh), device=dev, dtype=kv_dtype)
        V_layer = torch.empty((1, n_kv, T, dh), device=dev, dtype=kv_dtype)

        # Pass 1: Project full K, V for this single layer only
        for s0 in range(0, T, proj_chunk):
            s1 = min(s0 + proj_chunk, T)
            clen = s1 - s0
            x_c = h_cpu[:, s0:s1, :].to(dev, kv_dtype)
            x_norm = layer.input_layernorm(x_c)
            k_c = orig.k_norm(orig.k_proj(x_norm).view(1, clen, n_kv, dh)).transpose(1, 2)
            v_c = orig.v_proj(x_norm).view(1, clen, n_kv, dh).transpose(1, 2)
            cos_c = cos_cpu[:, s0:s1, :].to(dev, kv_dtype)
            sin_c = sin_cpu[:, s0:s1, :].to(dev, kv_dtype)
            _, k_c = apply_rotary_pos_emb(k_c, k_c, cos_c, sin_c)
            K_layer[:, :, s0:s1, :] = k_c.to(kv_dtype)
            V_layer[:, :, s0:s1, :] = v_c.to(kv_dtype)

        # Pass 2: Exact causal chunked attention + gate + o_proj + MLP (zero-copy Turing GQA SDPA!)
        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            clen = s1 - s0
            x_c = h_cpu[:, s0:s1, :].to(dev, kv_dtype)
            residual = x_c
            x_norm = layer.input_layernorm(x_c)
            q_raw, gate = torch.chunk(
                orig.q_proj(x_norm).view(1, clen, -1, dh * 2), 2, dim=-1
            )
            gate = gate.reshape(1, clen, -1)
            q_c = orig.q_norm(q_raw.view(1, clen, n_q, dh)).transpose(1, 2)
            cos_c = cos_cpu[:, s0:s1, :].to(dev, kv_dtype)
            sin_c = sin_cpu[:, s0:s1, :].to(dev, kv_dtype)
            q_c, _ = apply_rotary_pos_emb(q_c, q_c, cos_c, sin_c)

            k_pref = K_layer[:, :, :s1, :]
            v_pref = V_layer[:, :, :s1, :]
            q_pos = torch.arange(s0, s1, device=dev)[:, None]
            k_pos = torch.arange(0, s1, device=dev)[None, :]
            cmask = (k_pos <= q_pos)[None, None, :, :]
            att_out = gqa_sdpa_turing(
                q_c.to(kv_dtype), k_pref, v_pref, attn_mask=cmask, scaling=scale, is_causal=False
            )
            att_out = att_out.transpose(1, 2).reshape(1, clen, -1).contiguous()
            att_out = att_out * torch.sigmoid(gate)
            h_mid = residual + orig.o_proj(att_out)
            h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
            h_cpu[:, s0:s1, :] = h_out.to("cpu", kv_dtype)

        # Pass 3: Populate O(1) GPU L0/L1 + spill cold blocks to NVMe L4, then free full K/V immediately!
        session.hkv_layers[i].populate_from_full_layer(K_layer[0], V_layer[0])
        del K_layer, V_layer
        torch.cuda.empty_cache()

    norm_dev = tm.norm.weight.device
    last_h = tm.norm(h_cpu[:, -1:, :].to(norm_dev, kv_dtype))
    lm_head_dev = model.lm_head.weight.device
    logits = model.lm_head(last_h.to(lm_head_dev))[:, -1, :]
    return logits


@torch.no_grad()
def forward_text_lm(
    model: nn.Module,
    input_ids: torch.Tensor,
    past_key_values: Any = None,
) -> tuple[torch.Tensor, Any]:
    """Run text-only forward pass on `Qwen3_5ForConditionalGeneration` (works even after dropping vision)."""
    tm = get_text_model(model)
    emb_dev = tm.embed_tokens.weight.device
    out = tm(input_ids=input_ids.to(emb_dev), past_key_values=past_key_values, use_cache=True)
    last_h = out.last_hidden_state[:, -1:, :].to(model.lm_head.weight.device)
    logits = model.lm_head(last_h)[:, -1, :]  # (1, vocab)
    return logits, out.past_key_values


@torch.no_grad()
def prefill_streaming_qwen38(
    model: nn.Module,
    input_ids: torch.Tensor,
    session: HorizonQwen38Session,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Chunked streaming prefill (no layerwise flash prefill)."""
    T = int(input_ids.shape[1])
    logits = None
    for s0 in range(0, T, chunk_size):
        s1 = min(s0 + chunk_size, T)
        logits, _ = forward_text_lm(model, input_ids[:, s0:s1], past_key_values=session)
    for lc in session.hkv_layers.values():
        lc.flush_nvme()
    return logits
