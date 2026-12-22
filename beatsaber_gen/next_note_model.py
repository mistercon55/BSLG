"""Bidirectional Multi-Hand MaskGIT Flow Transformer for Beat Saber choreography (L/R cells & directions)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .audio_io import APP_ROOT
from .features import FLOW_FEATURE_DIM
from .rhythm_model import DIFF_INDEX, get_device

NEXT_NOTE_MODEL_PATH = APP_ROOT / "models" / "next_note.pt"

# Vocab sizes: 12 cells (0..11) + REST(12) + MASK(13); 9 dirs (0..8) + REST(9) + MASK(10)
NUM_CELLS = 12
CELL_REST = 12
CELL_MASK = 13

NUM_DIRS = 9
DIR_REST = 9
DIR_MASK = 10


def quantize_dt_slots(dt_slots: int) -> int:
    """Quantize beat-grid delta in 1/4-beat slots to 0..16."""
    if dt_slots <= 0:
        return 0
    if dt_slots <= 8:
        return dt_slots
    if dt_slots <= 12:
        return 9 + (dt_slots - 9) // 2
    if dt_slots <= 24:
        return 11 + (dt_slots - 13) // 4
    if dt_slots <= 48:
        return 14 + (dt_slots - 25) // 12
    return 16


class MultiHandFlowTransformer(nn.Module):
    """Bidirectional Conv1d + Transformer predicting joint (L/R hand, cell, dir) over 66-ch stem/Mel/Chroma."""

    def __init__(
        self,
        audio_dim: int = FLOW_FEATURE_DIM,
        d_model: int = 320,
        nhead: int = 8,
        num_layers: int = 6,
        max_len: int = 96,
    ) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.d_model = d_model
        self.max_len = max_len

        self.l_cell_emb = nn.Embedding(NUM_CELLS + 2, 32)
        self.l_dir_emb = nn.Embedding(NUM_DIRS + 2, 24)
        self.r_cell_emb = nn.Embedding(NUM_CELLS + 2, 32)
        self.r_dir_emb = nn.Embedding(NUM_DIRS + 2, 24)

        self.double_emb = nn.Embedding(2, 16)
        self.dt_prev_emb = nn.Embedding(17, 20)
        self.dt_next_emb = nn.Embedding(17, 20)
        self.bar_slot_emb = nn.Embedding(16, 24)
        self.diff_emb = nn.Embedding(3, 16)

        in_proj_dim = 32 + 24 + 32 + 24 + 16 + 20 + 20 + 24 + 16 + audio_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_proj_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=8),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.conv_norm = nn.LayerNorm(d_model)

        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)

        self.hand_head = nn.Linear(d_model, 2)
        self.l_cell_head = nn.Linear(d_model, NUM_CELLS)
        self.l_dir_head = nn.Linear(d_model, NUM_DIRS)
        self.r_cell_head = nn.Linear(d_model, NUM_CELLS)
        self.r_dir_head = nn.Linear(d_model, NUM_DIRS)

    def forward(
        self,
        l_cell_in: torch.Tensor,
        l_dir_in: torch.Tensor,
        r_cell_in: torch.Tensor,
        r_dir_in: torch.Tensor,
        is_double: torch.Tensor,
        dt_prev: torch.Tensor,
        dt_next: torch.Tensor,
        bar_slot: torch.Tensor,
        diff_id: torch.Tensor,
        audio_feat: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_len = l_cell_in.size(1)
        x = torch.cat(
            [
                self.l_cell_emb(l_cell_in),
                self.l_dir_emb(l_dir_in),
                self.r_cell_emb(r_cell_in),
                self.r_dir_emb(r_dir_in),
                self.double_emb(is_double),
                self.dt_prev_emb(dt_prev),
                self.dt_next_emb(dt_next),
                self.bar_slot_emb(bar_slot),
                self.diff_emb(diff_id),
                audio_feat,
            ],
            dim=-1,
        )
        h = self.in_proj(x)
        c = self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.conv_norm(h + c) + self.pos_emb[:, :seq_len, :]
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.out_norm(h)
        return (
            self.hand_head(h),
            self.l_cell_head(h),
            self.l_dir_head(h),
            self.r_cell_head(h),
            self.r_dir_head(h),
        )


def load_flow_model(model_path: Path = NEXT_NOTE_MODEL_PATH) -> Optional[MultiHandFlowTransformer]:
    if not model_path.is_file():
        return None
    device = get_device()
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    if state.get("arch") != "multihand_maskgit":
        return None
    model = MultiHandFlowTransformer(
        audio_dim=int(state.get("audio_dim", FLOW_FEATURE_DIM)),
        d_model=int(state.get("d_model", 320)),
        nhead=int(state.get("nhead", 8)),
        num_layers=int(state.get("num_layers", 6)),
        max_len=int(state.get("max_len", 96)),
    )
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    return model


# Vision-block eye-level cell indices: (1,1)->4, (2,1)->7
_FORBIDDEN_CELL_IDXS = (4, 7)
_ERGONOMIC_L_CELLS = (0, 1, 2, 3, 5, 6, 8)
_ERGONOMIC_R_CELLS = (3, 5, 6, 8, 9, 10, 11)


@torch.no_grad()
def predict_flow_sequence(
    model: MultiHandFlowTransformer,
    event_slots: np.ndarray,      # (N,) int slot indices on 1/16 grid
    is_double_arr: np.ndarray,    # (N,) int 0/1
    flow_features: np.ndarray,    # (M_slots, D) audio features
    difficulty: str,
    n_iters: int = 4,
    anchor_l_cell: Optional[np.ndarray] = None,
    anchor_l_dir: Optional[np.ndarray] = None,
    anchor_r_cell: Optional[np.ndarray] = None,
    anchor_r_dir: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run iterative ergonomics-masked MaskGIT refinement across overlapping 64-event windows."""
    n = len(event_slots)
    if n == 0:
        return {
            "hand_probs": np.zeros((0, 2), dtype=np.float32),
            "l_cell_log": np.zeros((0, NUM_CELLS), dtype=np.float32),
            "l_dir_log": np.zeros((0, NUM_DIRS), dtype=np.float32),
            "r_cell_log": np.zeros((0, NUM_CELLS), dtype=np.float32),
            "r_dir_log": np.zeros((0, NUM_DIRS), dtype=np.float32),
        }

    device = next(model.parameters()).device
    diff_id = DIFF_INDEX[difficulty]
    win = min(64, model.max_len)
    stride = 48

    # Build full-sequence structural metadata
    n_f, f_dim = flow_features.shape
    need_dim = model.audio_dim
    slots_clamped = np.clip(event_slots, 0, max(0, n_f - 1))
    if f_dim >= need_dim:
        ev_audio = flow_features[slots_clamped, :need_dim].astype(np.float32)
    else:
        ev_audio = np.zeros((n, need_dim), dtype=np.float32)
        ev_audio[:, :f_dim] = flow_features[slots_clamped]

    dt_prev = np.empty(n, dtype=np.int64)
    dt_next = np.empty(n, dtype=np.int64)
    dt_prev[0] = 16
    dt_next[-1] = 16
    for i in range(1, n):
        dt_prev[i] = quantize_dt_slots(int(event_slots[i] - event_slots[i - 1]))
    for i in range(n - 1):
        dt_next[i] = quantize_dt_slots(int(event_slots[i + 1] - event_slots[i]))
    bar_slot = (event_slots % 16).astype(np.int64)

    out_hand = np.zeros((n, 2), dtype=np.float32)
    out_lc = np.zeros((n, NUM_CELLS), dtype=np.float32)
    out_ld = np.zeros((n, NUM_DIRS), dtype=np.float32)
    out_rc = np.zeros((n, NUM_CELLS), dtype=np.float32)
    out_rd = np.zeros((n, NUM_DIRS), dtype=np.float32)
    counts = np.zeros(n, dtype=np.float32)

    # Global committed anchor tokens so overlapping windows stay coherent across bar boundaries
    if anchor_l_cell is not None and anchor_l_dir is not None and anchor_r_cell is not None and anchor_r_dir is not None:
        locked_l_cell = np.asarray(anchor_l_cell, dtype=np.int64).copy()
        locked_l_dir = np.asarray(anchor_l_dir, dtype=np.int64).copy()
        locked_r_cell = np.asarray(anchor_r_cell, dtype=np.int64).copy()
        locked_r_dir = np.asarray(anchor_r_dir, dtype=np.int64).copy()
    else:
        locked_l_cell = np.full(n, CELL_MASK, dtype=np.int64)
        locked_l_dir = np.full(n, DIR_MASK, dtype=np.int64)
        locked_r_cell = np.full(n, CELL_MASK, dtype=np.int64)
        locked_r_dir = np.full(n, DIR_MASK, dtype=np.int64)

    # Pre-mask unreachable cells for each hand in intermediate MaskGIT commits
    l_valid_mask = np.full(NUM_CELLS, -1e4, dtype=np.float32)
    r_valid_mask = np.full(NUM_CELLS, -1e4, dtype=np.float32)
    for ci in _ERGONOMIC_L_CELLS:
        l_valid_mask[ci] = 0.0
    for ci in _ERGONOMIC_R_CELLS:
        r_valid_mask[ci] = 0.0

    starts = [0] if n <= win else list(range(0, n, stride))
    if len(starts) > 1 and starts[-1] + win < n:
        starts.append(max(0, n - win))

    for s in starts:
        e = min(n, s + win)
        L = e - s
        lc_in = locked_l_cell[s:e].copy()
        ld_in = locked_l_dir[s:e].copy()
        rc_in = locked_r_cell[s:e].copy()
        rd_in = locked_r_dir[s:e].copy()
        dbl_w = is_double_arr[s:e].astype(np.int64)

        t_dbl = torch.from_numpy(dbl_w).unsqueeze(0).to(device)
        t_dp = torch.from_numpy(dt_prev[s:e]).unsqueeze(0).to(device)
        t_dn = torch.from_numpy(dt_next[s:e]).unsqueeze(0).to(device)
        t_bs = torch.from_numpy(bar_slot[s:e]).unsqueeze(0).to(device)
        t_df = torch.full((1, L), diff_id, dtype=torch.long, device=device)
        t_af = torch.from_numpy(ev_audio[s:e]).unsqueeze(0).to(device)

        fixed_mask = (lc_in != CELL_MASK) | (rc_in != CELL_MASK)

        for it in range(max(1, n_iters)):
            t_lc = torch.from_numpy(lc_in).unsqueeze(0).to(device)
            t_ld = torch.from_numpy(ld_in).unsqueeze(0).to(device)
            t_rc = torch.from_numpy(rc_in).unsqueeze(0).to(device)
            t_rd = torch.from_numpy(rd_in).unsqueeze(0).to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                h_l, lc_l, ld_l, rc_l, rd_l = model(
                    t_lc, t_ld, t_rc, t_rd, t_dbl, t_dp, t_dn, t_bs, t_df, t_af
                )

            h_p = torch.softmax(h_l[0].float(), dim=-1).cpu().numpy()
            lc_np = lc_l[0].float().cpu().numpy()
            ld_np = ld_l[0].float().cpu().numpy()
            rc_np = rc_l[0].float().cpu().numpy()
            rd_np = rd_l[0].float().cpu().numpy()

            # Mask vision-block eye-level cells (1,1) and (2,1) out of MaskGIT outputs
            lc_np[:, _FORBIDDEN_CELL_IDXS] -= 1e4
            rc_np[:, _FORBIDDEN_CELL_IDXS] -= 1e4

            # Compute softmax probs & confidence for MaskGIT progressive token commit
            if it < n_iters - 1:
                reveal_frac = float(it + 1) / float(n_iters)
                target_reveal = min(L, max(1, int(round(L * reveal_frac))))

                confs = np.zeros(L, dtype=np.float32)
                lc_safe = lc_np + l_valid_mask[None, :]
                rc_safe = rc_np + r_valid_mask[None, :]
                pred_lc = np.argmax(lc_safe, axis=-1)
                pred_ld = np.argmax(ld_np, axis=-1)
                pred_rc = np.argmax(rc_safe, axis=-1)
                pred_rd = np.argmax(rd_np, axis=-1)

                lc_p = np.max(np.exp(lc_safe - np.max(lc_safe, axis=-1, keepdims=True)), axis=-1)
                lc_p /= np.sum(np.exp(lc_safe - np.max(lc_safe, axis=-1, keepdims=True)), axis=-1)
                rc_p = np.max(np.exp(rc_safe - np.max(rc_safe, axis=-1, keepdims=True)), axis=-1)
                rc_p /= np.sum(np.exp(rc_safe - np.max(rc_safe, axis=-1, keepdims=True)), axis=-1)

                for j in range(L):
                    if fixed_mask[j]:
                        confs[j] = 99.0
                    elif dbl_w[j] == 1:
                        confs[j] = 0.5 * float(lc_p[j] + rc_p[j]) + 0.35
                    else:
                        confs[j] = float(max(h_p[j, 0] * lc_p[j], h_p[j, 1] * rc_p[j]))

                top_indices = np.argsort(confs)[-target_reveal:]
                for j in top_indices:
                    if fixed_mask[j]:
                        continue
                    fixed_mask[j] = True
                    if dbl_w[j] == 1:
                        cl = int(pred_lc[j])
                        cr = int(pred_rc[j])
                        # Enforce strict horizontal separation lx < rx when committing double anchors
                        if (cl // 3) >= (cr // 3):
                            cl = min(cl, 3 + (cl % 3))
                            cr = max(cr, 6 + (cr % 3))
                            if cl in _FORBIDDEN_CELL_IDXS:
                                cl = 3
                            if cr in _FORBIDDEN_CELL_IDXS:
                                cr = 6
                        lc_in[j], ld_in[j] = cl, int(pred_ld[j])
                        rc_in[j], rd_in[j] = cr, int(pred_rd[j])
                    elif h_p[j, 0] >= h_p[j, 1]:
                        lc_in[j], ld_in[j] = int(pred_lc[j]), int(pred_ld[j])
                        rc_in[j], rd_in[j] = CELL_REST, DIR_REST
                    else:
                        lc_in[j], ld_in[j] = CELL_REST, DIR_REST
                        rc_in[j], rd_in[j] = int(pred_rc[j]), int(pred_rd[j])

        # Center-weighted overlap accumulation (prioritize final refined pass)
        w = np.ones(L, dtype=np.float32)
        if L > 16 and len(starts) > 1:
            fade = min(12, L // 4)
            if s > 0:
                w[:fade] = np.linspace(0.25, 1.0, fade, dtype=np.float32)
            if e < n:
                w[-fade:] = np.linspace(1.0, 0.25, fade, dtype=np.float32)

        # Log-softmax per event for clean additive beam-search log-likelihood integration
        def _log_softmax(a: np.ndarray) -> np.ndarray:
            mx = np.max(a, axis=-1, keepdims=True)
            shifted = a - mx
            return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

        out_hand[s:e] += h_p * w[:, None]
        out_lc[s:e] += _log_softmax(lc_np) * w[:, None]
        out_ld[s:e] += _log_softmax(ld_np) * w[:, None]
        out_rc[s:e] += _log_softmax(rc_np) * w[:, None]
        out_rd[s:e] += _log_softmax(rd_np) * w[:, None]
        counts[s:e] += w

        # Carry trailing overlapping context into next window
        locked_l_cell[s:e] = lc_in
        locked_l_dir[s:e] = ld_in
        locked_r_cell[s:e] = rc_in
        locked_r_dir[s:e] = rd_in

    denom = np.maximum(counts[:, None], 1e-6)
    return {
        "hand_probs": (out_hand / denom).astype(np.float32),
        "l_cell_log": (out_lc / denom).astype(np.float32),
        "l_dir_log": (out_ld / denom).astype(np.float32),
        "r_cell_log": (out_rc / denom).astype(np.float32),
        "r_dir_log": (out_rd / denom).astype(np.float32),
    }
