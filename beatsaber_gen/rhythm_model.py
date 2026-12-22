"""PyTorch GPU/CPU multi-task rhythm & choreography predictors (BiGRU and 18M-param Transformer-BiGRU)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

from .audio_io import APP_ROOT
from .features import FEATURE_DIM, STEM_FEATURE_DIM

DIFF_INDEX: Dict[str, int] = {"Hard": 0, "Expert": 1, "ExpertPlus": 2}
MODEL_PATH = APP_ROOT / "models" / "rhythm_gru.pt"

# 8 targets: [hit, double, same_hand, arc_start, chain, bomb, high_row, outer_lane]
TARGET_DIM = 8


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RhythmBiGRU(nn.Module):
    """Compact BiGRU predictor (legacy v1 compatible)."""

    def __init__(
        self,
        in_dim: int = 18,
        hidden_dim: int = 96,
        num_layers: int = 2,
        out_dim: int = 3,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.15 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h, _ = self.gru(h)
        return self.head(h)


class RhythmTransformerGRU(nn.Module):
    """Smart Conv1d + 3-layer BiGRU + 4-layer TransformerEncoder (~18M params) for 8 musical targets."""

    def __init__(
        self,
        in_dim: int = STEM_FEATURE_DIM + 3,
        hidden_dim: int = 384,
        num_layers: int = 3,
        nhead: int = 8,
        attn_layers: int = 4,
        out_dim: int = TARGET_DIM,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=8),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.conv_norm = nn.LayerNorm(hidden_dim)

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.15 if num_layers > 1 else 0.0,
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 3,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=attn_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.conv_norm(h + c)
        g, _ = self.gru(h)
        h = self.attn(h + g)
        return self.head(h)


RhythmModel = Union[RhythmBiGRU, RhythmTransformerGRU]


def append_diff_onehot(feats: np.ndarray, difficulty: str) -> np.ndarray:
    """Append 3-dim difficulty one-hot to (N, D) array -> (N, D+3)."""
    n = feats.shape[0]
    diff_oh = np.zeros((n, 3), dtype=np.float32)
    diff_oh[:, DIFF_INDEX[difficulty]] = 1.0
    return np.concatenate([feats, diff_oh], axis=1)


def load_rhythm_model(model_path: Path = MODEL_PATH) -> Optional[RhythmModel]:
    if not model_path.is_file():
        return None
    device = get_device()
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    arch = state.get("arch", "bigru")
    in_dim = int(state.get("in_dim", 18))
    out_dim = int(state.get("out_dim", 3))

    if arch == "transformer_gru":
        model: RhythmModel = RhythmTransformerGRU(
            in_dim=in_dim,
            hidden_dim=int(state.get("hidden_dim", 384)),
            num_layers=int(state.get("num_layers", 3)),
            nhead=int(state.get("nhead", 8)),
            attn_layers=int(state.get("attn_layers", 4)),
            out_dim=out_dim,
        )
    else:
        model = RhythmBiGRU(
            in_dim=in_dim,
            hidden_dim=int(state.get("hidden_dim", 96)),
            num_layers=int(state.get("num_layers", 2)),
            out_dim=out_dim,
        )
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_rhythm_probs(
    model: RhythmModel,
    feats: np.ndarray,
    difficulty: str,
) -> np.ndarray:
    """Run model on GPU/CPU in chunks (max 512 slots with overlap) -> (N, 8) probabilities."""
    device = next(model.parameters()).device
    expected_in = getattr(model, "in_dim", STEM_FEATURE_DIM + 3)
    need_f = expected_in - 3
    if feats.shape[1] >= need_f:
        feat_use = feats[:, :need_f]
    else:
        feat_use = np.zeros((feats.shape[0], need_f), dtype=np.float32)
        feat_use[:, : feats.shape[1]] = feats
    x_np = append_diff_onehot(feat_use, difficulty)
    n = x_np.shape[0]

    # Process long songs in sliding windows of 512 slots if Transformer attention is used
    win = 512
    step = 384
    out_dim = getattr(model, "out_dim", 3)

    if n <= win:
        x = torch.from_numpy(x_np).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            probs = torch.sigmoid(model(x)[0]).float().cpu().numpy()
    else:
        acc = np.zeros((n, out_dim), dtype=np.float32)
        wsum = np.zeros(n, dtype=np.float32)
        starts = list(range(0, n, step))
        if starts[-1] + win < n:
            starts.append(max(0, n - win))
        for idx, s in enumerate(starts):
            e = min(n, s + win)
            x = torch.from_numpy(x_np[s:e]).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = torch.sigmoid(model(x)[0]).float().cpu().numpy()
            w = np.ones(e - s, dtype=np.float32)
            if idx > 0:
                fade = min(64, (e - s) // 2)
                w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if idx < len(starts) - 1:
                fade = min(64, (e - s) // 2)
                w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            acc[s:e] += p * w[:, None]
            wsum[s:e] += w
        probs = acc / np.maximum(wsum[:, None], 1e-6)

    # Pad to 8 columns if legacy 3-column model is loaded
    if probs.shape[1] < TARGET_DIM:
        padded = np.zeros((n, TARGET_DIM), dtype=np.float32)
        padded[:, : probs.shape[1]] = probs
        return padded
    return probs
