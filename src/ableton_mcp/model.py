"""Small TCN for warp marker prediction.

Usage:
    python -m src.ableton_mcp.model train [--epochs 50] [--lr 1e-3] [--batch 32]
    python -m src.ableton_mcp.model eval
    python -m src.ableton_mcp.model predict <audio_path> [--start SEC] [--end SEC]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.ableton_mcp.data import (
    PREPARED_DIR, TARGET_SR, HOP_LENGTH, N_MELS,
    WarpChunkDataset, _make_mel, _load_audio_region, _sec_to_frame,
    SOFT_LABEL_CENTER,
)

MODEL_DIR = Path("data/warp_model")


class TCNBlock(nn.Module):
    """Single TCN block: dilated causal conv → BN → ReLU → dropout → residual."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation  # causal padding
        self.conv = nn.Conv1d(channels, channels, kernel_size,
                              padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)
        self.padding = padding

    def forward(self, x):
        residual = x
        out = self.conv(x)
        # Remove future (causal: trim right side)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out + residual


class WarpTCN(nn.Module):
    """Temporal Convolutional Network for warp marker prediction.

    Input: (batch, n_mels, n_frames) mel spectrogram
    Output: (batch, n_frames) sigmoid probability per frame

    Architecture:
        1x1 conv to project mels → hidden channels
        Stack of dilated causal conv blocks (dilations 1,2,4,8,16,32,64)
        1x1 conv → sigmoid output
    """

    def __init__(self, n_mels: int = N_MELS, hidden: int = 64, n_layers: int = 7,
                 kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()

        # Input projection
        self.input_proj = nn.Conv1d(n_mels, hidden, 1)
        self.input_bn = nn.BatchNorm1d(hidden)

        # TCN blocks with exponentially increasing dilation
        self.blocks = nn.ModuleList([
            TCNBlock(hidden, kernel_size, dilation=2**i, dropout=dropout)
            for i in range(n_layers)
        ])

        # Output projection
        self.output_proj = nn.Conv1d(hidden, 1, 1)

        # Receptive field: kernel_size * sum(dilations) = 3 * (1+2+4+8+16+32+64) = 381 frames = 3.81s
        self.receptive_field = kernel_size * sum(2**i for i in range(n_layers))

    def forward(self, x):
        """Forward pass. x: (batch, n_mels, n_frames) → (batch, n_frames)"""
        h = F.relu(self.input_bn(self.input_proj(x)))
        for block in self.blocks:
            h = block(h)
        out = self.output_proj(h).squeeze(1)  # (batch, n_frames)
        return out  # raw logits, apply sigmoid in loss/inference

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class FocalLoss(nn.Module):
    """Focal loss for class-imbalanced binary classification.

    Reduces loss for well-classified examples, focusing on hard cases.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, pos_weight: float = 50.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        # Weighted BCE as base
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none',
            pos_weight=torch.tensor(self.pos_weight, device=logits.device),
        )
        # Focal modulation
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - p_t) ** self.gamma
        loss = self.alpha * focal_weight * bce
        return loss.mean()


def train(epochs: int = 50, lr: float = 1e-3, batch_size: int = 32,
          patience: int = 10, max_shards: int | None = 8,
          device: str | None = None) -> dict:
    """Train the TCN model.

    Args:
        max_shards: number of data shards to load (each ~2000 chunks, ~700MB).
            8 shards ≈ 16k chunks ≈ 5GB RAM. Set None for all data.
    """
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    train_ds, test_ds = WarpChunkDataset.load(max_shards=max_shards)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    model = WarpTCN().to(device)
    print(f"Parameters: {model.count_params():,}")
    print(f"Receptive field: {model.receptive_field} frames ({model.receptive_field * HOP_LENGTH / TARGET_SR:.2f}s)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = FocalLoss(pos_weight=50.0)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = 0.0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for mels, labels in train_loader:
            mels, labels = mels.to(device), labels.to(device)
            logits = model(mels)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(mels)
        train_loss /= len(train_ds)
        scheduler.step()

        # Eval
        metrics = evaluate(model, test_loader, device)
        f1 = metrics["f1"]

        print(f"Epoch {epoch:3d} | loss={train_loss:.4f} | "
              f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={f1:.3f} | "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        # Save best
        if f1 > best_f1:
            best_f1 = f1
            no_improve = 0
            torch.save({
                "model_state": model.state_dict(),
                "mel_mean": train_ds.mel_mean,
                "mel_std": train_ds.mel_std,
                "metrics": metrics,
                "epoch": epoch,
            }, MODEL_DIR / "best.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best F1={best_f1:.3f})")
                break

    # Save final metrics
    final = {"best_f1": best_f1, "best_epoch": epoch - no_improve, "total_epochs": epoch}
    with open(MODEL_DIR / "train_log.json", "w") as f:
        json.dump(final, f, indent=2)

    print(f"\nBest F1: {best_f1:.3f}")
    return final


def evaluate(model: WarpTCN, loader: DataLoader, device: str,
             threshold: float = 0.5, tolerance_frames: int = 10) -> dict:
    """Evaluate with tolerant matching (±100ms = ±10 frames at 10ms hop)."""
    model.eval()
    tp = fp = fn = 0

    with torch.no_grad():
        for mels, labels in loader:
            mels, labels = mels.to(device), labels.to(device)
            logits = model(mels)
            probs = torch.sigmoid(logits)

            for i in range(len(mels)):
                pred_frames = _peak_pick(probs[i].cpu().numpy(), threshold)
                true_frames = np.where(labels[i].cpu().numpy() >= SOFT_LABEL_CENTER)[0]

                matched_true = set()
                matched_pred = set()
                for pf in pred_frames:
                    for tf in true_frames:
                        if abs(pf - tf) <= tolerance_frames and tf not in matched_true:
                            matched_true.add(tf)
                            matched_pred.add(pf)
                            break

                tp += len(matched_pred)
                fp += len(pred_frames) - len(matched_pred)
                fn += len(true_frames) - len(matched_true)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _peak_pick(probs: np.ndarray, threshold: float = 0.5, min_dist: int = 10) -> list[int]:
    """Pick peaks from probability array.

    Args:
        probs: (n_frames,) array of probabilities
        threshold: minimum probability to consider
        min_dist: minimum distance between peaks in frames (100ms at 10ms hop)
    """
    peaks = []
    above = probs > threshold

    # Find contiguous regions above threshold, pick max within each
    i = 0
    while i < len(probs):
        if above[i]:
            # Find end of region
            j = i
            while j < len(probs) and above[j]:
                j += 1
            # Peak = argmax in region
            peak = i + np.argmax(probs[i:j])
            # Check min distance from last peak
            if not peaks or (peak - peaks[-1]) >= min_dist:
                peaks.append(int(peak))
            elif probs[peak] > probs[peaks[-1]]:
                peaks[-1] = int(peak)  # replace with stronger peak
            i = j
        else:
            i += 1

    return peaks


def predict_audio(audio_path: str, start_sec: float = 0, end_sec: float | None = None,
                  threshold: float = 0.3, device: str | None = None) -> list[float]:
    """Predict warp marker positions for an audio file.

    Returns list of marker positions in seconds.
    """
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    # Load model
    ckpt = torch.load(MODEL_DIR / "best.pt", map_location=device, weights_only=True)
    model = WarpTCN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    mel_mean = ckpt["mel_mean"]
    mel_std = ckpt["mel_std"]

    # Load audio
    if end_sec is None:
        import librosa
        duration = librosa.get_duration(path=audio_path)
        end_sec = duration

    y = _load_audio_region(audio_path, start_sec, end_sec)
    if y is None:
        print(f"Could not load audio: {audio_path}")
        return []

    # Mel spectrogram
    mel = _make_mel(y)
    mel = (mel - mel_mean) / (mel_std + 1e-8)

    # Run model
    mel_tensor = torch.from_numpy(mel).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(mel_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    # Peak pick
    peak_frames = _peak_pick(probs, threshold=threshold)

    # Convert to seconds
    markers = [start_sec + frame * HOP_LENGTH / TARGET_SR for frame in peak_frames]
    return markers


def run_eval(threshold: float = 0.5, max_shards: int | None = 8,
             device: str | None = None) -> None:
    """Load best model and evaluate on test set."""
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    ckpt = torch.load(MODEL_DIR / "best.pt", map_location=device, weights_only=True)
    model = WarpTCN().to(device)
    model.load_state_dict(ckpt["model_state"])

    _, test_ds = WarpChunkDataset.load(max_shards=max_shards)
    test_ds.mel_mean = ckpt["mel_mean"]
    test_ds.mel_std = ckpt["mel_std"]
    loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        metrics = evaluate(model, loader, device, threshold=thresh)
        print(f"thresh={thresh:.1f} | P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Warp marker TCN model")
    sub = parser.add_subparsers(dest="command")

    train_p = sub.add_parser("train", help="Train the TCN")
    train_p.add_argument("--epochs", type=int, default=50)
    train_p.add_argument("--lr", type=float, default=1e-3)
    train_p.add_argument("--batch", type=int, default=32)
    train_p.add_argument("--patience", type=int, default=10)
    train_p.add_argument("--max-shards", type=int, default=8, help="Max data shards (each ~2k chunks)")

    eval_p = sub.add_parser("eval", help="Evaluate best model")
    eval_p.add_argument("--threshold", type=float, default=0.5)
    eval_p.add_argument("--max-shards", type=int, default=8)

    pred_p = sub.add_parser("predict", help="Predict markers for audio")
    pred_p.add_argument("audio_path", type=str)
    pred_p.add_argument("--start", type=float, default=0)
    pred_p.add_argument("--end", type=float, default=None)
    pred_p.add_argument("--threshold", type=float, default=0.3)

    args = parser.parse_args()
    if args.command == "train":
        train(epochs=args.epochs, lr=args.lr, batch_size=args.batch,
              patience=args.patience, max_shards=args.max_shards)
    elif args.command == "eval":
        run_eval(threshold=args.threshold, max_shards=args.max_shards)
    elif args.command == "predict":
        markers = predict_audio(args.audio_path, start_sec=args.start, end_sec=args.end,
                                threshold=args.threshold)
        print(f"Predicted {len(markers)} markers:")
        for m in markers:
            print(f"  {m:.3f}s")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
