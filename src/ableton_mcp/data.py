"""Data pipeline: SQLite warp dataset → mel spectrograms + frame labels for TCN training.

Usage:
    python -m src.ableton_mcp.data prepare [--max-clips N] [--chunk-sec 10]
    python -m src.ableton_mcp.data info
"""

import argparse
import os
import sqlite3
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

DB_PATH = Path("data/warp_dataset.db")
PREPARED_DIR = Path("data/warp_prepared")

# Audio / spectrogram params
TARGET_SR = 44100
N_FFT = 2048
HOP_LENGTH = 441  # 10ms at 44.1kHz → 100 frames/sec
N_MELS = 128
FMIN = 20
FMAX = 16000

# Label params
SOFT_LABEL_CENTER = 1.0
SOFT_LABEL_NEIGHBOR = 0.25  # ±1 frame


def _sec_to_frame(sec: float) -> int:
    """Convert seconds to spectrogram frame index."""
    return int(round(sec * TARGET_SR / HOP_LENGTH))


def _load_audio_region(path: str, start_sec: float, end_sec: float) -> np.ndarray | None:
    """Load a region of audio, resampled to TARGET_SR."""
    if not os.path.exists(path):
        return None
    try:
        duration = end_sec - start_sec
        if duration <= 0:
            return None
        y, _ = librosa.load(path, sr=TARGET_SR, offset=start_sec, duration=duration, mono=True)
        if len(y) < HOP_LENGTH * 2:
            return None
        return y
    except Exception:
        return None


def _make_mel(y: np.ndarray) -> np.ndarray:
    """Compute log-mel spectrogram. Returns (n_mels, n_frames) float32."""
    S = librosa.feature.melspectrogram(
        y=y, sr=TARGET_SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db.astype(np.float32)


def _make_labels(n_frames: int, marker_secs: list[float], region_start: float) -> np.ndarray:
    """Create soft frame-level labels from marker positions.

    Args:
        n_frames: total spectrogram frames
        marker_secs: warp marker positions in seconds (absolute in audio)
        region_start: start of audio region in seconds (subtracted from marker positions)

    Returns:
        (n_frames,) float32 array with soft labels
    """
    labels = np.zeros(n_frames, dtype=np.float32)
    for sec in marker_secs:
        frame = _sec_to_frame(sec - region_start)
        if 0 <= frame < n_frames:
            labels[frame] = SOFT_LABEL_CENTER
            if frame > 0:
                labels[frame - 1] = max(labels[frame - 1], SOFT_LABEL_NEIGHBOR)
            if frame < n_frames - 1:
                labels[frame + 1] = max(labels[frame + 1], SOFT_LABEL_NEIGHBOR)
    return labels


def prepare_dataset(max_clips: int | None = None, chunk_sec: float = 10.0, min_markers: int = 3) -> None:
    """Extract mel spectrograms and labels from the warp dataset.

    Groups clips by source file so each audio is loaded only once (~500 files
    instead of ~40k individual loads). Each clip's marker region is chunked
    into fixed-length segments for uniform batching.

    Saves to PREPARED_DIR:
        chunks.npz  — mels (N, 128, T), labels (N, T), clip_ids, source_paths
    """
    db = sqlite3.connect(DB_PATH)

    # Get clips with manual warp markers (3+), grouped by source file
    clips = db.execute("""
        SELECT c.id, c.source_path, c.default_sample_rate
        FROM clips c
        WHERE c.markers_generated = 0
          AND c.source_path != ''
          AND c.default_sample_rate > 0
          AND c.id IN (
              SELECT clip_id FROM warp_markers GROUP BY clip_id HAVING COUNT(*) >= ?
          )
        ORDER BY c.source_path, c.id
    """, (min_markers,)).fetchall()

    if max_clips:
        clips = clips[:max_clips]

    # Group clips by source file
    from collections import defaultdict
    file_clips: dict[str, list[tuple[int, int]]] = defaultdict(list)  # path → [(clip_id, sr)]
    for clip_id, source_path, sr in clips:
        file_clips[source_path].append((clip_id, sr))

    print(f"Processing {len(clips)} clips across {len(file_clips)} source files into {chunk_sec}s chunks...")

    chunk_frames = _sec_to_frame(chunk_sec)
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    shard_size = 2000  # chunks per shard file
    shard_mels = []
    shard_labels = []
    shard_clip_ids = []
    shard_source_paths = []
    shard_idx = 0
    total_chunks = 0
    total_positive = 0
    skipped = 0

    def _flush_shard():
        nonlocal shard_idx, shard_mels, shard_labels, shard_clip_ids, shard_source_paths
        if not shard_mels:
            return
        np.savez_compressed(
            PREPARED_DIR / f"shard_{shard_idx:04d}.npz",
            mels=np.stack(shard_mels),
            labels=np.stack(shard_labels),
            clip_ids=np.array(shard_clip_ids),
            source_paths=np.array(shard_source_paths),
        )
        shard_idx += 1
        shard_mels.clear()
        shard_labels.clear()
        shard_clip_ids.clear()
        shard_source_paths.clear()

    for source_path in tqdm(file_clips, desc="Preparing"):
        clip_list = file_clips[source_path]

        # Get all markers for all clips from this source file
        clip_markers: dict[int, list[float]] = {}
        for clip_id, sr in clip_list:
            markers = db.execute(
                "SELECT sec_time FROM warp_markers WHERE clip_id = ? ORDER BY sec_time",
                (clip_id,),
            ).fetchall()
            marker_secs = [m[0] for m in markers]
            if len(marker_secs) >= min_markers:
                clip_markers[clip_id] = marker_secs

        if not clip_markers:
            skipped += len(clip_list)
            continue

        # Find the full time range across all clips from this file
        all_marker_secs = [s for secs in clip_markers.values() for s in secs]
        margin = chunk_sec * 0.5
        region_start = max(0, min(all_marker_secs) - margin)
        region_end = max(all_marker_secs) + margin

        # Load full audio region once
        y = _load_audio_region(source_path, region_start, region_end)
        if y is None:
            skipped += len(clip_list)
            continue

        # Compute mel spectrogram once for the full region
        full_mel = _make_mel(y)
        n_frames_total = full_mel.shape[1]

        # Merge all markers from all clips into one deduplicated set
        merged_markers = sorted(set(s for secs in clip_markers.values() for s in secs))
        labels = _make_labels(n_frames_total, merged_markers, region_start)

        # Split into chunks (one set per source file, not per clip)
        for start_frame in range(0, n_frames_total - chunk_frames // 2, chunk_frames):
            end_frame = min(start_frame + chunk_frames, n_frames_total)
            chunk_mel = full_mel[:, start_frame:end_frame]
            chunk_labels = labels[start_frame:end_frame]

            # Skip chunks with no markers
            if chunk_labels.max() < SOFT_LABEL_NEIGHBOR:
                continue

            # Pad if needed (last chunk)
            if chunk_mel.shape[1] < chunk_frames:
                pad_width = chunk_frames - chunk_mel.shape[1]
                chunk_mel = np.pad(chunk_mel, ((0, 0), (0, pad_width)), mode='constant', constant_values=-80.0)
                chunk_labels = np.pad(chunk_labels, (0, pad_width), mode='constant', constant_values=0.0)

            shard_mels.append(chunk_mel)
            shard_labels.append(chunk_labels)
            shard_clip_ids.append(0)  # no single clip_id for merged
            shard_source_paths.append(source_path)
            total_chunks += 1
            total_positive += int((chunk_labels >= SOFT_LABEL_CENTER).sum())

            if len(shard_mels) >= shard_size:
                _flush_shard()

    _flush_shard()
    db.close()

    if total_chunks == 0:
        print("No chunks produced. Check audio file availability.")
        return

    total_frames = total_chunks * chunk_frames
    print(f"\nChunks: {total_chunks} across {shard_idx} shards ({skipped} clips skipped)")
    print(f"Positive frames: {total_positive} / {total_frames} ({total_positive / total_frames * 100:.2f}%)")
    print(f"Distinct source files: {len(file_clips) - skipped}")


def _load_shards(path: Path | None = None, max_shards: int | None = None):
    """Load shard files and concatenate. Use max_shards to limit memory."""
    if path is None:
        path = PREPARED_DIR
    shards = sorted(path.glob("shard_*.npz"))
    if not shards:
        return None, None, None

    if max_shards:
        shards = shards[:max_shards]

    all_mels, all_labels, all_paths = [], [], []
    for shard in shards:
        data = np.load(shard, allow_pickle=True)
        all_mels.append(data["mels"])
        all_labels.append(data["labels"])
        all_paths.append(data["source_paths"])
    return np.concatenate(all_mels), np.concatenate(all_labels), np.concatenate(all_paths)


def _get_shard_index(path: Path | None = None):
    """Build index: source_paths per shard without loading data."""
    if path is None:
        path = PREPARED_DIR
    shards = sorted(path.glob("shard_*.npz"))
    index = []
    for shard in shards:
        data = np.load(shard, allow_pickle=True)
        index.append((shard, data["source_paths"]))
    return index


def run_info() -> None:
    """Show info about prepared dataset (loads one shard at a time)."""
    shards = sorted(PREPARED_DIR.glob("shard_*.npz"))
    if not shards:
        print(f"Not found in {PREPARED_DIR}. Run 'prepare' first.")
        return

    total_chunks = 0
    total_positive = 0
    total_soft = 0
    total_frames = 0
    all_sources = set()
    mel_shape = None
    total_size = 0

    for shard in shards:
        total_size += os.path.getsize(shard)
        data = np.load(shard, allow_pickle=True)
        mels = data["mels"]
        labels = data["labels"]
        total_chunks += len(mels)
        total_positive += int((labels >= SOFT_LABEL_CENTER).sum())
        total_soft += int(((labels >= SOFT_LABEL_NEIGHBOR) & (labels < SOFT_LABEL_CENTER)).sum())
        total_frames += labels.size
        all_sources.update(data["source_paths"])
        if mel_shape is None:
            mel_shape = mels.shape[1:]

    print(f"Shards: {len(shards)}")
    print(f"Chunks: {total_chunks}")
    print(f"Mel shape per chunk: {mel_shape}")
    print(f"Chunk duration: {mel_shape[1] * HOP_LENGTH / TARGET_SR:.1f}s")
    print(f"Positive frames (1.0): {total_positive}")
    print(f"Soft-label frames (0.25): {total_soft}")
    print(f"Total frames: {total_frames}")
    print(f"Positive ratio: {total_positive / total_frames * 100:.3f}%")
    print(f"Distinct source files: {len(all_sources)}")
    print(f"Total size: {total_size / 1e6:.1f} MB")


class WarpChunkDataset(Dataset):
    """PyTorch dataset for warp marker prediction training."""

    def __init__(self, mels: np.ndarray, labels: np.ndarray,
                 source_paths: np.ndarray | None = None, normalize: bool = True):
        self.mels = mels
        self.labels = labels
        self.source_paths = source_paths

        if normalize:
            # Per-dataset normalization
            self.mel_mean = float(mels.mean())
            self.mel_std = float(mels.std())
        else:
            self.mel_mean = 0.0
            self.mel_std = 1.0

    def __len__(self):
        return len(self.mels)

    def __getitem__(self, idx):
        mel = (self.mels[idx] - self.mel_mean) / (self.mel_std + 1e-8)
        label = self.labels[idx]
        return torch.from_numpy(mel.copy()), torch.from_numpy(label.copy())

    @staticmethod
    def load(path: Path | None = None, test_frac: float = 0.15, max_shards: int | None = None):
        """Load prepared data and split by source file (no leakage).

        Args:
            max_shards: limit number of shards to load (each ~2000 chunks, ~700MB).
                       Default None = all. Use 5-10 for quick experiments.

        Returns (train_dataset, test_dataset).
        """
        mels, labels, source_paths = _load_shards(path, max_shards=max_shards)
        if mels is None:
            raise FileNotFoundError(f"No shards in {path or PREPARED_DIR}")

        print(f"Loaded {len(mels)} chunks from {len(set(source_paths))} source files")

        # Split by source file to prevent leakage
        unique_files = list(set(source_paths))
        unique_files.sort()
        rng = np.random.RandomState(42)
        rng.shuffle(unique_files)
        n_test = max(1, int(len(unique_files) * test_frac))
        test_files = set(unique_files[:n_test])

        train_mask = np.array([p not in test_files for p in source_paths])
        test_mask = ~train_mask

        train_ds = WarpChunkDataset(mels[train_mask], labels[train_mask], source_paths[train_mask])
        # Use train stats for test normalization
        test_ds = WarpChunkDataset(mels[test_mask], labels[test_mask], source_paths[test_mask], normalize=False)
        test_ds.mel_mean = train_ds.mel_mean
        test_ds.mel_std = train_ds.mel_std

        print(f"Train: {len(train_ds)}, Test: {len(test_ds)}")
        return train_ds, test_ds


def main():
    parser = argparse.ArgumentParser(description="Warp marker data preparation")
    sub = parser.add_subparsers(dest="command")

    prep = sub.add_parser("prepare", help="Prepare mel chunks from warp dataset")
    prep.add_argument("--max-clips", type=int, help="Limit number of clips to process")
    prep.add_argument("--chunk-sec", type=float, default=10.0, help="Chunk duration in seconds")

    sub.add_parser("info", help="Show prepared dataset info")

    args = parser.parse_args()
    if args.command == "prepare":
        prepare_dataset(max_clips=args.max_clips, chunk_sec=args.chunk_sec)
    elif args.command == "info":
        run_info()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
