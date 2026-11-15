"""Audio loading, MFCC sequence extraction and feature normalization."""

from __future__ import annotations

import numpy as np


def extract_mfcc_sequence(file_path, sr=16000, n_mfcc=40, max_len=100):
    """Load an audio file and return a fixed-length MFCC sequence.

    The signal is resampled to ``sr`` Hz, converted to ``n_mfcc`` MFCCs
    (librosa defaults: hop length 512), then zero-padded or truncated to
    ``max_len`` time steps.

    Returns an array of shape ``(max_len, n_mfcc)``.
    """
    import librosa  # imported lazily so the rest of the package works without librosa

    y, sr = librosa.load(file_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T  # (time, n_mfcc)

    if mfcc.shape[0] < max_len:
        mfcc = np.pad(mfcc, ((0, max_len - mfcc.shape[0]), (0, 0)), mode="constant")
    else:
        mfcc = mfcc[:max_len, :]
    return mfcc.astype(np.float32)


def fit_normalizer(X_train, eps=1e-8):
    """Per-coefficient mean/std computed on the *training* data only.

    Zero-padded frames are ignored when computing the statistics, so padding does
    not distort them. Fitting on the training fold only avoids information
    leakage from the test fold.
    """
    valid = np.abs(X_train).sum(axis=-1) > 0  # (N, T): True for real frames
    frames = X_train[valid]  # (n_valid_frames, n_mfcc)
    mean = frames.mean(axis=0)
    std = frames.std(axis=0) + eps
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalizer(X, mean, std):
    """Standardize MFCCs and keep padded frames at exactly zero."""
    valid = np.abs(X).sum(axis=-1) > 0
    X_norm = (X - mean) / std
    X_norm[~valid] = 0.0
    return X_norm.astype(np.float32)
