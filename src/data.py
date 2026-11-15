"""Dataset loading: audio files -> MFCC sequences + binary labels."""

from __future__ import annotations

import os

import numpy as np

from src.features import extract_mfcc_sequence

HEALTHY, DISORDER = 0, 1


def load_dataset(
    data_dir,
    healthy_prefix="hv",
    disorder_prefix="vd",
    sr=16000,
    n_mfcc=40,
    max_len=100,
    limit_per_class=None,
    cache=None,
):
    """Load ``.wav`` files from ``data_dir`` and return ``(X, y)``.

    Labels are derived from the file name prefix:
    ``healthy_prefix`` -> 0 (healthy), ``disorder_prefix`` -> 1 (pathological).
    Files with other prefixes are skipped.

    Parameters
    ----------
    limit_per_class : int, optional
        Load at most this many files per class (handy for quick smoke tests).
    cache : str, optional
        Path of an ``.npz`` file. If it exists (and was created with the same
        feature settings) it is loaded instead of re-extracting features.
    """
    params = np.array([sr, n_mfcc, max_len, limit_per_class or -1])

    if cache and os.path.exists(cache):
        stored = np.load(cache, allow_pickle=False)
        if "params" in stored and np.array_equal(stored["params"], params):
            print(f"Loaded cached features from {cache}")
            return stored["X"], stored["y"]
        print("Cache found but feature settings differ; re-extracting features.")

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Data directory '{data_dir}' not found. See the 'Data' section of the README."
        )

    files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".wav"))
    print(f"Found {len(files)} .wav files in '{data_dir}'. Extracting MFCC features...")

    X, y = [], []
    counts = {HEALTHY: 0, DISORDER: 0}
    unlabeled, failed = 0, 0

    for name in files:
        if name.startswith(healthy_prefix):
            label = HEALTHY
        elif name.startswith(disorder_prefix):
            label = DISORDER
        else:
            unlabeled += 1
            continue

        if limit_per_class is not None and counts[label] >= limit_per_class:
            continue

        try:
            X.append(extract_mfcc_sequence(os.path.join(data_dir, name), sr, n_mfcc, max_len))
        except Exception as exc:  # unreadable / corrupted audio
            print(f"  Warning: could not read '{name}': {exc}")
            failed += 1
            continue

        y.append(label)
        counts[label] += 1

    if not X:
        raise RuntimeError(
            "No labeled audio files were loaded. Check --data-dir and the "
            "--healthy-prefix / --disorder-prefix options."
        )

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int32)

    print(
        f"Loaded {len(y)} files (healthy: {counts[HEALTHY]}, disorder: {counts[DISORDER]}); "
        f"skipped {unlabeled} without a recognised prefix, {failed} unreadable."
    )

    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez_compressed(cache, X=X, y=y, params=params)
        print(f"Saved feature cache to {cache}")

    return X, y
