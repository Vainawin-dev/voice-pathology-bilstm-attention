"""Stratified k-fold cross-validation for voice pathology detection.

Usage (from the repository root):

    python -m src.run_cv --data-dir data/voice_audio

Quick smoke test (a few files, few epochs):

    python -m src.run_cv --data-dir data/voice_audio --limit-per-class 50 --folds 2 --epochs 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random

# Must be set before TensorFlow is imported (reproducibility / quieter logs).
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import load_dataset
from src.features import apply_normalizer, fit_normalizer
from src.metrics import METRIC_KEYS, compute_metrics, format_summary_table, summarize
from src.plots import plot_confusion_matrix, plot_metric_comparison

DEFAULT_MODELS = ["BiLSTM-SA", "BiLSTM", "LSTM", "ResNet", "RNN", "GRU"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--data-dir", required=True, help="Folder with .wav files (labels come from file-name prefixes).")
    p.add_argument("--healthy-prefix", default="hv", help="File-name prefix of healthy recordings (default: hv).")
    p.add_argument("--disorder-prefix", default="vd", help="File-name prefix of pathological recordings (default: vd).")
    p.add_argument("--cache", default=None, help="Optional .npz path to cache extracted MFCC features.")
    p.add_argument("--limit-per-class", type=int, default=None, help="Use at most N files per class (smoke tests).")
    # features
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--n-mfcc", type=int, default=40)
    p.add_argument("--max-len", type=int, default=100, help="Time steps per sequence (pad / truncate).")
    p.add_argument("--no-normalize", action="store_true", help="Disable per-coefficient standardization.")
    # training
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=DEFAULT_MODELS)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--patience", type=int, default=15, help="Early-stopping patience (epochs).")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument(
        "--val-mode",
        choices=["train_split", "test_fold"],
        default="train_split",
        help=(
            "Data used for early stopping. 'train_split' (default): a validation split taken from the "
            "training data of each fold. 'test_fold': the held-out fold itself (the protocol used for the "
            "numbers reported in the thesis; optimistic, kept only for reproduction)."
        ),
    )
    p.add_argument("--val-fraction", type=float, default=0.1, help="Validation share of the training data.")
    # output
    p.add_argument("--out-dir", default="results")
    return p.parse_args()


def set_seed(seed):
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Imported here so that `--help` works without TensorFlow installed.
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    from src.models import IMAGE_INPUT_MODELS, MODEL_BUILDERS

    set_seed(args.seed)

    X, y = load_dataset(
        args.data_dir,
        healthy_prefix=args.healthy_prefix,
        disorder_prefix=args.disorder_prefix,
        sr=args.sr,
        n_mfcc=args.n_mfcc,
        max_len=args.max_len,
        limit_per_class=args.limit_per_class,
        cache=args.cache,
    )
    print(f"Dataset: X={X.shape}, y={y.shape} | healthy={int((y == 0).sum())}, disorder={int((y == 1).sum())}")

    fold_results = {m: {k: [] for k in METRIC_KEYS} for m in args.models}
    pooled = {m: {"true": [], "pred": []} for m in args.models}
    fold_rows = []

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    print(f"\n{'=' * 60}\nStarting {args.folds}-fold cross-validation (val-mode: {args.val_mode})\n{'=' * 60}")

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\nFold {fold}/{args.folds}")
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Normalization statistics come from the training data only (no test leakage).
        if not args.no_normalize:
            mean, std = fit_normalizer(X_train)
            X_train = apply_normalizer(X_train, mean, std)
            X_test = apply_normalizer(X_test, mean, std)

        if args.val_mode == "train_split":
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=args.val_fraction, stratify=y_train, random_state=args.seed
            )
        else:  # 'test_fold': early stopping monitors the held-out fold (thesis protocol)
            X_fit, y_fit, X_val, y_val = X_train, y_train, X_test, y_test

        for name in args.models:
            if name in IMAGE_INPUT_MODELS:
                fit_x, val_x, test_x = X_fit[..., None], X_val[..., None], X_test[..., None]
            else:
                fit_x, val_x, test_x = X_fit, X_val, X_test

            model = MODEL_BUILDERS[name](fit_x.shape[1:])
            early_stop = EarlyStopping(
                monitor="val_loss", patience=args.patience, restore_best_weights=True, verbose=0
            )
            model.fit(
                fit_x,
                y_fit,
                validation_data=(val_x, y_val),
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[early_stop],
                verbose=0,
            )
            y_pred = (model.predict(test_x, verbose=0).ravel() > 0.5).astype(int)

            m = compute_metrics(y_test, y_pred)
            for k in METRIC_KEYS:
                fold_results[name][k].append(m[k])
            pooled[name]["true"].extend(y_test.tolist())
            pooled[name]["pred"].extend(y_pred.tolist())
            fold_rows.append({"fold": fold, "model": name, **{k: round(float(m[k]), 6) for k in METRIC_KEYS}})
            print(f"  {name:<10} acc={m['acc']:.4f}  prec={m['prec']:.4f}  rec={m['rec']:.4f}  f1={m['f1']:.4f}")

            tf.keras.backend.clear_session()  # free memory; every model starts from fresh weights

    # ---- summary -------------------------------------------------------------------------
    summary = summarize(fold_results)
    print(f"\n{'=' * 60}\nAverage performance (mean ± std over {args.folds} folds)\n{'=' * 60}")
    print(format_summary_table(summary))

    with open(os.path.join(args.out_dir, "fold_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "model", *METRIC_KEYS])
        writer.writeheader()
        writer.writerows(fold_rows)

    with open(os.path.join(args.out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")])
        for name, m in summary.items():
            writer.writerow([name] + [f"{m[k][i]:.6f}" for k in METRIC_KEYS for i in (0, 1)])

    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args) | {"n_samples": int(len(y))}, f, indent=2)

    plot_metric_comparison(summary, os.path.join(args.out_dir, "metrics_comparison.png"), args.folds)
    for name in args.models:
        plot_confusion_matrix(
            pooled[name]["true"],
            pooled[name]["pred"],
            f"{name} (pooled over {args.folds} folds)",
            os.path.join(args.out_dir, f"confusion_{name}.png"),
        )
    print(f"\nResults saved to '{args.out_dir}/'")


if __name__ == "__main__":
    main()
