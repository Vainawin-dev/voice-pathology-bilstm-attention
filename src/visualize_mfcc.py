"""Plot waveforms and MFCC heatmaps for one healthy and one pathological recording.

Usage:

    python -m src.visualize_mfcc --healthy data/voice_audio/hv-p01.wav \
                                 --pathological data/voice_audio/vd-p01.wav \
                                 --out results/waveform_mfcc_comparison.png
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def load_mfcc(path, sr=16000, n_mfcc=40):
    y, sr = librosa.load(path, sr=sr)
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc), y, sr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--healthy", required=True, help="Path of a healthy .wav file.")
    p.add_argument("--pathological", required=True, help="Path of a pathological .wav file.")
    p.add_argument("--out", default="results/waveform_mfcc_comparison.png")
    p.add_argument("--n-coefs", type=int, default=20, help="Number of low-order MFCCs to display.")
    args = p.parse_args()

    mfcc_h, y_h, sr_h = load_mfcc(args.healthy)
    mfcc_p, y_p, sr_p = load_mfcc(args.pathological)
    mfcc_h, mfcc_p = mfcc_h[: args.n_coefs], mfcc_p[: args.n_coefs]

    # Shared color scale so the two heatmaps are directly comparable.
    vmin = min(mfcc_h.min(), mfcc_p.min())
    vmax = max(mfcc_h.max(), mfcc_p.max())

    fig = plt.figure(figsize=(11, 7))

    for idx, (title, wave, sr, mfcc) in enumerate(
        [
            ("Healthy voice (label 0)", y_h, sr_h, mfcc_h),
            ("Pathological voice (label 1)", y_p, sr_p, mfcc_p),
        ]
    ):
        ax_wave = fig.add_subplot(2, 2, 2 * idx + 1)
        librosa.display.waveshow(wave, sr=sr, ax=ax_wave)
        ax_wave.set_title(f"Waveform - {title}")
        ax_wave.set_xlabel("Time (s)")
        ax_wave.set_ylabel("Amplitude")

        ax_mfcc = fig.add_subplot(2, 2, 2 * idx + 2)
        img = librosa.display.specshow(mfcc, x_axis="time", sr=sr, vmin=vmin, vmax=vmax, ax=ax_mfcc)
        fig.colorbar(img, ax=ax_mfcc, format="%+2.0f")
        ax_mfcc.set_title(f"MFCC heatmap - {title}")
        ax_mfcc.set_ylabel("MFCC coefficient")

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
