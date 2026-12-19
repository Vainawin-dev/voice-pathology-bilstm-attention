# Voice Pathology Detection with BiLSTM and Self-Attention

Deep learning pipeline for detecting pathological voices from speech recordings.
Audio is converted to MFCC sequences and classified as **healthy vs. pathological** by a
**BiLSTM with additive self-attention (BiLSTM-SA)**, which is compared against five baseline
architectures (RNN, LSTM, GRU, a ResNet-style CNN and a standard BiLSTM) using stratified
5-fold cross-validation.

This repository contains the research code that accompanies my master's thesis
(Tamkang University, M.S. in Computer Science and Information Engineering, 2026) and a
conference paper presented at CICET 2026.

**Tech stack:** Python · TensorFlow / Keras · librosa · scikit-learn · NumPy · Matplotlib

**中文簡介：** 本專案為淡江大學資訊工程學系碩士論文之研究程式碼。將語音轉換為 MFCC 特徵序列，
以 BiLSTM 結合自注意力機制（BiLSTM-SA）進行健康與病理嗓音的二元分類，並與 RNN、LSTM、GRU、
ResNet 風格 CNN 及 BiLSTM 比較（分層 5 折交叉驗證）。論文報告之 BiLSTM-SA F1 約 0.94。

> **Scope.** The thesis title refers to *multi-class* voice pathology diagnosis as the long-term
> goal. The system implemented and evaluated here is a **binary** classifier
> (healthy vs. pathological). Extending it to specific pathology classes is future work.

---

## Method

```
.wav  →  resample 16 kHz  →  40 MFCCs  →  pad / truncate to 100 time steps  →  standardize  →  model  →  P(pathological)
```

| Step | Details |
|---|---|
| Features | 40-dimensional MFCC (librosa, hop length 512), 100 time steps (≈ 3.2 s), zero-padding / truncation |
| Normalization | Per-coefficient standardization; statistics are fitted on the training fold only (no test leakage) |
| **BiLSTM-SA** (proposed) | BiLSTM (128 units, full sequence) → additive self-attention pooling → Dropout 0.3 → Dense 64 (ReLU) → Dense 1 (sigmoid) |
| Baselines | RNN (64 units), LSTM (128), GRU (128), BiLSTM (128 → 64, stacked), ResNet-style CNN with a single residual block |
| Training | Adam, binary cross-entropy, batch size 16, up to 100 epochs, early stopping (patience 15, best weights restored), seed 101 |
| Evaluation | Stratified 5-fold cross-validation; accuracy, precision, recall and F1 (pathological = positive class); F1 is the primary metric |

The attention layer scores every time step, applies a softmax over time and returns the weighted
sum of the BiLSTM states, so the model can focus on the most informative segments of a recording.
The attention weights can be visualized as a temporal saliency map.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── features.py        # MFCC extraction, padding, normalization
    ├── data.py            # dataset loading (labels from file-name prefixes), feature caching
    ├── models.py          # RNN / LSTM / GRU / ResNet / BiLSTM / BiLSTM-SA (Keras)
    ├── metrics.py         # metrics and cross-validation aggregation
    ├── plots.py           # confusion matrices and metric comparison chart
    ├── run_cv.py          # main entry point: k-fold cross-validation of all models
    └── visualize_mfcc.py  # waveform + MFCC heatmap of a healthy vs. a pathological sample
```

## Data

**No audio data is included in this repository.** The experiments use a combined corpus of
19,368 recordings (10,776 healthy, 8,592 pathological) assembled from three public sources:
**TORGO**, the **Saarbrücken Voice Database (SVD)** and a **Kaggle** voice-disorder dataset.
Obtain each dataset from its original provider and follow its license and terms of use.

Place the `.wav` files in a single folder. The label is read from the file-name prefix:

| Prefix | Label |
|---|---|
| `hv` (default) | healthy (0) |
| `vd` (default) | pathological (1) |

Other prefixes can be set with `--healthy-prefix` and `--disorder-prefix`; files with any other
prefix are skipped.

## Setup

```bash
git clone https://github.com/Vainawin-dev/voice-pathology-bilstm-attention.git
cd voice-pathology-bilstm-attention

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full 5-fold cross-validation for all six models:

```bash
python -m src.run_cv --data-dir data/voice_audio --cache data/features.npz
```

Quick smoke test (few files, few epochs) to check that the setup works:

```bash
python -m src.run_cv --data-dir data/voice_audio --limit-per-class 50 --folds 2 --epochs 3
```

Train only some models:

```bash
python -m src.run_cv --data-dir data/voice_audio --models BiLSTM-SA BiLSTM
```

Waveform and MFCC comparison of two recordings:

```bash
python -m src.visualize_mfcc --healthy data/voice_audio/hv-p01.wav \
                             --pathological data/voice_audio/vd-p01.wav
```

All outputs are written to `results/`:

| File | Content |
|---|---|
| `summary.csv` | mean and standard deviation of each metric per model |
| `fold_metrics.csv` | metrics of every fold and model |
| `metrics_comparison.png` | grouped bar chart of all metrics |
| `confusion_<model>.png` | confusion matrix pooled over all folds |
| `run_config.json` | all arguments of the run |

Run `python -m src.run_cv --help` for every option.

### Early-stopping protocol (`--val-mode`)

| Mode | Behavior |
|---|---|
| `train_split` (default) | Early stopping monitors a validation split (10 %) taken from the training data of each fold. The test fold is never used for model selection. |
| `test_fold` | Early stopping monitors the held-out fold itself. This is the protocol of the original experiments and gives slightly optimistic estimates; it is kept only to reproduce those numbers. |

## Results reported in the thesis

Stratified 5-fold cross-validation on the combined corpus (mean ± std over folds), obtained with
the original early-stopping protocol (`test_fold`):

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **BiLSTM-SA (proposed)** | **0.9517 ± 0.0194** | **0.9423 ± 0.0022** | 0.9543 ± 0.0026 | **0.9435 ± 0.0022** |
| BiLSTM | 0.9325 ± 0.0274 | 0.8932 ± 0.0047 | 0.9632 ± 0.0025 | 0.9243 ± 0.0029 |
| LSTM | 0.8664 ± 0.0287 | 0.8985 ± 0.0033 | 0.9553 ± 0.0097 | 0.9234 ± 0.0047 |
| GRU | 0.8219 ± 0.0562 | 0.8254 ± 0.0082 | 0.8211 ± 0.0050 | 0.8130 ± 0.0060 |
| ResNet-style CNN | 0.7369 ± 0.0072 | 0.7162 ± 0.0030 | 0.6675 ± 0.0052 | 0.6887 ± 0.0016 |
| RNN | 0.5841 ± 0.0549 | 0.5426 ± 0.0113 | 0.5664 ± 0.0099 | 0.5315 ± 0.0055 |

Re-running this repository with the default settings (`train_split`) may produce slightly
different numbers. Differences in preprocessing details, library versions and hardware can also
change the results, so please treat the table above as the thesis results rather than as an
output of this exact code version.

## Notes and limitations

- **Binary task only.** The model separates healthy from pathological voices; it does not
  identify the type of disorder.
- **Heterogeneous corpus.** Recording conditions, speaker populations and pathology types differ
  between the three sources, so the pooled results may not transfer to other clinical settings.
  Dataset-level domain shift was not studied in depth.
- **Baselines are lightweight.** The "ResNet" baseline uses a single residual block on the MFCC
  matrix; it is not a deep pretrained ResNet.
- **Attention scoring.** As in the original experiments, the scoring vector of the attention layer
  is the first column of its weight matrix (no separate scoring vector).
- **Research code.** This project is **not a medical device** and must not be used for clinical
  decisions.

## Context

- Master's thesis: *Development of a Deep Learning-Based Diagnostic System for Multi-Class Voice
  Pathologies*, Tamkang University, 2026.
- Conference paper: *Temporal Context Modeling for Multi-Class Voice Pathology Detection via
  BiLSTM and MFCCs*, CICET 2026.

## Author

**Vainawin Piyamitmongkol (畢安然)** ·[LinkedIn](https://www.linkedin.com/in/vainawin)
