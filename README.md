# SCYLV-CNN3D: Hyperspectral Detection of Sugarcane Yellow Leaf Virus Using 3D Convolutional Neural Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of the SCYLV detection framework described in:

> **[Your Paper Title Here]**
> [Your Name(s)], [Journal Name], [Year].
> DOI: [your-doi-here]

---

## Overview

This repository provides a patch-based 3D Convolutional Neural Network (3D-CNN) pipeline for detecting **Sugarcane Yellow Leaf Virus (SCYLV)** from UAV-acquired hyperspectral imagery. The framework adapts the plant-level classification approach introduced by PLCNet ([Zhang et al., 2025](https://doi.org/10.3390/rs17162882)) to a new crop–disease context, with several methodological extensions focused on rigorous evaluation and reproducibility.

**Key features:**

- **3D-CNN backbone** — simultaneous spectral–spatial feature extraction from hyperspectral patches `(1 × D × H × W)`
- **File-level aggregation** — patch probabilities are averaged per hyperspectral file, yielding one prediction per plant sample
- **Lock-box test evaluation** — train/val/test split is performed at the file level *before* any preprocessing, preventing data leakage
- **MCC-guided HPO** — hyperparameter optimization via random search with k-fold cross-validation, using Matthews Correlation Coefficient (MCC) as the selection criterion
- **MCC-optimized threshold** — decision threshold is tuned on out-of-fold validation predictions and fixed before test evaluation
- **Concordant label strategy** — only samples where PCR and immunoblot (TBIA) labels agree are used for training and evaluation
- **Reproducibility** — full deterministic seeding (Python, NumPy, PyTorch, cuDNN)

---

## Methodological Relationship to PLCNet

This work extends the 3D-CNN hyperspectral disease detection paradigm introduced by PLCNet for sweetpotato virus disease (SPVD). The main differences are summarized below:

| Aspect | PLCNet (Zhang et al., 2025) | This work |
|---|---|---|
| Target disease / crop | SPVD / Sweetpotato | SCYLV / Sugarcane |
| Label source | Field expert annotation | Concordant PCR + TBIA |
| Post-processing | Connected-component + majority voting | File-level mean patch probability |
| Primary metric | Overall Accuracy, Macro F1 | MCC (Chicco & Jurman, 2020) |
| HPO strategy | Not reported | Random search + k-fold CV |
| Test set strategy | 70/30 pixel split | File-level stratified lock-box |
| Decision threshold | Default 0.5 | Optimized on trainval OOF by MCC |

---

## Repository Structure

```
scylv-cnn3d-hyperspectral/
├── scylv_cnn3d_patches.py     # Main script (model, dataset, training, evaluation)
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT license
└── README.md                  # This file
```

### Output directory structure (created automatically)

```
outputs/
├── configs/       # Best HPO config JSON per cultivar
├── models/        # Saved .pt model weights
├── plots/         # ROC and Precision-Recall curves (PNG)
├── preds/         # Per-file predictions (CSV)
├── splits/        # Train/val/test file assignments (CSV)
├── tables/        # Metrics, HPO trial summaries, classification reports
└── logs/          # (reserved)
```

---

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0 (CPU or CUDA)
- See `requirements.txt` for full list

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Data Format

### CSV file (`--csv`)

Must contain the following columns (flexible naming — see mapping logic in code):

| Column | Description |
|---|---|
| `cultivar` | Cultivar identifier (integer; currently supports `299` and `885`) |
| `file_name` | Sample identifier (stem of the `.npz` filename, without extension) |
| `pcr` | PCR result: `positive` / `negative` (or `1`/`0`, `yes`/`no`, etc.) |
| `tbia` | Immunoblot result: same encoding as `pcr` |

Only samples where `pcr` and `tbia` agree are used (concordant label strategy).

### NPZ files (`--npz_dir`)

One `.npz` file per sample, named `{file_name}.npz`. Each file must contain:

| Key (flexible) | Shape | Description |
|---|---|---|
| `cube` / `reflectance` / `data` / `X` / `img` | `(H, W, B)` | Hyperspectral reflectance cube |
| `wavelengths` / `wl` / `lambda` / `bands` | `(B,)` | Wavelength vector (nm) |

If wavelength keys are absent, band indices `0…B-1` are used. Samples with mismatched wavelength grids relative to the train set are automatically excluded.

---

## Usage

### Basic run

```bash
python scylv_cnn3d_patches.py \
  --csv samples.csv \
  --npz_dir path/to/npz_files \
  --outdir outputs
```

### Full options

```bash
python scylv_cnn3d_patches.py \
  --csv samples.csv \
  --npz_dir path/to/npz_files \
  --outdir outputs \
  --test_frac 0.2 \        # Fraction of files held out as lock-box test
  --kfold 5 \              # Number of CV folds for HPO
  --hpo_trials 12 \        # Number of random HPO configurations to try
  --epochs 30 \            # Max training epochs per fold
  --patience 6 \           # Early stopping patience (epochs)
  --batch_size 8 \
  --spectral_window 204 \  # Number of bands to use (centered slice)
  --band_stride 1 \        # Spectral downsampling stride
  --seed 42
```

### Hyperparameter search space

| Parameter | Options |
|---|---|
| `patch_size` | 24, 32, 40 |
| `patches_per_cube` | 32, 64, 96 |
| `lr` | 1e-4, 3e-4, 1e-3 |
| `weight_decay` | 0.0, 1e-4, 3e-4 |
| `dropout` | 0.2, 0.3, 0.4 |
| `augment` | True (p=0.67), False (p=0.33) |

The configuration with the highest mean MCC across CV folds is selected for final training.

---

## Model Architecture

```
Input: (batch, 1, D, patch_size, patch_size)
  │
  ├─ Conv3d(1→8, k=3, p=1) → BatchNorm3d → ReLU → MaxPool3d(2)
  ├─ Conv3d(8→16, k=3, p=1) → BatchNorm3d → ReLU → MaxPool3d(2)
  ├─ Conv3d(16→32, k=3, p=1) → BatchNorm3d → ReLU → MaxPool3d(2)
  ├─ AdaptiveAvgPool3d(1,1,1) → Flatten
  ├─ Dropout(p)
  └─ Linear(32 → 2)  →  softmax → P(SCYLV-positive)
```

Training uses **AdamW** with **class-weighted cross-entropy** (inverse frequency) to handle class imbalance, and **early stopping** monitored on file-level validation MCC.

---

## Evaluation Protocol

Following [Chicco (2017)](https://doi.org/10.1186/s13040-017-0155-3):

1. **Lock-box split** — test files are separated *before* any preprocessing or wavelength filtering (Tip 2)
2. **k-fold CV on trainval** — GroupKFold by file prevents patch-level data leakage across folds (Tip 7)
3. **MCC as primary metric** — selected over accuracy or F1 for its robustness to class imbalance (Tip 8)
4. **Threshold optimization** — decision boundary tuned on out-of-fold predictions, fixed before test (Tip 8)
5. **Class weighting** — computed from training files only, not from the full dataset (Tip 5)
6. **Full deterministic seeding** — Python, NumPy, PyTorch, and cuDNN (Tip 10)

**Reported metrics:** MCC, Cohen's Kappa, Balanced Accuracy, ROC-AUC, PR-AUC (Average Precision), TP/FP/TN/FN, and per-class classification report.

---

## Outputs

After a full run, the following files are generated per cultivar (e.g., cultivar `299`):

| File | Description |
|---|---|
| `tables/cultivar_299_CNN3D_HPO_trials_summary.csv` | MCC mean ± std for all HPO trials |
| `configs/cultivar_299_CNN3D_BEST_config.json` | Best HPO configuration |
| `tables/cultivar_299_CNN3D_HPOtrialN_CV_folds_metrics.csv` | Per-fold metrics for each trial |
| `preds/cultivar_299_CNN3D_TRAINVAL_OOF_preds.csv` | Out-of-fold predictions on trainval |
| `models/cultivar_299_CNN3D_FINAL_trainval.pt` | Final trained model weights |
| `preds/cultivar_299_CNN3D_TEST_preds.csv` | Test set predictions |
| `tables/cultivar_299_CNN3D_TEST_metrics.csv` | Final test metrics |
| `tables/cultivar_299_CNN3D_TEST_report.txt` | Classification report + confusion matrix |
| `plots/cultivar_299_CNN3D_TEST_ROC.png` | ROC curve |
| `plots/cultivar_299_CNN3D_TEST_PR.png` | Precision-Recall curve |
| `splits/cultivar_299_CNN3D_lockbox_split.csv` | Train/val/test file assignment |

---

## Citation

If you use this code in your research, please cite our paper and the foundational works below:

**This work:**
```bibtex
@article{yourcitation2025,
  author  = {Your Name and Coauthor Name},
  title   = {Your Paper Title},
  journal = {Journal Name},
  year    = {2025},
  doi     = {your-doi}
}
```

**PLCNet (architectural basis):**
```bibtex
@article{zhang2025plcnet,
  author  = {Zhang, Qiaofeng and Wang, Wei and Su, Han and Yang, Gaoxiang and
             Xue, Jiawen and Hou, Hui and Geng, Xiaoyue and Cao, Qinghe and Xu, Zhen},
  title   = {{PLCNet}: A {3D-CNN}-Based Plant-Level Classification Network
             Hyperspectral Framework for Sweetpotato Virus Disease Detection},
  journal = {Remote Sensing},
  volume  = {17},
  number  = {2882},
  year    = {2025},
  doi     = {10.3390/rs17162882}
}
```

**MCC best-practice guidelines:**
```bibtex
@article{chicco2017,
  author  = {Chicco, Davide},
  title   = {Ten quick tips for machine learning in computational biology},
  journal = {BioData Mining},
  volume  = {10},
  pages   = {35},
  year    = {2017},
  doi     = {10.1186/s13040-017-0155-3}
}

@article{chicco2020mcc,
  author  = {Chicco, Davide and Jurman, Giuseppe},
  title   = {The advantages of the {Matthews} correlation coefficient ({MCC})
             over {F1} score and accuracy in binary classification evaluation},
  journal = {BMC Genomics},
  volume  = {21},
  pages   = {6},
  year    = {2020},
  doi     = {10.1186/s12864-019-6413-7}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

The 3D-CNN architecture and hyperspectral patch classification strategy are adapted from PLCNet (Zhang et al., 2025), published under CC BY 4.0. We thank the authors for making their methodology openly available.
