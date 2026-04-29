# SCYLV-RF: Ensemble Machine Learning Pipeline for Sugarcane Yellow Leaf Virus Detection from Hyperspectral Imagery

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of the SCYLV ensemble detection framework described in:

> **[Your Paper Title Here]**
> [Your Name(s)], [Journal Name], [Year].
> DOI: [your-doi-here]

---

## Overview

This repository provides a **Random Forest–based ensemble detection pipeline** for identifying **Sugarcane Yellow Leaf Virus (SCYLV)** from UAV-acquired hyperspectral imagery. The pipeline implements a comprehensive set of methodological improvements over baseline approaches, including enhanced spectral–spatial feature engineering, robust cross-validation, calibrated ensemble classification, and cultivar-stratified bias analysis.

This script complements the 3D-CNN approach in [`scylv_cnn3d_patches.py`](https://github.com/YOUR_USERNAME/scylv-cnn3d-hyperspectral) by providing an interpretable, classical machine learning alternative that does not require GPU hardware.

**Key features:**

- **Ensemble classifier** — soft-voting combination of Random Forest, SVM, and Logistic Regression with isotonic probability calibration
- **Concordant label strategy** — only samples where PCR and immunoblot (TBIA) results agree are used for training
- **Enhanced spectral–spatial features** — 40+ hand-crafted features including vegetation indices, spectral derivatives, red-edge analysis, spatial gradients, NDVI heterogeneity statistics, and viral patch detection via connected-component analysis
- **Class balancing** — selectable SMOTE, ADASYN, or SMOTETomek oversampling strategies
- **Robust cross-validation** — repeated stratified k-fold with cultivar-aware stratification (`cultivar × class` labels)
- **F1-optimized threshold** — decision threshold tuned on cross-validated out-of-fold predictions
- **Cultivar bias analysis** — Mann–Whitney U test to detect inter-cultivar prediction bias
- **Comprehensive outputs** — JSON analysis report, prediction CSV, ROC/PR curves, and a 6-panel publication-ready figure (PNG + PDF at 300 dpi)

---

## Repository Structure

```
scylv-rf-hyperspectral/
├── SCYLV_RF_Predi_v2_STANDALONE.py   # Main pipeline script
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT license
└── README.md                          # This file
```

### Output directory structure (created automatically)

```
outputs/
├── improved_predictions.csv           # Per-sample predictions with confidence scores
├── comprehensive_analysis.json        # Full analysis report (CV results, bias, threshold)
├── comprehensive_analysis.png         # 6-panel summary figure (300 dpi)
└── comprehensive_analysis.pdf         # Vector version of summary figure
```

---

## Requirements

- Python ≥ 3.8
- No GPU required (CPU only)

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** `scikit-image` is optional. If unavailable, spatial patch analysis features (connected-component-based viral pattern detection) will be disabled and set to zero. All other features remain unaffected.

---

## Data Format

### CSV file (`--csv`)

Two formats are supported and auto-detected:

**Standard format** (preferred):

| Column | Description |
|---|---|
| `file_name` | Sample identifier (stem of `.npz` filename, no extension) |
| `pcr` | PCR result: `positive` / `negative` |
| `tbia` | Immunoblot result: `positive` / `negative` |
| `cultivar` | Cultivar identifier (integer, e.g. `299`, `885`) |

**Legacy format** (auto-converted):

| Column | Maps to |
|---|---|
| `File Name` | `file_name` |
| `Gel` | `pcr` |
| `Immuno Blot Result` | `tbia` |
| `Cultivar` | `cultivar` |

**Label encoding** — accepted values for `pcr` / `tbia`:
`positive`, `negative`, `pos`, `neg`, `1`, `0`, `yes`, `no`, `true`, `false`

Samples where `pcr == tbia` (concordant) are used for training. Samples with missing PCR, missing TBIA, or discordant results are treated as unknowns and receive predictions only.

### NPZ files (`--npz_dir`)

One `.npz` file per sample, named `{file_name}.npz`, containing:

| Key (flexible) | Shape | Description |
|---|---|---|
| `reflectance` / `cube` / `data` / `img` | `(H, W, B)` | Hyperspectral reflectance cube |
| `wavelengths` / `wl` | `(B,)` | Wavelength vector (nm) |
| `corrected_roi` / `leaf_roi` / `roi` / `mask` | `(H, W)` bool | Leaf region-of-interest mask |

If no ROI mask is found, the entire spatial extent is used (all pixels). A minimum of 10 valid leaf pixels is required per sample.

---

## Usage

### Basic run

```bash
python SCYLV_RF_Predi_v2_STANDALONE.py \
  --csv samples.csv \
  --npz_dir path/to/npz_files \
  --outdir outputs
```

### Full options

```bash
python SCYLV_RF_Predi_v2_STANDALONE.py \
  --csv samples.csv \
  --npz_dir path/to/npz_files \
  --outdir outputs \
  --balance smote          # smote | adasyn | smotetomek | none
```

| Argument | Default | Description |
|---|---|---|
| `--csv` | required | Path to sample metadata CSV |
| `--npz_dir` | required | Directory containing `.npz` hyperspectral files |
| `--outdir` | `./improved_results` | Output directory |
| `--balance` | `smote` | Class balancing strategy |

---

## Feature Engineering

The pipeline extracts **40+ features** per sample, organized in 8 groups:

| Group | Features |
|---|---|
| **Basic spectral** | Mean reflectance at blue (450 nm), green (550 nm), red (670 nm), red-edge (720 nm), NIR (800 nm) |
| **Vegetation indices** | NDVI, GNDVI, RENDVI, PSRI, CRI, SR |
| **Spectral derivatives** | Mean and std of 1st and 2nd spectral derivatives |
| **Red-edge analysis** | Red-edge slope (max gradient), red-edge amplitude |
| **Heterogeneity** | Spectral CV, pixel-level std/CV, NDVI spatial std/CV/range/skewness/kurtosis, NDVI percentiles (p10, p25, p75, p90), IQR |
| **Spatial gradients** | Mean/std/max gradient magnitude in red and NIR bands |
| **Viral patch detection** | Stressed pixel fraction (bottom-quartile NDVI), number of stressed patches, mean and max patch area (via connected-component analysis) |
| **ROI quality** | Leaf pixel count, ROI coverage fraction |

After extraction, features are standardized (`StandardScaler`) and the top 50 most discriminative features are selected via ANOVA F-score (`SelectKBest`).

---

## Model Architecture

```
Raw features (40+)
  │
  ├─ StandardScaler
  ├─ Class balancing (SMOTE / ADASYN / SMOTETomek)
  ├─ SelectKBest (ANOVA F, k=50)
  │
  ├─ Soft-voting ensemble:
  │     ├─ RandomForest (n=300, max_depth=15, balanced weights)
  │     ├─ SVM (RBF kernel, C=1.0, balanced weights, probability=True)
  │     └─ LogisticRegression (C=1.0, balanced weights)
  │
  ├─ CalibratedClassifierCV (isotonic, cv=3)
  │
  └─ Threshold optimization (F1-maximizing, on OOF CV predictions)
        └─ Final binary prediction
```

---

## Evaluation Protocol

- **Concordant label strategy** — labels derived only from samples where PCR and TBIA agree, reducing label noise
- **Repeated stratified k-fold** — 5 splits × 3 repeats, stratified on `cultivar × class` combinations to avoid cultivar imbalance across folds
- **F1-optimized threshold** — grid search over [0.10, 0.90] on cross-validated probability estimates; threshold fixed before any test evaluation
- **Cultivar bias test** — Mann–Whitney U test comparing predicted probabilities between cultivars
- **Confidence scoring** — `max(p, 1−p)` yields mutually exclusive high / medium / low confidence bins (>0.8 / 0.6–0.8 / ≤0.6)

**Reported metrics:** Accuracy, Precision, Recall, F1, MCC, ROC-AUC (mean ± std across CV folds).

---

## Outputs

| File | Description |
|---|---|
| `improved_predictions.csv` | Per-sample: predicted label, probability, confidence score |
| `comprehensive_analysis.json` | Full structured report: CV results, confidence analysis, cultivar bias, threshold sensitivity, model–lab test comparison, temporal patterns |
| `comprehensive_analysis.png` | 6-panel figure: confidence distribution, predictions by cultivar, threshold sensitivity, probability distributions, TBIA vs model, CV results |
| `comprehensive_analysis.pdf` | Vector version of the figure |

---

## Relationship to the 3D-CNN Script

This repository is a companion to [`scylv_cnn3d_patches.py`](https://github.com/YOUR_USERNAME/scylv-cnn3d-hyperspectral). The two scripts represent complementary approaches to the same SCYLV detection problem:

| Aspect | This script (RF ensemble) | CNN3D script |
|---|---|---|
| Model type | Ensemble (RF + SVM + LR) | 3D Convolutional Neural Network |
| Input | Hand-crafted spectral–spatial features | Raw hyperspectral patches |
| GPU required | No | Optional (recommended) |
| Interpretability | High (feature importances) | Lower (deep features) |
| Primary metric | F1 (threshold-optimized) | MCC (threshold-optimized) |
| Cross-validation | Repeated stratified k-fold | GroupKFold (file-level) |

---

## Citation

If you use this code in your research, please cite our paper and the relevant foundational works:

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

**PLCNet (hyperspectral disease detection framework):**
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

**MCC and classification metrics:**
```bibtex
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

**SMOTE (class imbalance):**
```bibtex
@article{chawla2002smote,
  author  = {Chawla, Nitesh V. and Bowyer, Kevin W. and Hall, Lawrence O. and Kegelmeyer, W. Philip},
  title   = {{SMOTE}: Synthetic Minority Over-sampling Technique},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {16},
  pages   = {321--357},
  year    = {2002},
  doi     = {10.1613/jair.953}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

The spectral–spatial feature engineering and hyperspectral disease detection framework are inspired by PLCNet (Zhang et al., 2025), published under CC BY 4.0. Class balancing uses the [imbalanced-learn](https://imbalanced-learn.org/) library (Lemaître et al., 2017).
