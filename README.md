# Fundamentals of Generative AI - Track 2: Class Imbalance and Generative Rebalancing

**Course:** Introduction / Fundamentals of Generative AI (`MESIIN478526`) — ESILV A4  
**Team:** Louis Le Forestier, Daphne Cortesse, Baptiste Julie  
**Deadline:** Thursday, December 3, 2026 at 7:00 PM (DVL)

---

## 1. Project Overview

This repository evaluates whether rebalancing an imbalanced training set with **generative models (`VAE`, `GAN`, `Diffusion`)** actually improves downstream classification compared to **classical baselines (`RandomOverSampler`, `SMOTE`, `Classic Image Augmentation`)** and the **original imbalanced training set**, across two contrasting datasets:

1. **CasinoLimit** (`data/casinolimit_3class.csv`): 278,981 tabular network flows, 3 classes (`BENIGN` 61.6%, `T1046` 25.4%, `T1078` 13.0%) — **mild imbalance**.
2. **DermaMNIST** (`data/dermamnist_64.npz`, `data/dermamnist_128.npz`): 7,007 train / 1,003 val / 2,005 test RGB skin lesion images, 7 classes (from **80** `dermatofibroma` images to **4,693** `melanocytic nevi`) — **strong imbalance**.

```mermaid
flowchart LR
    A["Imbalanced Train Split"] --> B["Classical Rebalancing\n(Oversampling, SMOTE, Flips/Rotations)"]
    A --> C["Generative Rebalancing\n(Conditional VAE, WGAN-GP, DDPM)"]
    B --> D["Downstream Classifiers\n(18 Tabular Models + 12 Image CNNs)"]
    C --> D
    A --> D
    D --> E["Dual Evaluation on Real Untouched Test Set\n(A Priori Data Quality + A Posteriori Task Metrics)"]
```

---

## 2. Balanced 3-Way Task Split (Team Contributions)

The work is divided equally into **3 cohesive technical ownership blocks** (~33% each), aligned with the 15-minute oral exam (5 min presentation + 5 min team questions + **5 min individual questions on each student's own parts**):

| Team Member | Owned Technical Block | Notebook Sections | Key Deliverables & Oral Defense Scope |
|---|---|---|---|
| **Louis Le Forestier** | **Architecture, Tabular Pipeline & Tabular Generative Models** | Sections 0, 1, 3, 4, 7.5.1 | RTX 4060 local GPU setup & caching; `CasinoLimit` EDA, mixed `duration` parser & **per-class chronological split** justification; `TabularPreprocessor`; `TabCVAE` (hybrid MSE+CE), `TabCGAN` (WGAN-GP + Gumbel-Softmax), `TabCDDPM`; `CasinoLimit` a priori (marginals, correlations, PCA, DCR) & 18-classifier evaluation (`MLP`, `RF`, `CatBoost`). |
| **Daphne Cortesse** | **Image EDA, Classical Baselines & Image VAE / GAN** | Sections 2, 5, 6.1, 6.2, 7.5.3 | `DermaMNIST` EDA (`64x64` & `128x128`); **all classical rebalancing methods** (`RandomOverSampler`, `SMOTE`, `Classic Image Augmentation`); `ConvCVAE` & `cDCGAN` (Projection WGAN-GP); visual grids and **nearest-real-neighbor audit** on the 80-image `dermatofibroma` class (blur vs mode collapse). |
| **Baptiste Julie** | **Image Diffusion, CNN Evaluation & Cross-Dataset Synthesis** | Sections 6.3, 7, 7.5.2, 8 | **Conditional U-Net DDPM (`CondUNetDDPM`)** with Classifier-Free Guidance & DDIM sampling; exact PDF **DermaMNIST 3-block CNN** (`32->64->128->7`) across `64x64` and `128x128`; curse-of-dimensionality comparison (`64x64` vs `128x128`), CNN feature-space PCA/DCR, confusion matrices & false-alarm trade-off; final synthesis of the **5 Key Questions**. |

---

## 3. Headline Results Summary

| Dataset | Baseline (`original`) Macro-F1 | Best Classical Method | Best Generative Method | Main Conclusion |
|---|---|---|---|---|
| **CasinoLimit** (`CatBoost`) | `0.9937` | `SMOTE` (`0.9938`) | `TabCDDPM` (`0.9938`) | Mild imbalance: tree models already reach ~99.4% Macro-F1 without balancing. |
| **DermaMNIST 64x64** (`CNN`) | `0.4835` (Acc `74.7%`) | **`classic_aug` (`0.5543`)** | `CondUNetDDPM` (`0.5136`) | Strong imbalance: `classic_aug` wins; Diffusion beats oversampling (`0.5082`), GAN (`0.4281`), and VAE (`0.4022`). |
| **DermaMNIST 128x128** (`CNN`) | `0.4976` (Acc `74.1%`) | **`classic_aug` (`0.5484`)** | `CondUNetDDPM` (`0.4838`) | At 4x pixel dimensionality (`128x128`), all generative models degrade on 80-image classes, while `classic_aug` stays strong. |

---

## 4. Repository Structure & Deliverables

```text
Projet/
├── Track2_Class_Imbalance.ipynb     # Main self-contained notebook (code, plots, analysis)
├── rendu/                           # Final DVL deliverables
│   ├── Report_Track2_Class_Imbalance.pdf
│   ├── Report_Track2_Class_Imbalance.docx
│   └── Track2_Class_Imbalance_gen1_T2_Julie_Cortesse_Le_Forestier.html
├── PRESENTATION_5MIN.md             # 5-minute oral script, keywords, charts to show & Q&A prep
├── GUIDE_COMPLET_TD.md              # Full French pedagogical guide explaining every algorithm & chart
├── README.md                        # Project overview & balanced 3-way team split
├── artifacts/
│   ├── metrics/                     # tabular_summary.csv, image_64_summary.csv, image_128_summary.csv
│   ├── figures/                     # 14 high-resolution PNG figures (00 to 13) for slides
│   └── checkpoints/                 # Ignored in git (9 local .pt checkpoints)
└── data/                            # Ignored in git (download from SharePoint)
```

---

## 5. How to Reproduce Locally

1. Place the 3 SharePoint files in `data/`: `casinolimit_3class.csv`, `dermamnist_64.npz`, `dermamnist_128.npz`.
2. Create a Python 3.11 virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   .\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn imbalanced-learn catboost matplotlib seaborn scipy tqdm ipykernel nbconvert
   ```
3. Open `Track2_Class_Imbalance.ipynb` with kernel `Python 3.11 (Track2 RTX 4060)` and click **Run All**.
4. Export the submission HTML:
   ```powershell
   .\.venv\Scripts\jupyter.exe nbconvert --to html Track2_Class_Imbalance.ipynb
   ```
