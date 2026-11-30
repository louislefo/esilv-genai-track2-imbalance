# Project - Fundamentals of Generative AI (MESIIN478526)

## Chosen Track
Track 2: Class Imbalance and Generative Rebalancing
Professor: Majd Shalak
Moodle link: https://learning.devinci.fr/course/view.php?id=26142
Instructions: track2_imbalance.pdf

## Project Structure
- data/: raw datasets (casinolimit_3class.csv, dermamnist_64.npz, dermamnist_128.npz)
- Track2_Class_Imbalance.ipynb: single self-contained notebook containing EDA, preprocessing, classical and generative rebalancing (VAE, GAN, Diffusion), evaluation, and answers to the 5 key questions
- artifacts/: saved checkpoints, metric tables (CSV), and figures (PNG)
- .venv/: dedicated Python 3.11 environment with PyTorch CUDA (RTX 4060), CatBoost, and imbalanced-learn

## How to Run Locally
1. Open Track2_Class_Imbalance.ipynb in VS Code or Jupyter.
2. Select the kernel "Python 3.11 (Track2 RTX 4060)".
3. Run cells from top to bottom. Trained checkpoints are cached in artifacts/checkpoints/ so re-running plots or evaluation does not require retraining unless FORCE_RETRAIN is set to True.
4. Use RESOLUTIONS = [64] for a fast pass or RESOLUTIONS = [64, 128] for both DermaMNIST resolutions.

## Summary of Requirements Covered
- Strict rules: real untouched test set, preprocessing and balancing fitted on train only, majority samples never removed.
- CasinoLimit (tabular, mild imbalance): per-class chronological 70/15/15 split, log1p + StandardScaler + 4-way one-hot protocol, 6 training sets (original, oversampling, SMOTE, TabCVAE, TabCGAN, TabCDDPM), 3 classifiers (MLP, Random Forest, CatBoost) = 18 models.
- DermaMNIST (images, strong imbalance): official splits, 6 training sets (original, oversampling, classic augmentation, ConvCVAE, cDCGAN, CondUNetDDPM), exact 3-block CNN (32, 64, 128 channels) = 6 models per resolution.
- Dual evaluation: a priori (distributions, correlations, visual grids, PCA/t-SNE, nearest-neighbor DCR) and a posteriori (per-class precision/recall, macro-F1, balanced accuracy, confusion matrices).
