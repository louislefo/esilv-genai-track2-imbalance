# Fundamentals of Generative AI - Track 2: Class Imbalance and Generative Rebalancing

ESILV A4 (MESIIN478526) group project comparing classical rebalancing (`RandomOverSampler`, `SMOTE`, classic image augmentation) against generative rebalancing (`VAE`, `GAN`, `Diffusion`) on:
- **CasinoLimit** (`casinolimit_3class.csv`): tabular network flows (mild imbalance, 3 classes).
- **DermaMNIST** (`dermamnist_64.npz`, `dermamnist_128.npz`): RGB skin lesion images (strong imbalance, 7 classes).

## Setup
1. Download the Track 2 datasets from the course SharePoint and place the 3 files inside `data/`:
   - `data/casinolimit_3class.csv`
   - `data/dermamnist_64.npz`
   - `data/dermamnist_128.npz`
2. Create a Python 3.11 virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   .\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn imbalanced-learn catboost matplotlib seaborn scipy tqdm ipykernel nbconvert
   ```
3. Open `Track2_Class_Imbalance.ipynb` and run all cells.
