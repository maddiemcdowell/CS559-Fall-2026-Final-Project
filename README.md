# Polyp Segmentation Project

Compare polyp segmentation approaches (**Otsu**, **GrabCut**, **SAM**, **MedSAM**, **U-Net**) on **Kvasir-SEG**.

---

### One-time Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate    # macOS/Linux
# venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download Model Weights

Download SAM and MedSAM model weights (required for baselines):

```bash
mkdir -p models

# SAM ViT-B (358 MB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -O models/sam_vit_b_01ec64.pth

# MedSAM ViT-B (358 MB)
wget https://github.com/bowang-lab/MedSAM/releases/download/v0.1/medsam_vit_b.pth -O models/medsam_vit_b.pth
```

---

### Preprocess Data (~10 min)

Download and preprocess Kvasir-SEG to 352×352:

```bash
python data_preprocess.py                    # Load & preprocess
python data_preprocess.py --save             # Save to disk
```

**Output**: `data/processed/images/` and `data/processed/masks/` (352×352 PNG files)

---

### Split Data (~1 min)

Create train/val/test splits and few-shot subsets:

```bash
python split_data.py                         # 70/15/15 split + few-shot subsets
```

**Output**: `results/split.json` (train/val/test split), `results/subsets.json` (few-shot budgets)

---

### Run Baselines (15-45 min depending on methods)

Otsu, GrabCut, SAM, MedSAM:

```bash
python run_baselines.py                               # Default: Otsu + GrabCut
python run_baselines.py --methods otsu grabcut        # Otsu & GrabCut only
python run_baselines.py --methods sam                 # SAM only
python run_baselines.py --methods medsam              # MedSAM only
python run_baselines.py --methods sam medsam          # Both SAM variants
python run_baselines.py --methods otsu grabcut sam medsam  # All 4
python run_baselines.py --max-samples 50              # Test on 50 samples only
python run_baselines.py --skip-prompts                # Skip creating prompts
```

**Output**: `results/otsu.csv`, `results/grabcut.csv`, `results/sam_box.csv`, `results/medsam_box.csv` (and .npz)

---

### Train U-Net & Visualize

Open the main workflow notebook for training, ablations, sensitivity studies, and visualization:
`jupyter notebook full_workflow.ipynb`


**Steps in notebook:**

**U-Net data pipeline and training function**
  - Loads preprocessed images and masks
  - Sets up data augmentation and dataset class
  - Defines the main `train_run()` function
  

**Main experiment (label-budget curve, 3 seeds, ~1-2 hrs)**
  - Budgets: 70, 150, 250, 400, 700 labels
  - Seeds: 0, 1, 2
  - Total runs: 15
  
**Ablation studies (10% labels, ~20 min)**
  - Scratch encoder (no ImageNet pretraining)
  - No augmentation (normalization only)
  - BCE loss only (no Dice)
  - Dice loss only (no BCE)
  
**Sensitivity studies (~15 min)**
  - Learning rate sweep on 175 samples (25% labels):
    - LR = 1e-3 (high)
    - LR = 1e-5 (low)
  - Input size: 256×256 vs 352×352

**Results tables and figures**
  - Comparison table of all methods
  - Label-budget curves and convergence plots
  - Hyperparameter sensitivity analysis

**Qualitative grid (successes and failures)**
  - Side-by-side predictions from all methods
  - Shows original image, ground truth, and predictions

**Failure analysis**
  - Image properties: polyp size, glare, blur
  - Relationship between image characteristics and method performance