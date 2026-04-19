# 🍎 FruitScan — Fruit Freshness Detector

A beginner-to-intermediate Computer Vision project using Python, OpenCV, and scikit-learn.

## Project Structure

```
fruit_freshness/
├── model.py               # Core ML pipeline (preprocessing, features, train, predict)
├── app.py                 # Streamlit UI
├── generate_dataset.py    # Synthetic dataset generator (for demo)
├── train_evaluate.py      # CLI training + confusion matrix export
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare dataset
**Option A — Synthetic (demo only):**
```bash
python generate_dataset.py
```

**Option B — Real Kaggle dataset (recommended for accuracy):**
1. Download from: https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification
2. Reorganize into:
```
dataset/
  fresh/   ← all fresh fruit images
  rotten/  ← all rotten fruit images
```

### 3. Train from CLI
```bash
python train_evaluate.py --data dataset
```
Outputs model accuracy, classification report, and saves `confusion_matrix.png`.

### 4. Launch Streamlit UI
```bash
streamlit run app.py
```

## Pipeline Overview

| Step | What happens |
|------|-------------|
| **Preprocessing** | Resize → Gaussian blur (noise removal) |
| **Feature Extraction** | HSV histograms (32 bins × 3 channels) + Laplacian texture variance + BGR channel stats |
| **Model** | Random Forest (100 trees, scikit-learn) |
| **Evaluation** | 80/20 train-test split, accuracy, confusion matrix, precision/recall/F1 |
| **UI** | Streamlit: upload → preprocess pipeline view → prediction with confidence |

## Why these features?
- **HSV Hue** — Fresh fruits have vivid, saturated colors; rotten ones shift to brown/dark tones
- **Saturation** — Decreases as fruit deteriorates
- **Laplacian variance (texture)** — Rotten fruits have irregular, blotchy textures

## Academic Notes
- Algorithm: Random Forest (ensemble of decision trees)
- Feature vector size: ~103 dimensions
- Extend to deep learning by replacing `extract_features()` with a CNN (e.g., MobileNetV2)