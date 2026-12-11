# IMIpersonal — Molecular Fingerprint Machine Learning & Deep Learning Benchmarks

This repository contains Python scripts, Jupyter notebooks, molecular fingerprint datasets, and evaluation plots comparing classical Machine Learning and Deep Learning classifiers across multiple molecular descriptor families.

---

## Project Overview

The project extracts binary and structural molecular fingerprints from SMILES input files and evaluates classification performance across four fingerprint representations:
- **RDKit Fingerprints** (`rdk.py`, `rdkit_fingerprints.csv`)
- **Avalon Fingerprints** (`load_av_rdk.py`, `avalon_fingerprints.csv`)
- **SMIFP (SMILES-based Fingerprints)** (`smilesfp.py`, `smifp_fingerprints.csv`)
- **Hashed Atom Pair Fingerprints** (`hashed.py`, `hashed_atom_pair_fingerprints.csv`)

### Models Evaluated
- **Classical Machine Learning (`allml.py`, `allml_jup.ipynb`):**
  - Random Forest Classifier
  - Support Vector Machine (SVM)
  - XGBoost Classifier
  - Bagging Classifier
- **Deep Learning (`ann.py`, `cnn.py`, `build_cnn_ann.py`):**
  - Artificial Neural Network (ANN) with Dense + Dropout layers and Early Stopping
  - 1D Convolutional Neural Network (1D-CNN) with `Conv1D` + `MaxPooling1D` layers

### Evaluation Outputs
- Accuracy, F1 Score, ROC AUC, and Log Loss recorded in `model_metrics.csv`.
- Confusion matrices, ROC curves, training curves, and overall accuracy comparison plots saved as `.png` files in the repository root.

---

## Technologies Used

- **Language:** Python
- **Data & Chemistry:** Pandas, NumPy, RDKit (`rdkit.Chem`)
- **Machine Learning & Deep Learning:** Scikit-learn, XGBoost, TensorFlow / Keras
- **Visualization & Notebooks:** Matplotlib, Seaborn, Jupyter Notebook

---

## Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/chandsrithe/IMIpersonal.git
cd IMIpersonal

# 2. Install required Python libraries
pip install pandas numpy scikit-learn xgboost tensorflow matplotlib seaborn rdkit jupyter

# 3. Run the ML/DL evaluation script or open notebooks
python allml.py
# Or launch Jupyter:
jupyter notebook allml_jup.ipynb
```

---

## Key Visual Outputs

| Overall Accuracy | ML ROC Curves (RDKit) |
| :---: | :---: |
| ![Overall Accuracy](Overall_accuracy.png) | ![RDKit ML ROC](RDKit_ml_roc_curve.png) |
