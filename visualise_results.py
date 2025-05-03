import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load the models
clf_s = joblib.load('simfp_model.pkl')
clf_h = joblib.load('hashed_model.pkl')

# Load the test data (replace with actual paths to test data or load after split in previous file)
simfp_df = pd.read_csv("smifp_fingerprints.csv")
hashed_ap_df = pd.read_csv("hashed_atom_pair_fingerprints.csv")

# Drop Name column
X_simfp = simfp_df.drop('Name', axis=1)
X_hashed = hashed_ap_df.drop('Name', axis=1)

# Create dummy labels (ensure you have the same number of entries in both datasets)
n_simfp = len(X_simfp)
y_simfp = pd.Series([0] * (n_simfp//2) + [1] * (n_simfp - n_simfp//2))

n_hashed = len(X_hashed)
y_hashed = pd.Series([0] * (n_hashed//2) + [1] * (n_hashed - n_hashed//2))

# Generate confusion matrices for SIMFP and Hashed Atom Pair
y_pred_s = clf_s.predict(X_simfp)
cm_s = confusion_matrix(y_simfp, y_pred_s)

y_pred_h = clf_h.predict(X_hashed)
cm_h = confusion_matrix(y_hashed, y_pred_h)

# Plot confusion matrices
disp_s = ConfusionMatrixDisplay(confusion_matrix=cm_s, display_labels=[0, 1])
disp_s.plot(cmap='Blues')
plt.title("SIMFP Confusion Matrix")
plt.show()

disp_h = ConfusionMatrixDisplay(confusion_matrix=cm_h, display_labels=[0, 1])
disp_h.plot(cmap='Blues')
plt.title("Hashed Atom Pair Confusion Matrix")
plt.show()

# Feature importance for SIMFP
importances_s = clf_s.feature_importances_
indices_s = np.argsort(importances_s)[::-1]

# Plot feature importance for SIMFP
plt.figure(figsize=(10, 6))
plt.bar(range(X_simfp.shape[1]), importances_s[indices_s], align="center")
plt.xticks(range(X_simfp.shape[1]), indices_s)
plt.title("Feature Importance (SIMFP)")
plt.show()

# Feature importance for Hashed Atom Pair
importances_h = clf_h.feature_importances_
indices_h = np.argsort(importances_h)[::-1]

# Plot feature importance for Hashed Atom Pair
plt.figure(figsize=(10, 6))
plt.bar(range(X_hashed.shape[1]), importances_h[indices_h], align="center")
plt.xticks(range(X_hashed.shape[1]), indices_h)
plt.title("Feature Importance (Hashed Atom Pair)")
plt.show()

