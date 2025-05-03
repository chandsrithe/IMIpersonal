import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load fingerprints
simfp_df = pd.read_csv("smifp_fingerprints.csv")
hashed_ap_df = pd.read_csv("hashed_atom_pair_fingerprints.csv")

# Drop Name column
X_simfp = simfp_df.drop('Name', axis=1)
X_hashed = hashed_ap_df.drop('Name', axis=1)

# Create dummy labels
n_simfp = len(X_simfp)
y_simfp = pd.Series([0] * (n_simfp//2) + [1] * (n_simfp - n_simfp//2))

n_hashed = len(X_hashed)
y_hashed = pd.Series([0] * (n_hashed//2) + [1] * (n_hashed - n_hashed//2))

# Split for SIMFP data
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simfp, y_simfp, test_size=0.2, stratify=y_simfp, random_state=42)

# Split for Hashed Atom Pair data
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_hashed, y_hashed, test_size=0.2, stratify=y_hashed, random_state=42)

# Standardize features
scaler_s = StandardScaler()
X_train_s_scaled = scaler_s.fit_transform(X_train_s)
X_test_s_scaled = scaler_s.transform(X_test_s)

scaler_h = StandardScaler()
X_train_h_scaled = scaler_h.fit_transform(X_train_h)
X_test_h_scaled = scaler_h.transform(X_test_h)

# Train the models for SIMFP and Hashed Atom Pair features
clf_s = RandomForestClassifier(random_state=42)
clf_s.fit(X_train_s_scaled, y_train_s)

clf_h = RandomForestClassifier(random_state=42)
clf_h.fit(X_train_h_scaled, y_train_h)

# Evaluate the models
y_pred_s = clf_s.predict(X_test_s_scaled)
acc_s = accuracy_score(y_test_s, y_pred_s)

y_pred_h = clf_h.predict(X_test_h_scaled)
acc_h = accuracy_score(y_test_h, y_pred_h)

# Print the accuracy
print(f"SIMFP Accuracy: {acc_s:.2f}")
print(f"Hashed Atom Pair Accuracy: {acc_h:.2f}")

# Save the trained models if needed
import joblib
joblib.dump(clf_s, 'simfp_model.pkl')
joblib.dump(clf_h, 'hashed_model.pkl')

print("Models saved successfully.")
