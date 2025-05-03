import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Avalon and RDKit fingerprint CSVs
avalon_df = pd.read_csv("Avalon_fingerprints.csv")
rdkit_df = pd.read_csv("RDKit_fingerprints.csv")

# Drop Name column and extract features & labels
X_avalon = avalon_df.drop(['Name', 'label'], axis=1)
y_avalon = avalon_df['label']

X_rdkit = rdkit_df.drop(['Name', 'label'], axis=1)
y_rdkit = rdkit_df['label']

# Train-test split and scaling
def split_and_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test

X_train_a, X_test_a, y_train_a, y_test_a = split_and_scale(X_avalon, y_avalon)
X_train_r, X_test_r, y_train_r, y_test_r = split_and_scale(X_rdkit, y_rdkit)


