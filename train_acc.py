import pandas as pd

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




