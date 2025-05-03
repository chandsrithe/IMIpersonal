import pandas as pd
import cnn

# Load SMIFP
simfp_df = pd.read_csv('/home/chandana/IBD/ifsc/endsem_project/PaDEL-Descriptor/necessary stuffs/smifp_fingerprints.csv')
hashed_ap_df = pd.read_csv('/home/chandana/IBD/ifsc/endsem_project/PaDEL-Descriptor/necessary stuffs/hashed_atom_pair_fingerprints.csv')

# Drop the 'Name' column instead of 'label'
X_simfp = simfp_df.drop('Name', axis=1)
X_hashed = hashed_ap_df.drop('Name', axis=1)

# Optional: If you still want to assign y values, you can create dummy labels or load them from somewhere else
# For example:
# y_simfp = pd.Series([...])  # Replace with actual labels if available
# y_hashed = pd.Series([...])

print("✅ Data loaded successfully.")

# Example: Assign 0 to first half and 1 to second half

