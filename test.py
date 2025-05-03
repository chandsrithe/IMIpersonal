# from rdkit import Chem
# from rdkit.Avalon import pyAvalonTools
# import pandas as pd

# # Load your SMILES
# smiles_list = []
# with open("fixed_input.smi") as f:
#     for line in f:
#         parts = line.strip().split()
#         if len(parts) == 2:
#             smiles, name = parts
#         else:
#             smiles, name = parts[0], f"Mol_{len(smiles_list)}"
#         smiles_list.append((name, smiles))

# # Compute Avalon fingerprints
# fingerprints = []
# for name, smi in smiles_list:
#     mol = Chem.MolFromSmiles(smi)
#     if mol:
#         fp = pyAvalonTools.GetAvalonFP(mol, nBits=512)
#         bitstring = list(fp.ToBitString())  # Convert to list of '0'/'1'
#         fingerprints.append([name] + bitstring)
#     else:
#         print(f"[WARNING] Invalid SMILES: {smi}")
#         fingerprints.append([name] + ['NaN']*512)

# # Convert to DataFrame
# columns = ['Name'] + [f'Avalon_{i}' for i in range(512)]
# df = pd.DataFrame(fingerprints, columns=columns)

# # Save to CSV
# df.to_csv("avalon_fingerprints.csv", index=False)
# print("✅ Avalon fingerprints saved to 'avalon_fingerprints.csv'")

import pandas as pd
import os

# List of fingerprint CSV files to update
fingerprint_files = [
    "smifp_fingerprints.csv",
    "hashed_atom_pair_fingerprints.csv",
    "rdkit_fingerprints.csv",
    "avalon_fingerprints.csv"
]

# ✅ FIX: Read as CSV instead of Excel
features_df = pd.read_csv("dataset_with_add_features.csv")  # <-- Corrected

# Only keep required columns
columns_to_add = ['Class', 'AATS2d', 'AATS2v', 'AATS1d', 'AATS3d']
selected_features = features_df[columns_to_add]

# Optional: Drop rows with missing values in selected features
selected_features = selected_features.dropna()

# Process each fingerprint file
for file in fingerprint_files:
    print(f"📁 Processing: {file}")
    
    # Check if file exists
    if not os.path.exists(file):
        print(f"❌ File not found: {file}")
        continue
    
    # Load fingerprint data
    fp_df = pd.read_csv(file)
    
    # Check row match
    # if len(fp_df) != len(selected_features):
    #     print(f"❌ Skipping {file}: Row mismatch.")
    #     print(f"Fingerprint file rows: {len(fp_df)}")
    #     print(f"Selected features rows: {len(selected_features)}")
    #     continue

    # Append selected features
    merged_df = pd.concat([fp_df.reset_index(drop=True), selected_features.reset_index(drop=True)], axis=1)
    
    # Save to new file
    output_file = file.replace(".csv", "_with_extra_features.csv")
    merged_df.to_csv(output_file, index=False)
    print(f"✅ Saved updated file: {output_file}")

print("\n🎉 All applicable fingerprint files processed and saved.")






