from rdkit import Chem
from rdkit.Avalon import pyAvalonTools
import pandas as pd

# Load your SMILES
smiles_list = []
with open("fixed_input.smi") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            smiles, name = parts
        else:
            smiles, name = parts[0], f"Mol_{len(smiles_list)}"
        smiles_list.append((name, smiles))

# Compute Avalon fingerprints
fingerprints = []
for name, smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        fp = pyAvalonTools.GetAvalonFP(mol, nBits=512)
        bitstring = list(fp.ToBitString())  # Convert to list of '0'/'1'
        fingerprints.append([name] + bitstring)
    else:
        print(f"[WARNING] Invalid SMILES: {smi}")
        fingerprints.append([name] + ['NaN']*512)

# Convert to DataFrame
columns = ['Name'] + [f'Avalon_{i}' for i in range(512)]
df = pd.DataFrame(fingerprints, columns=columns)

# Save to CSV
df.to_csv("avalon_fingerprints.csv", index=False)
print("✅ Avalon fingerprints saved to 'avalon_fingerprints.csv'")


