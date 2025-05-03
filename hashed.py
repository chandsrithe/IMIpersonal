import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator
from tqdm import tqdm

# Input file
input_file = 'fixed_input.smi'
df = pd.read_csv(input_file, sep=' ', header=None, names=['Mol_Num'])

# Set fingerprint size
fp_size = 1024
generator = GetAtomPairGenerator(fpSize=fp_size, includeChirality=True)

# Generate fingerprints with progress bar
fingerprints = []
for smiles in tqdm(df['SMILES'], desc="Generating Hashed Atom Pair Fingerprints"):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        fp = generator.GetFingerprint(mol)
        fingerprints.append(list(fp))
    else:
        fingerprints.append([None] * fp_size)

# Create fingerprint DataFrame
fp_df = pd.DataFrame(fingerprints, columns=[f'Bit_{i}' for i in range(fp_size)])

# Combine and save
result_df = pd.concat([df, fp_df], axis=1)
result_df.to_csv('hashed_atom_pair_fingerprints.csv', index=False)
print("✅ Hashed Atom Pair Fingerprints saved to 'hashed_atom_pair_fingerprints.csv'")


