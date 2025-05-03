import os
import csv
from rdkit import Chem
from rdkit.Chem import RDKFingerprint

# Input and output paths
input_path = 'smiles_input/fixed_input.smi'
output_path = 'rdkit_fingerprints.csv'

# Function to convert fingerprint to binary list
def fp_to_list(fp):
    return list(fp)

# Open the SMILES file and process it
with open(input_path, 'r') as infile, open(output_path, 'w', newline='') as outfile:
    writer = csv.writer(outfile)

    # Write header
    header_written = False

    for line in infile:
        parts = line.strip().split()
        if not parts:
            continue
        smiles = parts[0]
        name = parts[1] if len(parts) > 1 else "Unknown"

        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = RDKFingerprint(mol)
            bitlist = fp_to_list(fp)

            # Write header once
            if not header_written:
                header = ['Name'] + [f'Bit_{i}' for i in range(len(bitlist))]
                writer.writerow(header)
                header_written = True

            writer.writerow([name] + bitlist)
        else:
            print(f"Invalid SMILES: {smiles}")

