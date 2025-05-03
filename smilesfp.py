import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Load SMILES from fixed_input.smi
smiles = []
names = []
with open("fixed_smiles/fixed_input.smi") as f:
    for line in f:
        smi, name = line.strip().split("\t")
        smiles.append(smi)
        names.append(name)

# Character-level SMIFP using 3-grams
vectorizer = CountVectorizer(analyzer='char', ngram_range=(3, 3))  # You can also try (2,3) for variety
X = vectorizer.fit_transform(smiles)

# Convert to DataFrame
df = pd.DataFrame(X.toarray(), columns=[f'SMIFP_{feat}' for feat in vectorizer.get_feature_names_out()])
df.insert(0, "Name", names)

# Save
df.to_csv("smifp_fingerprints.csv", index=False)
print("✅ SMIFP (3-gram) fingerprint saved to smifp_fingerprints.csv")

