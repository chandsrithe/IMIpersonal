import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from cnn import build_and_train_cnn_model
from ann import build_and_train_ann_model


print("🔍 Loading data...")
# === Step 1: Load Data ===
simfp_df = pd.read_csv("smifp_fingerprints.csv")
hashed_ap_df = pd.read_csv("hashed_atom_pair_fingerprints.csv")

# Drop Name column
X_simfp = simfp_df.drop('Name', axis=1)
X_hashed = hashed_ap_df.drop('Name', axis=1)

# Dummy labels
y_simfp = pd.Series([0] * (len(X_simfp)//2) + [1] * (len(X_simfp) - len(X_simfp)//2))
y_hashed = pd.Series([0] * (len(X_hashed)//2) + [1] * (len(X_hashed) - len(X_hashed)//2))

# === Step 2: Split & Scale ===
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simfp, y_simfp, test_size=0.2, stratify=y_simfp, random_state=42)
scaler_s = StandardScaler()
X_train_s_scaled = scaler_s.fit_transform(X_train_s)
X_test_s_scaled = scaler_s.transform(X_test_s)

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_hashed, y_hashed, test_size=0.2, stratify=y_hashed, random_state=42)
scaler_h = StandardScaler()
X_train_h_scaled = scaler_h.fit_transform(X_train_h)
X_test_h_scaled = scaler_h.transform(X_test_h)

# === Step 3: Define Models ===
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "Bagging": BaggingClassifier(random_state=42)
}

# === Step 4: Evaluation Function ===
def evaluate_models(X_train, X_test, y_train, y_test, title_prefix=""):
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n📊 {title_prefix} - {name}")
        print("Accuracy:", round(acc, 4))
        print("Classification Report:\n", classification_report(y_test, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{title_prefix} - {name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()

        results[name] = acc
    return results

# === Step 5: Run Evaluations ===
print("🔍 Evaluating SMIFP...")
smifp_results = evaluate_models(X_train_s_scaled, X_test_s_scaled, y_train_s, y_test_s, title_prefix="SMIFP")

print("🔍 Evaluating Hashed Atom Pair...")
hashed_results = evaluate_models(X_train_h_scaled, X_test_h_scaled, y_train_h, y_test_h, title_prefix="Hashed")

# === Step 6: Accuracy Comparison Bar Chart ===
def plot_results(smifp_results, hashed_results):
    df = pd.DataFrame([smifp_results, hashed_results], index=["SMIFP", "Hashed"])
    df.T.plot(kind="bar", figsize=(10,6))
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=0)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend(title="Fingerprint Type")
    plt.savefig("model_accuracy_comparison.png")
    plt.show()

plot_results(smifp_results, hashed_results)

# Run CNN models for SMIFP and Hashed
build_and_train_cnn_model(X_train_s_scaled, X_test_s_scaled, y_train_s, y_test_s, title_prefix="SMIFP")
build_and_train_cnn_model(X_train_h_scaled, X_test_h_scaled, y_train_h, y_test_h, title_prefix="Hashed")

build_and_train_ann_model(X_train_s_scaled, X_test_s_scaled, y_train_s, y_test_s, title_prefix="SMIFP")
build_and_train_ann_model(X_train_h_scaled, X_test_h_scaled, y_train_h, y_test_h, title_prefix="Hashed")

