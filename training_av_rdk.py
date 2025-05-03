from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def train_and_evaluate(model, X_train, y_train, X_test, y_test, label):
    print(f"\n🔁 Training {label}...")
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2,
              verbose=0, callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])
    
    y_pred = (model.predict(X_test) > 0.5).astype("int32")
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ {label} Accuracy: {acc:.4f}")
    print("📄 Classification Report:\n", classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{label} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

