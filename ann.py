import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Function to build and train ANN model
def build_and_train_ann_model(X_train, X_test, y_train, y_test, title_prefix=""):
    # Build ANN model
    model = Sequential([
        Dense(128, input_dim=X_train.shape[1], activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')  # For binary classification
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Early stopping to avoid overfitting
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32, callbacks=[es], verbose=0)

    # Evaluate model
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n📊 {title_prefix} - ANN Accuracy: {round(accuracy, 4)}")

    # Plot training curve
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title(f"{title_prefix} - ANN Training Accuracy Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{title_prefix}_ann_training_curve.png")
    plt.show()

    # Predictions & Confusion Matrix
    y_pred = (model.predict(X_test) > 0.5).astype("int32")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{title_prefix} - ANN Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"{title_prefix}_confusion_matrix.png")
    plt.show()

# Run ANN models for SMIFP and Hashed
# build_and_train_ann_model(X_train_s_scaled, X_test_s_scaled, y_train_s, y_test_s, title_prefix="SMIFP")
# build_and_train_ann_model(X_train_h_scaled, X_test_h_scaled, y_train_h, y_test_h, title_prefix="Hashed")

