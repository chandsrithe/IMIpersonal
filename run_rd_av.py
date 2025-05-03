# ANN
ann_avalon = build_ann(X_train_a.shape[1])
train_and_evaluate(ann_avalon, X_train_a, y_train_a, X_test_a, y_test_a, "ANN - Avalon")

ann_rdkit = build_ann(X_train_r.shape[1])
train_and_evaluate(ann_rdkit, X_train_r, y_train_r, X_test_r, y_test_r, "ANN - RDKit")

# CNN
cnn_avalon = build_cnn(X_train_a.shape[1])
train_and_evaluate(cnn_avalon, X_train_a, y_train_a, X_test_a, y_test_a, "CNN - Avalon")

cnn_rdkit = build_cnn(X_train_r.shape[1])
train_and_evaluate(cnn_rdkit, X_train_r, y_train_r, X_test_r, y_test_r, "CNN - RDKit")

