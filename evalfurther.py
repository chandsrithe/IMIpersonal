from sklearn.metrics import classification_report, roc_auc_score

# SMIFP
print("SMIFP Classification Report:")
print(classification_report(y_test_s, y_pred_s))
print("SMIFP AUC:", roc_auc_score(y_test_s, y_pred_s))

# Hashed Atom Pair
print("Hashed Atom Pair Classification Report:")
print(classification_report(y_test_h, y_pred_h))
print("Hashed AUC:", roc_auc_score(y_test_h, y_pred_h))

