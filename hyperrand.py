from sklearn.model_selection import GridSearchCV

# Hyperparameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Create a RandomForest model
clf_s = RandomForestClassifier(random_state=42)

# GridSearchCV
grid_search = GridSearchCV(estimator=clf_s, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)

# Fit grid search on training data
grid_search.fit(X_train_s_scaled, y_train_s)

# Get the best parameters
print(f"Best parameters: {grid_search.best_params_}")

# Train the model with the best parameters
best_clf_s = grid_search.best_estimator_

# Evaluate on test data
y_pred_s = best_clf_s.predict(X_test_s_scaled)
acc_s = accuracy_score(y_test_s, y_pred_s)
print(f"Improved SIMFP Accuracy after tuning: {acc_s:.2f}")

