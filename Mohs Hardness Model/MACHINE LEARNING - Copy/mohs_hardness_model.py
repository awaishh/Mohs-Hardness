import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as XGBRegressor
from sklearn.pipeline import Pipeline

train_data = pd.read_csv('data/train.csv')

print("Dataset Info:")
print(f"Number of samples: {train_data.shape[0]}")
print(f"Number of features: {train_data.shape[1] - 1}")

print("\nMissing values per column:")
print(train_data.isnull().sum())

print("\nStatistical Summary:")
print(train_data.describe())

plt.figure(figsize=(10, 6))
sns.histplot(train_data['Hardness'], kde=True)
plt.title('Distribution of Mohs Hardness')
plt.xlabel('Hardness')
plt.ylabel('Frequency')
plt.savefig('hardness_distribution.png')
plt.close()

plt.figure(figsize=(12, 10))
correlation_matrix = train_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlations')
plt.tight_layout()
plt.savefig('correlation_matrix.png')
plt.close()

X = train_data.drop('Hardness', axis=1)
y = train_data['Hardness']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = StandardScaler()

models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(),
    'Lasso Regression': Lasso(),
    'Random Forest': RandomForestRegressor(random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42),
    'XGBoost': XGBRegressor.XGBRegressor(random_state=42)
}

def evaluate_model(model, X_train, X_val, y_train, y_val):
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)
    y_train_pred = pipeline.predict(X_train)
    y_val_pred = pipeline.predict(X_val)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    val_mae = mean_absolute_error(y_val, y_val_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    return {
        'Training RMSE': train_rmse,
        'Validation RMSE': val_rmse,
        'Validation MAE': val_mae,
        'Validation R²': val_r2,
        'Pipeline': pipeline
    }

results = {}
for name, model in models.items():
    print(f"Evaluating {name}...")
    results[name] = evaluate_model(model, X_train, X_val, y_train, y_val)

best_model_name = min(results, key=lambda x: results[x]['Validation RMSE'])
best_pipeline = results[best_model_name]['Pipeline']

print(f"\nBest Model: {best_model_name}")
print(f"Validation RMSE: {results[best_model_name]['Validation RMSE']:.4f}")
print(f"Validation MAE: {results[best_model_name]['Validation MAE']:.4f}")
print(f"Validation R²: {results[best_model_name]['Validation R²']:.4f}")

param_grid = {}
if best_model_name == 'Linear Regression':
    param_grid = {}
elif best_model_name == 'Ridge Regression':
    param_grid = {'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100]}
elif best_model_name == 'Lasso Regression':
    param_grid = {'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100]}
elif best_model_name == 'Random Forest':
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [None, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10]
    }
elif best_model_name == 'Gradient Boosting':
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__learning_rate': [0.01, 0.1, 0.2],
        'model__max_depth': [3, 5, 7]
    }
elif best_model_name == 'XGBoost':
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__learning_rate': [0.01, 0.1, 0.2],
        'model__max_depth': [3, 5, 7]
    }

if param_grid:
    print("\nFine-tuning the best model...")
    grid_search = GridSearchCV(
        best_pipeline,
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    best_tuned_pipeline = grid_search.best_estimator_
    y_val_pred = best_tuned_pipeline.predict(X_val)
    tuned_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    tuned_mae = mean_absolute_error(y_val, y_val_pred)
    tuned_r2 = r2_score(y_val, y_val_pred)
    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Tuned Validation RMSE: {tuned_rmse:.4f}")
    print(f"Tuned Validation MAE: {tuned_mae:.4f}")
    print(f"Tuned Validation R²: {tuned_r2:.4f}")
    best_pipeline = best_tuned_pipeline
else:
    print("\nNo hyperparameters to tune for Linear Regression.")

final_model = best_pipeline.fit(X, y)

y_pred = final_model.predict(X)

plt.figure(figsize=(10, 6))
plt.scatter(y, y_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.title('Actual vs Predicted Mohs Hardness')
plt.xlabel('Actual Hardness')
plt.ylabel('Predicted Hardness')
plt.savefig('actual_vs_predicted.png')
plt.close()

if best_model_name in ['Random Forest', 'Gradient Boosting', 'XGBoost']:
    model = best_pipeline.named_steps['model']
    feature_importances = model.feature_importances_
    feature_names = X.columns
    sorted_idx = np.argsort(feature_importances)
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(sorted_idx)), feature_importances[sorted_idx])
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
    plt.title('Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

test_data = pd.read_csv('data/test.csv')

test_predictions = final_model.predict(test_data)

submission = pd.DataFrame({
    'Id': test_data.index,
    'Hardness': test_predictions
})
submission.to_csv('mohs_hardness_predictions.csv', index=False)

print("\nPredictions saved to 'mohs_hardness_predictions.csv'")

import joblib
joblib.dump(final_model, "model.pkl")
