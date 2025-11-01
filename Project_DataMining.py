import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# Load data
data = pd.read_csv("injury_data.csv")

# Preprocess data
data.fillna(data.median(numeric_only=True), inplace=True)
data["BMI"] = data["Player_Weight"] / ((data["Player_Height"] / 100) ** 2)

# Feature selection
X = data[["Player_Age", "BMI", "Previous_Injuries", "Training_Intensity"]]
y = data["Recovery_Time"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
}
grid_search = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Best model
best_model = grid_search.best_estimator_

# Model evaluation
y_pred = best_model.predict(X_test)
mae, mse, r2 = mean_absolute_error(y_test, y_pred), mean_squared_error(y_test, y_pred), r2_score(y_test, y_pred)

# Display evaluation metrics
print(f"MAE: {mae:.2f} days | MSE: {mse:.2f} | R²: {r2:.2f}")

# Visualize Actual vs Predicted Recovery Time
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Recovery Time (Days)")
plt.ylabel("Predicted Recovery Time (Days)")
plt.title("Actual vs. Predicted Recovery Time")
plt.show()

# Feature importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

sns.barplot(x="Importance", y="Feature", data=feature_importance)
plt.title("Feature Importance")
plt.show()

# Save the model
joblib.dump(best_model, "recovery_time_model.pkl")

# Predict functio8n
def predict_recovery(new_data):
    model = joblib.load("recovery_time_model.pkl")
    return model.predict(new_data)

# Example prediction
new_player = pd.DataFrame({
    "Player_Age": [30],
    "BMI": [24.5],
    "Previous_Injuries": [2],
    "Training_Intensity": [0.8]
})

print(f"Predicted Recovery Time for New Player: {predict_recovery(new_player)[0]:.2f} days")
