# ------------------------------------------------------
# Crop Yield Prediction – Gradient Boosting Regression + Full Regression Analysis
# ------------------------------------------------------

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, r2_score, explained_variance_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -----------------------------
# 1️⃣ Load Preprocessed Train/Test Data
# -----------------------------
train_data = pd.read_csv("crop_train.csv")
test_data = pd.read_csv("crop_test.csv")

target_col = "Yield"
X_train = train_data.drop(target_col, axis=1)
y_train = train_data[target_col]
X_test = test_data.drop(target_col, axis=1)
y_test = test_data[target_col]

# -----------------------------
# 2️⃣ Train Gradient Boosting Model
# -----------------------------
gb = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)
gb.fit(X_train, y_train)

# -----------------------------
# 3️⃣ Predictions
# -----------------------------
y_pred = gb.predict(X_test)
residuals = y_test - y_pred

# -----------------------------
# 4️⃣ Regression Metrics
# -----------------------------
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
mape = np.mean(np.abs(residuals / y_test)) * 100
med_ae = median_absolute_error(y_test, y_pred)
expl_var = explained_variance_score(y_test, y_pred)

print("\n==================== Regression Metrics ====================")
print("R² Score                  :", round(r2, 4))
print("Explained Variance Score   :", round(expl_var, 4))
print("Mean Squared Error (MSE)  :", round(mse, 4))
print("Root Mean Squared Error    :", round(rmse, 4))
print("Mean Absolute Error (MAE) :", round(mae, 4))
print("Median Absolute Error      :", round(med_ae, 4))
print("Mean Absolute Percentage Error (MAPE) :", round(mape, 2), "%")

# -----------------------------
# 5️⃣ Feature Importance
# -----------------------------
importances = gb.feature_importances_
feat_names = X_train.columns
feat_imp_df = pd.DataFrame({
    "Feature": feat_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(8,6))
sns.barplot(x="Importance", y="Feature", data=feat_imp_df, color="skyblue")
plt.title("Feature Importance – Crop Yield Prediction")
plt.tight_layout()
plt.show()

# -----------------------------
# 6️⃣ Predicted vs Actual Plot
# -----------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, color='darkorange', alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Predicted vs Actual Crop Yield")
plt.tight_layout()
plt.show()

# -----------------------------
# 7️⃣ Residuals Plot
# -----------------------------
plt.figure(figsize=(6,6))
plt.scatter(y_pred, residuals, color='purple', alpha=0.6)
plt.axhline(0, color='black', linestyle='--', lw=2)
plt.xlabel("Predicted Yield")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residuals Plot")
plt.tight_layout()
plt.show()

# -----------------------------
# 8️⃣ Residuals Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.histplot(residuals, kde=True, color='green', bins=20)
plt.xlabel("Residuals")
plt.title("Distribution of Residuals")
plt.tight_layout()
plt.show()

# -----------------------------
# 9️⃣ Cumulative Error Plot
# -----------------------------
cumulative_error = np.cumsum(residuals)
plt.figure(figsize=(6,4))
plt.plot(cumulative_error, color='red')
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Error")
plt.title("Cumulative Error Over Samples")
plt.tight_layout()
plt.show() 