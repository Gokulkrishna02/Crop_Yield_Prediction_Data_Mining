# ------------------------------------------------------------
# Complete Data Cleaning, Analysis & Visualization Pipeline
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, chi2_contingency
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
import os

# For VS Code: non-interactive backend (avoids blocking)
matplotlib.use('Agg')

# ===========================================
# 0. Load Dataset
# ===========================================
file_path = "crop_yield.csv"
if not os.path.exists(file_path):
    print(f"⚠️ Dataset file not found: {file_path}")
else:
    print(f"✅ Dataset loaded from: {file_path}")

data = pd.read_csv(file_path)
print("✅ Dataset successfully loaded.")
print("Shape:", data.shape)
print(data.head())

# ===========================================
# 1. Create Derived Columns
# ===========================================
data.loc[:, 'Rainfall_Deviation'] = data['Annual_Rainfall'] - data['Annual_Rainfall'].mean()
data.loc[:, 'Yield_per_Fertilizer'] = data['Yield'] / (data['Fertilizer'] + 1)

# ===========================================
# 2. Create Folder to Save Plots
# ===========================================
plot_folder = "crop_plots"
if not os.path.exists(plot_folder):
    os.makedirs(plot_folder)

# ===========================================
# 3. Initial Distribution Plots
# ===========================================
plt.figure(figsize=(16, 12))

plt.subplot(2, 2, 1)
sns.histplot(data['Rainfall_Deviation'], kde=True, color='orange')
plt.title("Rainfall Deviation Distribution")

plt.subplot(2, 2, 2)
sns.histplot(data['Yield_per_Fertilizer'], kde=True, color='green')
plt.title("Yield per Fertilizer Distribution")

plt.subplot(2, 2, 3)
sns.histplot(data['Yield'], kde=True, color='blue')
plt.title("Yield Distribution")

plt.subplot(2, 2, 4)
sns.histplot(data['Annual_Rainfall'], kde=True, color='salmon')
plt.title("Annual Rainfall Distribution")

plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "initial_distributions.png"))
plt.close()
print("✅ Saved: initial_distributions.png")

# ===========================================
# 4. Summary Statistics & Correlation
# ===========================================
print("\n📊 Summary Statistics:")
print(data.describe())

numeric_data = data.select_dtypes(include=[np.number])
print("\n📈 Correlation Matrix (Numeric Columns Only):")
print(numeric_data.corr())

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap (Numeric Columns Only)")
plt.savefig(os.path.join(plot_folder, "correlation_heatmap.png"))
plt.close()
print("✅ Saved: correlation_heatmap.png")

# ===========================================
# 5. Missing Values
# ===========================================
missing_count = data.isnull().sum()
total_missing = data.isnull().sum().sum()
missing_percentage = (data.isnull().sum() / len(data)) * 100

print("Total missing values in each column:\n", missing_count)
print("\nTotal missing values in the dataset:", total_missing)
print("\nPercentage of missing values per column:\n", missing_percentage)

data_cleaned = data.dropna()
print("Shape after removing missing rows:", data_cleaned.shape)
data_cleaned = data.dropna(axis=1)
print("Shape after removing missing columns:", data_cleaned.shape)

# ===========================================
# 6. Derived Features
# ===========================================
data.loc[:, 'Yield_per_Area'] = data['Yield'] / (data['Area'] + 1)
data.loc[:, 'Production_per_Rainfall'] = data['Production'] / (data['Annual_Rainfall'] + 1)
data.loc[:, 'Yield_per_Fertilizer'] = data['Yield'] / (data['Fertilizer'] + 1)
data.loc[:, 'Yield_per_Pesticide'] = data['Yield'] / (data['Pesticide'] + 1)
data.loc[:, 'Rainfall_Deviation'] = data['Annual_Rainfall'] - data.groupby('State')['Annual_Rainfall'].transform('mean')

print(data.head(10))

# ===========================================
# 7. Boxplots
# ===========================================
features = ['Yield', 'Yield_per_Area', 'Rainfall_Deviation', 'Production_per_Rainfall']
plt.figure(figsize=(12, 8))
for i, col in enumerate(features, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(y=data[col])
    plt.title(f'Boxplot of {col}')
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "boxplots.png"))
plt.close()
print("✅ Saved: boxplots.png")

# ===========================================
# 8. Outlier Removal using IQR
# ===========================================
def remove_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return data[(data[column] >= lower) & (data[column] <= upper)]

for col in features:
    data = remove_outliers_iqr(data, col)
print("Shape after outlier removal:", data.shape)

# ===========================================
# 9. Remove Duplicates
# ===========================================
duplicates = data[data.duplicated()]
print("Number of duplicate rows:", duplicates.shape[0])
data_cleaned = data.drop_duplicates()
print("Shape before removing duplicates:", data.shape)
print("Shape after removing duplicates:", data_cleaned.shape)

# ===========================================
# 10. Scatterplots & Correlation Heatmap
# ===========================================
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x='Annual_Rainfall', y='Yield', hue='Season', data=data)
plt.title("Annual Rainfall vs Yield")

plt.subplot(1, 2, 2)
sns.scatterplot(x='Fertilizer', y='Yield', hue='Crop', data=data)
plt.title("Fertilizer vs Yield")

plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "scatterplots.png"))
plt.close()
print("✅ Saved: scatterplots.png")

plt.figure(figsize=(10, 6))
sns.heatmap(data[['Annual_Rainfall', 'Yield', 'Fertilizer', 'Yield_per_Fertilizer', 'Pesticide', 'Yield_per_Area']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Selected Features)")
plt.savefig(os.path.join(plot_folder, "selected_corr_heatmap.png"))
plt.close()
print("✅ Saved: selected_corr_heatmap.png")

# ===========================================
# 11. Season vs Top Crops
# ===========================================
top_crops = data['Crop'].value_counts().nlargest(10).index
filtered_data = data[data['Crop'].isin(top_crops)]
plt.figure(figsize=(12, 6))
sns.countplot(x='Season', hue='Crop', data=filtered_data)
plt.title("Season vs Top 10 Crops")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "season_top_crops.png"))
plt.close()
print("✅ Saved: season_top_crops.png")

# ===========================================
# 12. Rainfall Category vs Yield
# ===========================================
data.loc[:, 'Rainfall_Bin'] = pd.cut(
    data['Annual_Rainfall'],
    bins=[0, 500, 1000, 1500, 2000, 3000],
    labels=['<500', '500-1000', '1000-1500', '1500-2000', '2000+']
)
plt.figure(figsize=(12, 5))
sns.barplot(x='Rainfall_Bin', y='Yield', hue='Season', data=data, ci=None)
plt.title("Average Yield by Rainfall Category and Season")
plt.ylabel("Average Yield")
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "rainfall_yield.png"))
plt.close()
print("✅ Saved: rainfall_yield.png")

# ===========================================
# 13. Normalization
# ===========================================
numeric_cols = [
    'Area', 'Production', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
    'Yield', 'Yield_per_Area', 'Production_per_Rainfall',
    'Yield_per_Fertilizer', 'Yield_per_Pesticide', 'Rainfall_Deviation'
]
scaler = MinMaxScaler()
data.loc[:, numeric_cols] = scaler.fit_transform(data[numeric_cols])
print(data.head(10))

# ===========================================
# 14. Correlation & Chi-square Tests
# ===========================================
continuous_cols = numeric_cols
categorical_cols = ['Crop', 'Crop_Year', 'Season', 'State']
results = []

# Pearson Correlation
for col in continuous_cols:
    corr, pval = pearsonr(data[col], data['Yield'])
    significance = 'Yes' if pval < 0.05 else 'No'
    results.append({'Variable': col, 'Test': 'Correlation', 'Correlation': corr, 'p-value': pval, 'Significant': significance})

# Chi-square for categorical
data.loc[:, 'Yield_bin'] = (data['Yield'] > data['Yield'].median()).astype(int)
for col in categorical_cols:
    contingency = pd.crosstab(data[col], data['Yield_bin'])
    chi2, pval, dof, expected = chi2_contingency(contingency)
    significance = 'Yes' if pval < 0.05 else 'No'
    results.append({'Variable': col, 'Test': 'Chi-square', 'p-value': pval, 'Significant': significance})

results_df = pd.DataFrame(results).sort_values('p-value').reset_index(drop=True)
print(results_df)

# ===========================================
# 15. Feature Correlation & Selection
# ===========================================
X = data[['Crop', 'Crop_Year', 'Season', 'State', 'Area', 'Production',
          'Annual_Rainfall', 'Fertilizer', 'Pesticide', 'Yield_per_Area',
          'Production_per_Rainfall', 'Yield_per_Fertilizer',
          'Yield_per_Pesticide', 'Rainfall_Deviation']]
y = data['Yield']

cat_cols = ['Crop', 'Season', 'State']
for col in cat_cols:
    X.loc[:, col] = pd.factorize(X[col])[0]

corr_matrix = X.corr()
to_drop = []
for col in corr_matrix.columns:
    for row in corr_matrix.index:
        if col != row and corr_matrix.loc[row, col] > 0.8:
            important = ['Yield_per_Area', 'Yield_per_Fertilizer', 'Yield_per_Pesticide']
            if col in important:
                continue
            to_drop.append(col)
            break

X = X.drop(columns=to_drop)
print("Dropped columns:", to_drop)
print("Remaining features:", X.columns.tolist())

# ===========================================
# 16. Variance Threshold
# ===========================================
X = X.reset_index(drop=True)
y = y.reset_index(drop=True)
selector = VarianceThreshold(threshold=0.01)
X_reduced = selector.fit_transform(X)
selected_features = X.columns[selector.get_support()]
print("Features kept after Variance Threshold:", selected_features.tolist())
print("Shape before:", X.shape, "Shape after:", X_reduced.shape)

df_reduced = pd.DataFrame(X_reduced, columns=selected_features)
df_reduced['Yield'] = y
print(df_reduced.head(10))

# ===========================================
# 17. Distance & Similarity Measures
# ===========================================
numeric_features = [
    'Area', 'Production', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
    'Yield_per_Area', 'Production_per_Rainfall', 'Yield_per_Fertilizer',
    'Yield_per_Pesticide', 'Rainfall_Deviation'
]
X = data[numeric_features].head(1000).values

euclidean_dist = pairwise_distances(X, metric='euclidean')
manhattan_dist = pairwise_distances(X, metric='manhattan')
cosine_sim = cosine_similarity(X)

print("Euclidean Distance (first 5x5):\n", euclidean_dist[:5, :5])
print("\nManhattan Distance (first 5x5):\n", manhattan_dist[:5, :5])
print("\nCosine Similarity (first 5x5):\n", cosine_sim[:5, :5])

# ===========================================
# 18. Chi-square for categorical
# ===========================================
categorical_cols = ['Crop', 'Season', 'State']
data.loc[:, 'Yield_bin'] = (data['Yield'] > data['Yield'].median()).astype(int)
results = []
for col in categorical_cols:
    contingency = pd.crosstab(data[col], data['Yield_bin'])
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    significance = 'Yes' if p_value < 0.05 else 'No'
    results.append({'Variable': col, 'Test': 'Chi-square', 'p-value': p_value, 'Significant': significance})

results_df = pd.DataFrame(results).sort_values('p-value').reset_index(drop=True)
print("\n=== Chi-square Results ===")
print(results_df)

# ===========================================
# 19. Yield Distribution by Numeric Columns
# ===========================================
for col in numeric_features:
    plt.figure(figsize=(6, 4))
    sns.histplot(data=data, x=col, hue='Yield_bin', kde=True, stat='density', palette='Set1')
    plt.title(f'Distribution of {col} by Yield (High/Low)')
    plt.xlabel(col)
    plt.ylabel('Density')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, f"{col}_yield_distribution.png"))
    plt.close()

# ===========================================
# 20. Categorical vs Yield (Countplots)
# ===========================================
for col in categorical_cols:
    plt.figure(figsize=(10, 6))
    sns.countplot(x=col, hue='Yield_bin', data=data, palette='Set2')
    plt.title(f'{col} vs Yield (High/Low)')
    plt.xlabel(col)
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, f"{col}_yield_countplot.png"))
    plt.close()

# ===========================================
# 21. Correlation Heatmap (All Numeric)
# ===========================================
numeric_cols = [
    'Crop_Year', 'Area', 'Production', 'Annual_Rainfall', 'Fertilizer',
    'Pesticide', 'Yield', 'Yield_per_Area', 'Production_per_Rainfall',
    'Yield_per_Fertilizer', 'Yield_per_Pesticide', 'Rainfall_Deviation'
]
plt.figure(figsize=(10, 6))
sns.heatmap(data[numeric_cols].corr(), annot=True, fmt=".2f", cmap='coolwarm')
plt.title("Correlation Matrix of Numeric Features")
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "all_numeric_corr_heatmap.png"))
plt.close()

# ===========================================
# 22. Scatterplot
# ===========================================
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Area', y='Yield_per_Area', hue='Yield', data=data.head(100))
plt.title("Yield distribution across Area and Yield_per_Area")
plt.xlabel("Area")
plt.ylabel("Yield_per_Area")
plt.tight_layout()
plt.savefig(os.path.join(plot_folder, "area_yield_scatter.png"))
plt.close()

# ===========================================
# 23. Final Dataset
# ===========================================
print("The final and cleaned dataset:")
print(df_reduced)
df_reduced.to_csv("cleaned_crop_data_final.csv", index=False)
print("✅ Saved final cleaned dataset: cleaned_crop_data_final.csv")

# ===========================================
# 24. Train-Test Split (80-20)
# ===========================================
# -------------------------------
# 4. Train-Test Split
# -------------------------------
target_col = "Yield"
X = df_reduced.drop(target_col, axis=1)
y = df_reduced[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print("Training data shape:", X_train.shape)
print("Test data shape   :", X_test.shape)

# -------------------------------
# 5. Save Train/Test Data
# -------------------------------
train_data = X_train.copy()
train_data[target_col] = y_train
test_data = X_test.copy()
test_data[target_col] = y_test

train_data.to_csv("crop_train.csv", index=False)
test_data.to_csv("crop_test.csv", index=False)
print(f"\n✅ Training and Test datasets saved as CSV")
print(f"✅ All plots saved in folder '{plot_folder}'")


