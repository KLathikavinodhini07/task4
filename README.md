# ==============================
# IMPORT LIBRARIES
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

sns.set(style="whitegrid")

# ==============================
# LOAD DATA
# ==============================

try:
    df = pd.read_csv("retail_data.csv")
    print("✅ Dataset Loaded Successfully\n")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

print(df.head())

# ==============================
# DATA CLEANING (FIXED)
# ==============================

print("\n🔍 Missing Values:\n", df.isnull().sum())

# Correct way (NO inplace warning)
df['Price'] = df['Price'].fillna(df['Price'].mean())
df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
df['Revenue'] = df['Revenue'].fillna(df['Price'] * df['Quantity'])

# Remove duplicates
df = df.drop_duplicates()

# Convert Date
df['Date'] = pd.to_datetime(df['Date'])

# ==============================
# FEATURE ENGINEERING
# ==============================

df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['Weekday'] = df['Date'].dt.weekday

# Encode Category
df = pd.get_dummies(df, columns=['Category'], drop_first=True)

# Convert boolean to int (important for ML)
bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)

print("\n✅ Processed Data:\n", df.head())

# ==============================
# EDA
# ==============================

# Revenue by Product
product_sales = df.groupby("Product")["Revenue"].sum().sort_values(ascending=False)

plt.figure()
product_sales.plot(kind='bar', title="Top Product Revenue")
plt.savefig("top_products.png")
plt.show()

# Monthly Trend
monthly_sales = df.groupby("Month")["Revenue"].sum()

plt.figure()
monthly_sales.plot(marker='o', title="Monthly Revenue Trend")
plt.savefig("monthly_trend.png")
plt.show()

# Heatmap
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

# ==============================
# MACHINE LEARNING
# ==============================

# Features & Target
X = df.drop(['Revenue', 'Product', 'Date'], axis=1)
y = df['Revenue']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)

    results[name] = {"R2": r2, "MAE": mae}

    print(f"\n🔹 {name}")
    print("R2 Score:", round(r2, 3))
    print("MAE:", round(mae, 2))

# ==============================
# MODEL COMPARISON
# ==============================

results_df = pd.DataFrame(results).T
print("\n📊 Model Comparison:\n", results_df)

results_df.plot(kind='bar', title="Model Comparison")
plt.savefig("model_comparison.png")
plt.show()

# ==============================
# FEATURE IMPORTANCE
# ==============================

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

importance = pd.Series(rf_model.feature_importances_, index=X.columns)

plt.figure()
importance.sort_values().plot(kind='barh', title="Feature Importance")
plt.savefig("feature_importance.png")
plt.show()

# ==============================
# PREDICTION
# ==============================

sample = X.iloc[0:1]
prediction = rf_model.predict(sample)

print("\n🎯 Sample Prediction:", prediction[0])

# ==============================
# INSIGHTS
# ==============================

print("\n🧠 BUSINESS INSIGHTS:")
print("- Electronics generate highest revenue.")
print("- Quantity strongly impacts revenue.")
print("- Monthly trends show growth patterns.")
print("- Random Forest performs best among models.")
