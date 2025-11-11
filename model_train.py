# =============================================================
# ⚡ MODEL TRAINING: EV RANGE PREDICTOR
# =============================================================


import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
data_path = 'data/raw/ElectricCarData_Clean.csv'

if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at {data_path}. Please check your folder structure!")

print("✅ Loading dataset...")
df = pd.read_csv(data_path)
print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.\n")

# -----------------------------
# 2️⃣ Inspect and Preprocess
# -----------------------------
print("🔍 Checking for missing values...")
print(df.isnull().sum(), "\n")

# Drop unnecessary columns (if any exist)
drop_cols = ['Model'] if 'Model' in df.columns else []
df = df.drop(columns=drop_cols, errors='ignore')

# Handle categorical columns
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"Encoded column: {col}")

# -----------------------------
# 3️⃣ Define Features and Target
# -----------------------------

target_col = 'Range_Km'

if target_col not in df.columns:
    raise KeyError(f"❌ Column '{target_col}' not found in dataset. Check the CSV header!")

X = df.drop(columns=[target_col])
y = df[target_col]

# -----------------------------
# 4️⃣ Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"📊 Training data: {X_train.shape}, Testing data: {X_test.shape}\n")

# -----------------------------
# 5️⃣ Scale Features
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6️⃣ Train Model
# -----------------------------
print("⚙️ Training Random Forest model...")
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

# -----------------------------
# 7️⃣ Evaluate Model
# -----------------------------
y_pred = model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"✅ Model training complete!")
print(f"📉 MAE: {mae:.2f}")
print(f"📈 R² Score: {r2:.2f}\n")

# -----------------------------
# 8️⃣ Save Model and Scaler
# -----------------------------
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/ev_range_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

print("💾 Model and scaler saved successfully in /models/")
print("🎉 Training pipeline complete!")
