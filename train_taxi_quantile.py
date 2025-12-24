import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle

df = pd.read_csv('taxi_trip_pricing.csv')
df = df.dropna(subset=['Trip_Price']).reset_index(drop=True)

target = 'Trip_Price'
feature_cols = [col for col in df.columns if col != target]

label_encoders = {}
df_proc = df.copy()
for col in feature_cols:
    if df_proc[col].dtype == 'object':
        df_proc[col] = df_proc[col].fillna('missing').astype(str)
        le = LabelEncoder()
        df_proc[col] = le.fit_transform(df_proc[col])
        label_encoders[col] = le

X = df_proc[feature_cols]
y = df_proc[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

quantiles = [0.1, 0.5, 0.9]
models = {}

for q in quantiles:
    print(f"Обучение квантиля {int(q*100)}%...")
    model = xgb.XGBRegressor(
        objective='reg:quantileerror',
        quantile_alpha=q,
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    models[q] = model

# Сохранение
with open('taxi_model.pkl', 'wb') as f: pickle.dump(models, f)
with open('taxi_features.pkl', 'wb') as f: pickle.dump(feature_cols, f)
with open('taxi_encoders.pkl', 'wb') as f: pickle.dump(label_encoders, f)

print("✅ Квантильная модель готова!")