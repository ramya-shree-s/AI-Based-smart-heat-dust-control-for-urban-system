
# ============================================================
# CLIMA HYBRID LSTM-XGBOOST MODEL TRAINING
# Single dataset: clima_dataset.csv
# Moisture removed completely
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error
)
from xgboost import XGBClassifier, XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

# ---------------- CONFIGURATION ----------------

DATASET = "clima_dataset.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

SEQUENCE_LENGTH = 30
EPOCHS = 25
BATCH_SIZE = 64
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------- LOAD DATA ----------------

if not os.path.exists(DATASET):
    raise FileNotFoundError(
        f"{DATASET} not found. Run dataset.py first."
    )

df = pd.read_csv(DATASET)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

if "Moisture" in df.columns:
    df.drop(columns=["Moisture"], inplace=True)

print("\nDataset:", DATASET)
print("Rows:", len(df))
print("Moisture used:", False)

# Sensor inputs available at prediction time
FEATURES = [
    "Temperature", "Humidity", "Light", "Air",
    "Pressure", "Rain_Sensor", "Rain_Detected"
]

# Validate required columns
required = FEATURES + [
    "Weather", "Air_Quality", "Rain_Within_5_Min",
    "Temperature_15_Min", "Temperature_30_Min",
    "Temperature_60_Min", "Humidity_15_Min",
    "Humidity_30_Min", "Humidity_60_Min"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=required).reset_index(drop=True)

# Chronological split: 70% train, 10% calibration,
# 20% final test. Do not randomly shuffle time-series data.
n = len(df)
train_end = int(n * 0.70)
cal_end = int(n * 0.80)

train_df = df.iloc[:train_end].copy()
cal_df = df.iloc[train_end:cal_end].copy()
test_df = df.iloc[cal_end:].copy()

print(f"\nTraining rows: {len(train_df)}")
print(f"Calibration rows: {len(cal_df)}")
print(f"Testing rows: {len(test_df)}")

# ============================================================
# 1. WEATHER CLASSIFICATION - RANDOM FOREST
# ============================================================

def train_random_forest(target, filename):

    X_train = train_df[FEATURES]
    y_train = train_df[target]

    X_test = test_df[FEATURES]
    y_test = test_df[target]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=4,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"\n{'='*55}")
    print(f"{target.upper()} - RANDOM FOREST")
    print(f"{'='*55}")
    print("Accuracy :", round(accuracy_score(y_test, pred), 4))
    print("Precision:", round(precision_score(
        y_test, pred, average="weighted", zero_division=0
    ), 4))
    print("Recall   :", round(recall_score(
        y_test, pred, average="weighted", zero_division=0
    ), 4))
    print("F1-score :", round(f1_score(
        y_test, pred, average="weighted", zero_division=0
    ), 4))
    print("\nClassification report:\n",
          classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "classes": model.classes_.tolist()
    }, os.path.join(MODEL_DIR, filename))

    return model


weather_model = train_random_forest(
    "Weather", "weather_rf.pkl"
)

air_quality_model = train_random_forest(
    "Air_Quality", "air_quality_rf.pkl"
)

# ============================================================
# 2. FIVE-MINUTE RAIN WARNING - XGBOOST CLASSIFIER
# ============================================================

X_train = train_df[FEATURES]
y_train = train_df["Rain_Within_5_Min"].astype(int)

X_test = test_df[FEATURES]
y_test = test_df["Rain_Within_5_Min"].astype(int)

rain_model = XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=SEED
)

rain_model.fit(X_train, y_train)
rain_pred = rain_model.predict(X_test)

print(f"\n{'='*55}")
print("FIVE-MINUTE RAIN WARNING - XGBOOST")
print(f"{'='*55}")
print("Accuracy :", round(accuracy_score(y_test, rain_pred), 4))
print("Precision:", round(precision_score(
    y_test, rain_pred, zero_division=0
), 4))
print("Recall   :", round(recall_score(
    y_test, rain_pred, zero_division=0
), 4))
print("F1-score :", round(f1_score(
    y_test, rain_pred, zero_division=0
), 4))
print("\nClassification report:\n",
      classification_report(y_test, rain_pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, rain_pred))

joblib.dump({
    "model": rain_model,
    "features": FEATURES,
    "threshold": 0.5
}, os.path.join(MODEL_DIR, "rain_warning_xgb.pkl"))

# ============================================================
# 3. HYBRID LSTM + XGBOOST RESIDUAL LEARNING
# Predict temperature and humidity at 15, 30 and 60 minutes
# ============================================================

TARGETS = [
    "Temperature_15_Min",
    "Temperature_30_Min",
    "Temperature_60_Min",
    "Humidity_15_Min",
    "Humidity_30_Min",
    "Humidity_60_Min"
]

raw_x = df[FEATURES].astype(float).values
raw_y = df[TARGETS].astype(float).values

# Build sequences using past sensor readings only.
# The target at index i is predicted from readings up to i.
X_seq, y_seq, row_indices = [], [], []

for i in range(SEQUENCE_LENGTH, len(df)):
    X_seq.append(raw_x[i-SEQUENCE_LENGTH:i])
    y_seq.append(raw_y[i])
    row_indices.append(i)

X_seq = np.asarray(X_seq, dtype=np.float32)
y_seq = np.asarray(y_seq, dtype=np.float32)
row_indices = np.asarray(row_indices)

train_mask = row_indices < train_end
cal_mask = (row_indices >= train_end) & (row_indices < cal_end)
test_mask = row_indices >= cal_end

X_train_seq = X_seq[train_mask]
y_train_seq = y_seq[train_mask]

X_cal_seq = X_seq[cal_mask]
y_cal_seq = y_seq[cal_mask]

X_test_seq = X_seq[test_mask]
y_test_seq = y_seq[test_mask]

print(f"\n{'='*55}")
print("HYBRID LSTM-XGBOOST FORECASTING")
print(f"{'='*55}")
print("Training sequences:", len(X_train_seq))
print("Calibration sequences:", len(X_cal_seq))
print("Testing sequences:", len(X_test_seq))

# Scale using training data only
x_scaler = StandardScaler()
x_scaler.fit(X_train_seq.reshape(-1, len(FEATURES)))

def scale_sequences(X):
    return x_scaler.transform(
        X.reshape(-1, len(FEATURES))
    ).reshape(X.shape).astype(np.float32)

X_train_scaled = scale_sequences(X_train_seq)
X_cal_scaled = scale_sequences(X_cal_seq)
X_test_scaled = scale_sequences(X_test_seq)

y_scaler = StandardScaler()
y_scaler.fit(y_train_seq)

y_train_scaled = y_scaler.transform(y_train_seq)

# LSTM forecasting network
lstm = Sequential([
    tf.keras.Input(
        shape=(SEQUENCE_LENGTH, len(FEATURES))
    ),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(32, activation="relu"),
    Dense(len(TARGETS))
])

lstm.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# The final portion of training data is used for validation.
lstm.fit(
    X_train_scaled,
    y_train_scaled,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.15,
    shuffle=False,
    callbacks=[early_stop],
    verbose=1
)

# Forecasts returned in original units
lstm_cal_pred = y_scaler.inverse_transform(
    lstm.predict(X_cal_scaled, verbose=0)
)

lstm_test_pred = y_scaler.inverse_transform(
    lstm.predict(X_test_scaled, verbose=0)
)

# XGBoost residual correction is trained on the separate
# calibration period, not on the final test period.
XGB_FEATURES = FEATURES

cal_features = np.array([
    X_seq[i, -1, :]
    for i in np.where(cal_mask)[0]
])

test_features = np.array([
    X_seq[i, -1, :]
    for i in np.where(test_mask)[0]
])

residual_models = []

for j, target_name in enumerate(TARGETS):

    residual = y_cal_seq[:, j] - lstm_cal_pred[:, j]

    residual_model = XGBRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=SEED
    )

    residual_model.fit(cal_features, residual)

    correction = residual_model.predict(test_features)
    corrected = lstm_test_pred[:, j] + correction
    actual = y_test_seq[:, j]

    mae = mean_absolute_error(actual, corrected)
    rmse = np.sqrt(mean_squared_error(actual, corrected))

    lstm_mae = mean_absolute_error(actual, lstm_test_pred[:, j])
    lstm_rmse = np.sqrt(mean_squared_error(actual, lstm_test_pred[:, j]))

    print(f"\n{target_name}")
    print(f"LSTM MAE: {lstm_mae:.4f}")
    print(f"LSTM RMSE: {lstm_rmse:.4f}")
    print(f"Hybrid MAE: {mae:.4f}")
    print(f"Hybrid RMSE: {rmse:.4f}")

    residual_models.append(residual_model)

# Save forecasting models and preprocessing objects
lstm.save(os.path.join(MODEL_DIR, "environment_lstm.keras"))

joblib.dump({
    "features": FEATURES,
    "targets": TARGETS,
    "sequence_length": SEQUENCE_LENGTH,
    "x_scaler": x_scaler,
    "y_scaler": y_scaler,
    "residual_models": residual_models,
    "residual_features": XGB_FEATURES
}, os.path.join(MODEL_DIR, "hybrid_xgb_residual.pkl"))

print(f"\n{'='*55}")
print("ALL MODELS TRAINED AND SAVED")
print(f"{'='*55}")
print("Saved inside:", MODEL_DIR)
print("- weather_rf.pkl")
print("- air_quality_rf.pkl")
print("- rain_warning_xgb.pkl")
print("- environment_lstm.keras")
print("- hybrid_xgb_residual.pkl")
print("\nTraining completed.")
