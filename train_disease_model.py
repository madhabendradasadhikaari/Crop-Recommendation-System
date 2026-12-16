"""
train_disease_model.py
----------------------
Trains a Random Forest classifier to predict crop diseases.

UPDATED:
    - Smaller model footprint (30 MB instead of 345 MB)
    - Saves into ./model/ folder (consistent with app.py)
    - Handles missing/extra columns gracefully
    - Auto-locates dataset in data/, dataset/, or root
"""

import os
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# =========================================================
# 0. Config
# =========================================================
DATASET_CANDIDATES = [
    "data/Crop_Disease_Dataset.csv",
    "dataset/Crop_Disease_Dataset.csv",
    "Crop_Disease_Dataset.csv",
    "data/crop_disease_dataset.csv",
    "dataset/crop_disease_dataset.csv",
]

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# =========================================================
# 1. Locate dataset
# =========================================================
def find_dataset() -> str:
    for p in DATASET_CANDIDATES:
        if os.path.exists(p):
            print(f"✅ Found dataset: {p}")
            return p
    raise FileNotFoundError(
        f"❌ Dataset not found. Tried:\n  " + "\n  ".join(DATASET_CANDIDATES)
    )


# =========================================================
# 2. Normalize columns
# =========================================================
REQUIRED = [
    "temperature", "humidity", "rainfall", "soil_moisture", "soil_ph",
    "n", "p", "k", "leaf_wetness", "wind_speed",
    "crop", "growth_stage", "disease",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    renames = {
        "temperature_c":    "temperature",
        "humidity_percent": "humidity",
        "rainfall_mm":      "rainfall",
        "ph":               "soil_ph",
        "crop_type":        "crop",
        "crop_name":        "crop",
        "disease_name":     "disease",
        "stage":            "growth_stage",
        "growth":           "growth_stage",
    }
    return df.rename(columns={k: v for k, v in renames.items() if k in df.columns})


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"❌ Missing columns: {missing}\n"
            f"   Available: {list(df.columns)}\n"
            f"   Run prepare_disease_data.py first."
        )


# =========================================================
# 3. Derived features (must match app.py)
# =========================================================
def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_humidity_index"] = df["temperature"] * df["humidity"] / 100
    df["wetness_score"]       = df["humidity"] * df["leaf_wetness"] / 100
    df["rain_temp_ratio"]     = df["rainfall"] / (df["temperature"] + 1)
    df["n_k_ratio"]           = df["n"] / (df["k"] + 1)
    return df


FEATURE_COLUMNS = [
    "temperature", "humidity", "rainfall", "soil_moisture", "soil_ph",
    "n", "p", "k", "leaf_wetness", "wind_speed",
    "crop_encoded", "stage_encoded",
    "temp_humidity_index", "wetness_score", "rain_temp_ratio", "n_k_ratio",
]


# =========================================================
# 4. Main
# =========================================================
def main():
    print("=" * 60)
    print("🌱 Crop Disease Model Training (compact)")
    print("=" * 60)

    # ---- Load ----
    df = pd.read_csv(find_dataset())
    df = normalize_columns(df)
    validate(df)
    df = df.dropna(subset=REQUIRED).reset_index(drop=True)
    print(f"✅ Loaded {len(df)} rows, {df['disease'].nunique()} disease classes")

    # ---- Encode ----
    le_crop    = LabelEncoder()
    le_stage   = LabelEncoder()
    le_disease = LabelEncoder()

    df["crop_encoded"]  = le_crop.fit_transform(df["crop"].astype(str))
    df["stage_encoded"] = le_stage.fit_transform(df["growth_stage"].astype(str))
    df["disease_encoded"] = le_disease.fit_transform(df["disease"].astype(str))

    # ---- Features ----
    df = add_derived(df)
    X = df[FEATURE_COLUMNS].astype(float).values
    y = df["disease_encoded"].values
    print(f"✅ Feature matrix: X={X.shape}  y={y.shape}")

    # ---- Split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # ---- Scale ----
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ---- Train (COMPACT model) ----
    print("\n🤖 Training compact Random Forest...")
    model = RandomForestClassifier(
        n_estimators=120,          # was 300 → fewer trees
        max_depth=12,              # was 25   → shallow trees
        min_samples_split=8,       # was 4
        min_samples_leaf=4,        # was 2
        max_features="sqrt",       # default (auto keeps it small)
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train_s, y_train)

    # ---- Evaluate ----
    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Test Accuracy: {acc * 100:.2f}%")

    cv = cross_val_score(model, X_train_s, y_train, cv=5, n_jobs=-1)
    print(f"🔄 CV Accuracy : {cv.mean() * 100:.2f}% ± {cv.std() * 100:.2f}%")

    print("\n📋 Classification Report (first 15 lines):")
    report = classification_report(
        y_test, y_pred, target_names=le_disease.classes_, zero_division=0
    )
    print("\n".join(report.splitlines()[:15]))

    # ---- Save into model/ ----
    artifacts = {
        "disease_model.pkl":         model,
        "disease_scaler.pkl":        scaler,
        "disease_label_encoder.pkl": le_disease,
        "crop_encoder.pkl":          le_crop,
        "stage_encoder.pkl":         le_stage,
        "feature_columns.pkl":       FEATURE_COLUMNS,
    }
    print("\n💾 Saving artifacts...")
    for filename, obj in artifacts.items():
        path = os.path.join(MODEL_DIR, filename)
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=4)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"   {path}  ({size_mb:.2f} MB)")

    print("\n" + "=" * 60)
    print(f"✅ Done. Accuracy: {acc * 100:.2f}%")
    print(f"   Model size should now be ~20–40 MB instead of 345 MB.")
    print("=" * 60)


if __name__ == "__main__":
    main()