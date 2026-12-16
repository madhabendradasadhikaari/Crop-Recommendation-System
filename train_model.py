# =========================================================
# train_model.py
# Trains 3 crop recommendation models and saves:
#   model/comparison.json
#   model/scaler.pkl
#   model/encoder.pkl
#   model/model_1_*.pkl
#   model/model_2_*.pkl
#   model/model_3_*.pkl
# =========================================================

import os
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# Try to import XGBoost (optional)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("⚠️  XGBoost not installed — falling back to GradientBoosting.")
    from sklearn.ensemble import GradientBoostingClassifier


# =========================================================
# 0. Locate the dataset (auto-fallback)
# =========================================================
CANDIDATE_PATHS = [
    "dataset/Crop_recommendation.csv",
    "data/Crop_recommendation.csv",
    "Crop_recommendation.csv",
    "dataset/crop_recommendation.csv",
    "data/crop_recommendation.csv",
    "crop_recommendation.csv",
    "../dataset/Crop_recommendation.csv",
    "../data/Crop_recommendation.csv",
]


def find_dataset() -> str:
    for p in CANDIDATE_PATHS:
        if os.path.exists(p):
            print(f"✅ Found dataset: {p}")
            return p
    raise FileNotFoundError(
        "❌ Could not find Crop_recommendation.csv.\n"
        f"   Tried: {CANDIDATE_PATHS}\n"
        "   Place the CSV in dataset/, data/, or project root."
    )


# =========================================================
# 1. Output directory
# =========================================================
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


# =========================================================
# 2. Main pipeline
# =========================================================
def main():
    print("=" * 60)
    print("🌱 Crop Recommendation — Model Training")
    print("=" * 60)

    # ---------- Load ----------
    df = pd.read_csv(find_dataset())
    print(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   Columns: {list(df.columns)}")

    # ---------- Validate ----------
    required = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"❌ Missing columns: {missing}\n"
            f"   Expected: {required}\n"
            f"   Found: {list(df.columns)}"
        )

    # ---------- Features / target ----------
    FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    X = df[FEATURES].astype(float).values
    y = df['label'].astype(str).values

    # ---------- Encode labels ----------
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    print(f"✅ Classes: {len(le.classes_)} → {list(le.classes_)}")

    # ---------- Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    print(f"✅ Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

    # ---------- Scale ----------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ---------- Define 3 models ----------
    models = {
        "model_1_RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    if HAS_XGB:
        models["model_2_XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
    else:
        models["model_2_GradientBoosting"] = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            random_state=42,
        )

    models["model_3_DecisionTree"] = DecisionTreeClassifier(
        max_depth=20,
        min_samples_split=5,
        random_state=42,
    )

    # ---------- Train + evaluate ----------
    comparison = {}
    for name, model in models.items():
        print(f"\n🤖 Training {name}...")
        model.fit(X_train_s, y_train)

        y_pred = model.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        # Cross-validation
        cv = cross_val_score(model, X_train_s, y_train, cv=5, scoring="accuracy", n_jobs=-1)

        comparison[name] = {
            "accuracy":  float(acc),
            "precision": float(prec),
            "recall":    float(rec),
            "f1":        float(f1),
            "cv_mean":   float(cv.mean()),
            "cv_std":    float(cv.std()),
        }

        print(f"   Accuracy : {acc * 100:.2f}%")
        print(f"   Precision: {prec * 100:.2f}%")
        print(f"   Recall   : {rec * 100:.2f}%")
        print(f"   F1 Score : {f1 * 100:.2f}%")
        print(f"   CV       : {cv.mean() * 100:.2f}% ± {cv.std() * 100:.2f}%")

        # Save model
        model_path = os.path.join(MODEL_DIR, f"{name}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"💾 Saved: {model_path}")

    # ---------- Save scaler + encoder ----------
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print(f"💾 Saved: {os.path.join(MODEL_DIR, 'scaler.pkl')}")

    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    print(f"💾 Saved: {os.path.join(MODEL_DIR, 'encoder.pkl')}")

    # ---------- Save comparison.json ----------
    with open(os.path.join(MODEL_DIR, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"💾 Saved: {os.path.join(MODEL_DIR, 'comparison.json')}")

    # ---------- Summary ----------
    best_name = max(comparison, key=lambda k: comparison[k]["accuracy"])
    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print(f"   Best model : {best_name}")
    print(f"   Accuracy   : {comparison[best_name]['accuracy'] * 100:.2f}%")
    print(f"   Files in   : {MODEL_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()