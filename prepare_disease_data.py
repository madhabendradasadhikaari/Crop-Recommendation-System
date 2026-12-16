"""
prepare_disease_data.py
-----------------------
Converts the raw Crop_Disease_Dataset.csv into the schema
expected by train_disease_model.py.

Adds realistic synthetic values for missing columns:
    soil_moisture, N, P, K, leaf_wetness, wind_speed, growth_stage
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

INPUT = "data/Crop_Disease_Dataset.csv"
OUTPUT = "data/Crop_Disease_Dataset.csv"   # overwrite in place


def main():
    print("=" * 60)
    print("🧪 Preparing disease dataset")
    print("=" * 60)

    if not os.path.exists(INPUT):
        raise FileNotFoundError(f"❌ Not found: {INPUT}")

    df = pd.read_csv(INPUT)
    print(f"✅ Loaded: {INPUT}  ({len(df)} rows)")
    print(f"   Columns: {list(df.columns)}")

    # ---------- 1. Normalize column names ----------
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={
        "temperature_c":    "temperature",
        "humidity_percent": "humidity",
        "rainfall_mm":      "rainfall",
        "disease_name":     "disease",
    })

    # Ensure required basic columns
    required_basic = ["temperature", "humidity", "rainfall", "soil_ph",
                      "crop", "disease"]
    missing_basic = [c for c in required_basic if c not in df.columns]
    if missing_basic:
        raise ValueError(f"❌ Missing basic columns: {missing_basic}")

    # ---------- 2. Clean strings ----------
    df["crop"]    = df["crop"].astype(str).str.strip().str.lower().str.replace(" ", "_")
    df["disease"] = df["disease"].astype(str).str.strip().str.lower() \
                    .str.replace(" ", "_").str.replace("-", "_")

    # ---------- 3. Derive growth_stage ----------
    # Strategy: use symptoms text to infer, else random
    if "growth_stage" not in df.columns:
        STAGES = ["seedling", "vegetative", "flowering", "fruiting", "maturity"]

        def infer_stage(row):
            text = str(row.get("symptoms", "")).lower()
            if "seedling" in text or "nursery" in text:
                return "seedling"
            if "flower" in text or "blossom" in text:
                return "flowering"
            if "fruit" in text or "pod" in text:
                return "fruiting"
            if "matur" in text or "harvest" in text:
                return "maturity"
            return np.random.choice(STAGES)

        df["growth_stage"] = df.apply(infer_stage, axis=1)
        print("✅ Added 'growth_stage'")

    # ---------- 4. Add soil_moisture (correlated with humidity + rainfall) ----------
    if "soil_moisture" not in df.columns:
        n = len(df)
        df["soil_moisture"] = (
            df["humidity"] * 0.85
            + df["rainfall"] * 0.05
            + np.random.normal(0, 5, n)
        ).clip(10, 95).round(2)
        print("✅ Added 'soil_moisture'")

    # ---------- 5. Add leaf_wetness (from humidity + rainfall) ----------
    if "leaf_wetness" not in df.columns:
        n = len(df)
        df["leaf_wetness"] = (
            (df["humidity"] - 50) / 4
            + df["rainfall"] / 50
            + np.random.normal(0, 1, n)
        ).clip(0, 24).round(2)
        print("✅ Added 'leaf_wetness'")

    # ---------- 6. Add wind_speed ----------
    if "wind_speed" not in df.columns:
        n = len(df)
        df["wind_speed"] = np.random.gamma(2, 2, n).clip(0, 20).round(2)
        print("✅ Added 'wind_speed'")

    # ---------- 7. Add NPK (crop-specific realistic ranges) ----------
    CROP_NPK = {
        #       N     P     K
        "rice":        (90, 45, 40),
        "maize":       (80, 45, 20),
        "chickpea":    (40, 65, 80),
        "kidneybeans": (25, 65, 20),
        "pigeonpeas":  (25, 65, 20),
        "mothbeans":   (20, 50, 20),
        "mungbean":    (20, 50, 20),
        "blackgram":   (40, 60, 20),
        "lentil":      (20, 65, 20),
        "pomegranate": (20, 20, 40),
        "banana":      (100, 80, 50),
        "mango":       (20, 25, 30),
        "grapes":      (20, 130, 200),
        "watermelon":  (100, 20, 50),
        "muskmelon":   (100, 20, 50),
        "apple":       (20, 130, 200),
        "orange":      (20, 15, 10),
        "papaya":      (50, 60, 50),
        "coconut":     (20, 15, 30),
        "cotton":      (120, 45, 20),
        "jute":        (80, 45, 40),
        "coffee":      (100, 30, 30),
    }
    DEFAULT_NPK = (60, 50, 40)

    if "n" not in df.columns or "N" not in df.columns:
        n_rows = len(df)
        base = df["crop"].map(lambda c: CROP_NPK.get(c, DEFAULT_NPK))
        N = np.array([b[0] for b in base], dtype=float) + np.random.normal(0, 6, n_rows)
        P = np.array([b[1] for b in base], dtype=float) + np.random.normal(0, 6, n_rows)
        K = np.array([b[2] for b in base], dtype=float) + np.random.normal(0, 6, n_rows)

        df["n"] = np.clip(N, 0, 200).round(2)
        df["p"] = np.clip(P, 0, 200).round(2)
        df["k"] = np.clip(K, 0, 250).round(2)
        print("✅ Added 'n', 'p', 'k'")

    # ---------- 8. Optional: keep only relevant columns ----------
    FINAL_COLS = [
        "temperature", "humidity", "rainfall", "soil_moisture", "soil_ph",
        "n", "p", "k", "leaf_wetness", "wind_speed",
        "crop", "growth_stage", "disease",
    ]
    df_out = df[FINAL_COLS].copy()

    # ---------- 9. Save ----------
    df_out.to_csv(OUTPUT, index=False)
    print(f"\n💾 Saved: {OUTPUT}")
    print(f"   Rows: {len(df_out)}")
    print(f"   Columns: {list(df_out.columns)}")
    print("\n📊 Sample:")
    print(df_out.head().to_string())
    print("\n📊 Disease distribution (top 10):")
    print(df_out["disease"].value_counts().head(10).to_string())
    print("\n✅ Done. Now run: python train_disease_model.py")


if __name__ == "__main__":
    main()