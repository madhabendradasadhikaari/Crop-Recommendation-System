# 🌱 AgriAI — Crop Recommendation & Disease Prediction System

An AI-powered Flask web application for smarter farming decisions. AgriAI combines two machine-learning models:

1. **Crop Recommendation** — recommends the best crop to grow from soil nutrients (N, P, K) and climate conditions (temperature, humidity, pH, rainfall).
2. **Crop Disease Prediction** — estimates disease risk from environmental and field conditions (no leaf images required) and returns likely diseases with treatment and prevention guidance.

---

## ✨ Features

### 🌾 Crop Recommendation
- Predicts the best crop out of **22 crops** using multiple trained models
- Shows **top-5 recommendations** with confidence scores
- Displays a side-by-side **model comparison** (accuracy, precision, recall, F1)
- Gives a plain-language verdict based on confidence level
- **Soil health diagnostics** for Nitrogen, Phosphorus, Potassium, and pH (low / optimal / high with corrective advice)
- Cultivation guidelines covering season, water need, soil, fertilizer, spacing, pests, and harvest

### 🦠 Crop Disease Prediction
- Classifies **56 disease classes** across 22 crops from field and weather data
- Returns the most likely disease, confidence score, and a **risk score** (0–100, derived from the "healthy" class probability)
- Top-5 differential predictions with confidence
- Built-in knowledge base with **cause, symptoms, treatment, and prevention** for each disease
- Case-insensitive input handling and fuzzy disease-name matching

### 🎨 Interface
- Clean, responsive UI with a landing page and dedicated forms for each tool
- Result page with confidence gauge, alternative crops chart, interactive map (Leaflet), and model breakdown
- Static assets served by Flask — no build step required

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Web framework | Flask 3 |
| ML / preprocessing | scikit-learn (Random Forest, Decision Tree, XGBoost), StandardScaler, LabelEncoder |
| Data handling | pandas, numpy, joblib, pickle |
| Frontend | HTML, CSS, vanilla JavaScript |
| Production server | gunicorn |

---

## 📁 Project Structure

```
crop-recommendation-system/
├── app.py                     # Flask app: routes, model loading, disease knowledge base
├── train_model.py             # Trains crop recommendation models → model/
├── prepare_disease_data.py    # Cleans/enriches raw disease dataset in place
├── train_disease_model.py     # Trains compact Random Forest disease model → model/
├── requirements.txt
├── data/
│   ├── Crop_recommendation.csv      # 2,200 rows · 7 features · 22 crops
│   └── Crop_Disease_Dataset.csv     # 5,500 rows · 13 columns · 56 diseases
├── model/                     # Trained artifacts (loaded by app.py)
│   ├── scaler.pkl                   # Crop feature scaler
│   ├── encoder.pkl                  # Crop label encoder
│   ├── model_1_RandomForest.pkl
│   ├── model_2_XGBoost.pkl
│   ├── model_3_DecisionTree.pkl
│   ├── comparison.json              # Metrics for every crop model
│   ├── disease_model.pkl            # Disease classifier
│   ├── disease_scaler.pkl
│   ├── disease_label_encoder.pkl
│   ├── crop_encoder.pkl
│   ├── stage_encoder.pkl
│   └── feature_columns.pkl
├── templates/
│   ├── home.html              # Landing page
│   ├── index.html             # Crop recommendation input form
│   ├── result.html            # Crop recommendation results
│   └── disease.html           # Disease prediction input form
└── static/
    ├── home.css, style.css, disease.css
    ├── script.js
    └── disease.js
```

> `app.py` looks for artifacts in `model/` first, then the project root.
> Legacy copies of some `.pkl` files exist in the root and are ignored when `model/` has the file.

---

## 🚀 Getting Started

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd crop-recommendation-system
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `XGBoost` is optional. If you install `xgboost`, `train_model.py` uses it as `model_2`; otherwise it falls back to scikit-learn's `GradientBoostingClassifier`.

### 4. Run the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

You should see startup logs confirming the models loaded:

```
✅ Loaded: model/scaler.pkl
✅ Loaded 3 crop model(s): ['model_1_RandomForest', 'model_2_XGBoost', 'model_3_DecisionTree']
✅ Disease prediction enabled.
```

### Production-style run

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

---

## 🧠 Retraining the Models

Pre-trained artifacts are already included in `model/`. To rebuild them from scratch:

### Crop recommendation models

```bash
python train_model.py
```

- Reads `data/Crop_recommendation.csv`
- Splits 80/20 stratified (`random_state=42`), scales features with `StandardScaler`
- Trains Random Forest, XGBoost (or Gradient Boosting fallback), and Decision Tree
- Writes each model, `scaler.pkl`, `encoder.pkl`, and `comparison.json` into `model/`

### Disease prediction model

```bash
python prepare_disease_data.py   # only needed for raw datasets; overwrites CSV in place
python train_disease_model.py
```

`prepare_disease_data.py` normalizes column names, derives `growth_stage` from symptom text, and fills in missing field features (`soil_moisture`, `leaf_wetness`, `wind_speed`, `n`, `p`, `k`) using heuristic/synthetic values. The bundled `data/Crop_Disease_Dataset.csv` already has this schema, so you can run `train_disease_model.py` directly.

`train_disease_model.py`:
- Trains a compact `RandomForestClassifier` (120 trees, max depth 12, balanced class weights)
- Adds 4 engineered features: `temp_humidity_index`, `wetness_score`, `rain_temp_ratio`, `n_k_ratio`
- Saves the model and all encoders/scalers/feature columns to `model/`

---

## 📊 Model Performance

### Crop Recommendation (`model/comparison.json`)

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **99.55%** | 99.57% | 99.55% | 99.55% | 98.92% ± 0.77% |
| Random Forest | 99.32% | 99.35% | 99.32% | 99.32% | 99.38% ± 0.49% |
| Decision Tree | 97.95% | 98.06% | 97.95% | 97.94% | 98.52% ± 0.77% |

At prediction time, `app.py` runs **all** crop models and ranks them by accuracy to select the primary recommendation.

### Disease Prediction

| Model | Features | Classes | Training data |
|---|---|---|---:|
| Random Forest | 16 (12 raw + 4 derived) | 56 diseases | 5,500 rows × 22 crops |

Exact accuracy is printed by `train_disease_model.py` when you retrain. Note that several disease input features in the bundled dataset are **synthetically derived** (see `prepare_disease_data.py`), so real-world accuracy will depend on how closely your field data matches the training distribution.

---

## 🔌 API Reference

### `GET /` — Landing page
### `GET /crop` — Crop recommendation form
### `GET /disease` — Disease prediction form

### `POST /predict` — Crop recommendation (form-encoded)

| Field | Type | Description |
|---|---|---|
| `N` | float | Nitrogen content (kg/ha) |
| `P` | float | Phosphorus content (kg/ha) |
| `K` | float | Potassium content (kg/ha) |
| `temperature` | float | Temperature (°C) |
| `humidity` | float | Relative humidity (%) |
| `ph` | float | Soil pH |
| `rainfall` | float | Rainfall (mm) |

Returns the rendered `result.html` page.

### `POST /predict-disease` — Disease prediction (JSON)

**Required fields** (case-insensitive keys accepted):

| Field | Type | Description |
|---|---|---|
| `temperature` | float | Temperature (°C) |
| `humidity` | float | Relative humidity (%) |
| `rainfall` | float | Rainfall (mm) |
| `soil_moisture` | float | Soil moisture (%) |
| `soil_ph` | float | Soil pH |
| `N`, `P`, `K` | float | Soil nutrients (kg/ha) |
| `leaf_wetness` | float | Leaf wetness (hours/day) |
| `wind_speed` | float | Wind speed (km/h) |
| `crop` | string | One of the 22 supported crops (lowercase, e.g. `rice`) |
| `growth_stage` | string | `seedling`, `vegetative`, `flowering`, `fruiting`, `maturity` |

**Example request**

```bash
curl -X POST http://127.0.0.1:5000/predict-disease \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 24.9,
    "humidity": 66.8,
    "rainfall": 34.0,
    "soil_moisture": 54.8,
    "soil_ph": 8.2,
    "N": 31.4, "P": 75.9, "K": 17.1,
    "leaf_wetness": 4.3,
    "wind_speed": 14.5,
    "crop": "pigeonpeas",
    "growth_stage": "fruiting"
  }'
```

**Example response** (illustrative values; `top_predictions` is shortened to one entry — the real response returns the top 5)

```json
{
  "status": "success",
  "prediction": {
    "disease": "sterility_mosaic_disease",
    "confidence": 98.42,
    "risk_score": 100.0,
    "info": {
      "cause": "Pigeonpea sterility mosaic virus (PPSMV), mite-transmitted.",
      "symptoms": "Yellow-green mosaic, sterility, excessive branching.",
      "treatment": "Control mite with Dicofol 18.5 EC @ 2.5 mL/L; no direct cure.",
      "prevention": "Resistant varieties, roguing, timely sowing."
    }
  },
  "top_predictions": [
    { "disease": "sterility_mosaic_disease", "confidence": 98.42 }
  ]
}
```

Returns `503` if the disease model artifacts are missing, `400` for missing/invalid fields, and `500` for unexpected errors.

---

## 📚 Datasets

### `data/Crop_recommendation.csv`
- **2,200 rows**, 22 crop classes (100 samples each)
- Columns: `N, P, K, temperature, humidity, ph, rainfall, label`

### `data/Crop_Disease_Dataset.csv`
- **5,500 rows**, 56 disease labels across 22 crops
- Columns: `temperature, humidity, rainfall, soil_moisture, soil_ph, n, p, k, leaf_wetness, wind_speed, crop, growth_stage, disease`
- Growth stages: `seedling`, `vegetative`, `flowering`, `fruiting`, `maturity`

---

## ⚠️ Notes & Limitations

- **Educational / advisory tool only.** Recommendations and disease guidance do not replace a soil test or a licensed agronomist / agricultural extension officer.
- **Chemical dosages** in the disease knowledge base are for reference; always follow local regulations and product labels.
- The model artifacts are pickled with `scikit-learn 1.4.0`. Loading them with a different version may produce warnings or errors — retrain if you change versions.
- `prepare_disease_data.py` writes synthetic values for several features and overwrites the CSV in place; back up the original if you plan to rerun it.
- The app runs with `debug=True` by default in `app.py` — disable it for public deployments.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-change`)
3. Commit your changes (`git commit -m "Add my change"`)
4. Push the branch and open a pull request
