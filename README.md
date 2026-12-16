# 🌱 AgriAI — Crop Recommendation & Disease Prediction

A Flask web application for agricultural decision support combining multi-model crop recommendation and crop disease prediction with soil health checks and a disease knowledge base.

## Features
- **Crop Recommendation (`/crop`, `POST /predict`):** Recommends crops from soil nutrients (`N`, `P`, `K`), `temperature`, `humidity`, `ph`, and `rainfall` using discovered `model_*.pkl` classifiers, ranking models via `comparison.json` metrics and returning top-5 matches, soil health feedback, and cultivation guidelines.
- **Disease Prediction (`/disease`, `POST /predict-disease`):** JSON API accepting weather, soil, nutrient, `leaf_wetness`, `wind_speed`, `crop`, and `growth_stage` inputs; computes derived features and returns top-5 predictions, a disease risk score, and cause/symptoms/treatment/prevention details.

## Tech Stack
- **Backend:** Python, Flask, NumPy, scikit-learn (pickle)
- **Frontend:** HTML, CSS, JavaScript

## Project Structure
```text
.
├── app.py                     # Flask app and prediction routes
├── train_model.py             # Crop model training script
├── prepare_disease_data.py    # Disease dataset preparation
├── train_disease_model.py     # Disease model training script
├── requirements.txt           # Python dependencies
├── data/
│   ├── Crop_recommendation.csv
│   └── Crop_Disease_Dataset.csv
├── model/
│   ├── model_*.pkl            # Trained crop classifiers
│   ├── scaler.pkl             # Crop feature scaler
│   ├── encoder.pkl            # Crop label encoder
│   ├── comparison.json        # Model evaluation metrics
│   ├── disease_model.pkl      # Generated locally via train_disease_model.py
│   ├── disease_scaler.pkl
│   ├── disease_label_encoder.pkl
│   ├── crop_encoder.pkl
│   ├── stage_encoder.pkl
│   └── feature_columns.pkl
├── static/                    # CSS & JS assets
└── templates/                 # home.html, index.html, result.html, disease.html
