# 🌊 AquaGrid — Urban Flood Intelligence Platform

**Challenge 3: Flood Water Recharge Integration | Bengaluru**

> Bengaluru drowns in July. It thirsts in March.  
> AquaGrid converts flood risk into groundwater recharge — intelligently.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (auto-runs on first dashboard launch too)
python model.py

# 3. Launch dashboard
streamlit run app.py
```

---

## 📁 Project Structure

```
aquagrid_ml/
├── model.py                    # ML engine: training + inference
├── app.py                      # Streamlit dashboard
├── bangalore_flood_data.csv    # Bengaluru sensor dataset (3,000 records)
├── flood_model.joblib          # Trained Random Forest model
├── scaler.joblib               # StandardScaler artefact
├── feature_cols.joblib         # Feature column list
├── requirements.txt
└── README.md
```

---

## 🤖 Machine Learning Pipeline

| Stage | Method | Detail |
|-------|--------|--------|
| Label Engineering | Domain-informed thresholds | Rainfall + River Level vs Drainage capacity |
| Feature Engineering | 9 derived features | Hydro-interactions, spatial, infrastructure |
| Model Selection | 3-model comparison | Random Forest, XGBoost, Gradient Boosting |
| Validation | 5-fold Stratified CV | Prevents leakage |
| Champion | Random Forest | **99.8% Accuracy · 1.00 AUC** |

### Feature Engineering
- `rain_river_index` — Rainfall × River Level interaction
- `drainage_stress` — River Level / Drainage Capacity ratio
- `urban_load` — Population Density × Urbanization Level
- `drain_quality_pressure` — Composite infrastructure stress
- `climate_stress` — Rainfall × Humidity / Pressure gradient
- `dist_city_centre` — Spatial distance from Bengaluru CBD
- And more...

---

## 📊 Dashboard Features

| Tab | Contents |
|-----|----------|
| 📊 EDA | Feature distributions, correlation matrix, scatter plots |
| 🤖 Model | Confusion matrix, feature importance, probability dist. |
| 🗺️ Geospatial | Interactive flood risk hotspot map (Mapbox) |
| 💧 Simulator | AquaGrid intervention impact simulator |

### Live Prediction
Use the sidebar sliders to input real-time sensor readings and get instant flood risk prediction with probability score and AquaGrid action protocol.

---

## 👥 Team

Mohammed Shihaam · Nafia Vaseem · Muskan Jangra · Tanushree K  
*AquaGrid — Smart Decentralized Flood Management System*
