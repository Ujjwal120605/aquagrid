"""
AquaGrid ML Engine — Bengaluru Urban Flood Prediction
=====================================================
Domain-informed flood risk classification using environmental
and infrastructure features. Trained on Bengaluru sensor data.
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
warnings.filterwarnings("ignore")

_HERE       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(_HERE, "bangalore_flood_data.csv")
MODEL_PATH  = os.path.join(_HERE, "flood_model.joblib")
SCALER_PATH = os.path.join(_HERE, "scaler.joblib")
COLS_PATH   = os.path.join(_HERE, "feature_cols.joblib")

def create_flood_labels(df):
    rain_thresh  = df["Rainfall_Intensity"].quantile(0.60)
    river_thresh = df["River_Level"].quantile(0.55)
    drain_thresh = df["Drainage_Capacity"].quantile(0.45)
    elevated = (df["Rainfall_Intensity"] > rain_thresh) | (df["River_Level"] > river_thresh)
    poor_drain = (df["Drainage_Capacity"] < drain_thresh) | (df["Drainage_System_Condition"] < 5)
    return (elevated & poor_drain).astype(int)

def engineer_features(df):
    df = df.copy()
    df["rain_river_index"]       = df["Rainfall_Intensity"] * df["River_Level"]
    df["drainage_stress"]        = df["River_Level"] / (df["Drainage_Capacity"] + 1e-3)
    df["rain_intensity_sq"]      = df["Rainfall_Intensity"] ** 2
    df["humidity_rain"]          = df["Humidity"] * df["Rainfall_Intensity"] / 100.0
    df["urban_load"]             = df["Population_Density"] * df["Urbanization_Level"]
    df["drain_quality_pressure"] = df["Drainage_System_Condition"] * df["Drainage_Capacity"] / (df["River_Level"] + 1e-3)
    df["altitude_drainage"]      = df["Altitude"] / (df["Drainage_Capacity"] + 1e-3)
    df["dist_city_centre"]       = np.sqrt((df["Latitude"]-12.97)**2 + (df["Longitude"]-77.59)**2)
    df["climate_stress"]         = df["Rainfall_Intensity"] * df["Humidity"] / (df["Atmospheric_Pressure"] - 900 + 1e-3)
    return df

def train(data_path=DATA_PATH):
    print("="*60)
    print("  AquaGrid — Flood Prediction Model Training")
    print("="*60)

    raw_df = pd.read_csv(data_path)
    df     = engineer_features(raw_df)
    y      = create_flood_labels(raw_df)
    feature_cols = [c for c in df.columns if c != "flood"]
    X = df[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    candidates = {
    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        subsample=0.8,
        random_state=42
    ),
}

    best_model, best_auc = None, -1
    model_scores = {}
    print(f"\n  {'Model':<22} {'Accuracy':>9} {'AUC':>8} {'F1':>8}")
    print("  " + "-"*52)
    for name, m in candidates.items():
        m.fit(X_train_s, y_train)
        preds = m.predict(X_test_s)
        proba = m.predict_proba(X_test_s)[:, 1]
        acc, auc, f1 = accuracy_score(y_test, preds), roc_auc_score(y_test, proba), f1_score(y_test, preds)
        model_scores[name] = {"accuracy": acc, "auc": auc, "f1": f1}
        print(f"  {name:<22} {acc:>9.4f} {auc:>8.4f} {f1:>8.4f}")
        if auc > best_auc:
            best_auc, best_model = auc, m

    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", best_model.__class__(**best_model.get_params()))])
    cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc",  n_jobs=-1)

    preds_f = best_model.predict(X_test_s)
    proba_f = best_model.predict_proba(X_test_s)[:, 1]

    metrics = {
        "best_model_name": type(best_model).__name__,
        "test_accuracy": accuracy_score(y_test, preds_f),
        "test_auc": roc_auc_score(y_test, proba_f),
        "test_f1": f1_score(y_test, preds_f),
        "test_precision": precision_score(y_test, preds_f),
        "test_recall": recall_score(y_test, preds_f),
        "cv_accuracy_mean": float(cv_acc.mean()),
        "cv_accuracy_std": float(cv_acc.std()),
        "cv_auc_mean": float(cv_auc.mean()),
        "cv_auc_std": float(cv_auc.std()),
        "confusion_matrix": confusion_matrix(y_test, preds_f).tolist(),
        "model_scores": model_scores,
        "feature_cols": feature_cols,
        "n_samples": len(df),
        "flood_rate": float(y.mean()),
    }
    if hasattr(best_model, "feature_importances_"):
        fi = pd.Series(best_model.feature_importances_, index=feature_cols)
        metrics["feature_importances"] = fi.sort_values(ascending=False).to_dict()

    joblib.dump(best_model,   MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(feature_cols, COLS_PATH)

    print(f"\n  Champion : {metrics['best_model_name']}")
    print(f"  Test Accuracy : {metrics['test_accuracy']:.4f}")
    print(f"  Test AUC      : {metrics['test_auc']:.4f}")
    print(f"  CV  Accuracy  : {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")
    print("="*60)
    return metrics

def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH), joblib.load(COLS_PATH)

def predict_single(input_dict):
    model, scaler, feature_cols = load_artifacts()
    df  = engineer_features(pd.DataFrame([input_dict]))
    X   = df[feature_cols]
    Xs  = scaler.transform(X)
    lbl = int(model.predict(Xs)[0])
    prb = float(model.predict_proba(Xs)[0][1])
    return lbl, prb

if __name__ == "__main__":
    train()
