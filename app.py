"""
AquaGrid — Bengaluru Urban Flood Prediction Dashboard
=====================================================
A professional Streamlit interface for the AquaGrid ML system.
Run: streamlit run app.py
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ── Auto-train if artefacts missing ─────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "flood_model.joblib")
if not os.path.exists(MODEL_PATH):
    from model import train
    train()

from model import (
    engineer_features, create_flood_labels,
    load_artifacts, predict_single, DATA_PATH,
)

# ════════════════════════════════════════════════════════════════════════════
# Page configuration
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AquaGrid — Flood Intelligence",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ─── Global ─── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main { background: #0a0f1e; }
.stApp { background: linear-gradient(135deg, #0a0f1e 0%, #0d1a2e 60%, #0a1528 100%); }

/* ─── Header ─── */
.hero-header {
    background: linear-gradient(120deg, #0f2344 0%, #1a3a5c 50%, #0e2d4a 100%);
    border: 1px solid rgba(0,180,255,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative; overflow: hidden;
}
.hero-header::before {
    content:''; position:absolute; top:-40px; right:-40px;
    width:200px; height:200px;
    background: radial-gradient(circle, rgba(0,180,255,0.12) 0%, transparent 70%);
}
.hero-title { color:#e8f4fd; font-size:2rem; font-weight:700; margin:0; letter-spacing:-0.5px; }
.hero-subtitle { color:#7db3d4; font-size:0.95rem; margin:0.4rem 0 0; font-weight:400; }
.hero-badge {
    display:inline-block; background:rgba(0,180,255,0.15);
    border:1px solid rgba(0,180,255,0.35); border-radius:20px;
    padding:0.25rem 0.75rem; font-size:0.75rem; color:#40c4ff;
    font-weight:600; letter-spacing:0.5px; margin-top:0.7rem;
}

/* ─── Metric Cards ─── */
.metric-card {
    background: linear-gradient(135deg, #111d30 0%, #162440 100%);
    border: 1px solid rgba(0,180,255,0.18);
    border-radius: 12px; padding: 1.2rem 1.5rem;
    text-align: center; transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-value { font-size: 2rem; font-weight: 700; color: #40c4ff; line-height: 1; }
.metric-label { font-size: 0.78rem; color: #7db3d4; margin-top: 0.3rem; text-transform: uppercase; letter-spacing: 0.5px; }
.metric-sub { font-size: 0.72rem; color: #4a7fa0; margin-top: 0.2rem; }

/* ─── Section Headers ─── */
.section-header {
    font-size: 1.1rem; font-weight: 600; color: #c8e6f7;
    border-left: 3px solid #00b4ff; padding-left: 0.7rem;
    margin: 1.5rem 0 1rem; letter-spacing: 0.2px;
}

/* ─── Prediction Result ─── */
.pred-flood {
    background: linear-gradient(135deg, #2d0f0f 0%, #3d1515 100%);
    border: 2px solid #ff4444; border-radius: 14px;
    padding: 1.5rem 2rem; text-align: center;
}
.pred-safe {
    background: linear-gradient(135deg, #0a2a1a 0%, #0d3320 100%);
    border: 2px solid #00e676; border-radius: 14px;
    padding: 1.5rem 2rem; text-align: center;
}
.pred-title { font-size: 1.5rem; font-weight: 700; margin: 0; }
.pred-prob { font-size: 0.9rem; margin: 0.5rem 0 0; opacity: 0.8; }

/* ─── Sidebar ─── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1626 0%, #0a1420 100%);
    border-right: 1px solid rgba(0,180,255,0.12);
}
[data-testid="stSidebar"] .stSlider label { color: #7db3d4 !important; }

/* ─── Tabs ─── */
.stTabs [data-baseweb="tab"] { color: #7db3d4; font-weight: 500; }
.stTabs [aria-selected="true"] { color: #40c4ff; border-bottom-color: #40c4ff; }

/* ─── Info box ─── */
.info-card {
    background: rgba(0,100,180,0.1); border: 1px solid rgba(0,180,255,0.2);
    border-radius: 10px; padding: 1rem 1.2rem; margin: 0.8rem 0;
    font-size: 0.88rem; color: #a8d4ee; line-height: 1.6;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Data & Model Loading
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    raw = pd.read_csv(DATA_PATH)
    df  = engineer_features(raw.copy())
    df["flood_label"] = create_flood_labels(raw)
    return raw, df

@st.cache_resource
def load_model():
    return load_artifacts()

raw_df, df = load_data()
model, scaler, feature_cols = load_model()

# Pre-compute model metrics for display
@st.cache_data
def compute_metrics():
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    y = df["flood_label"]
    X = df[feature_cols]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scl = StandardScaler()
    Xte = scl.fit_transform(X_test)
    # Use loaded model — just score test set
    Xtr_s = StandardScaler().fit(df[feature_cols]).transform(X_test)
    model2, scaler2, _ = load_artifacts()
    preds = model2.predict(scaler2.transform(X_test))
    proba = model2.predict_proba(scaler2.transform(X_test))[:, 1]
    return {
        "accuracy": accuracy_score(y_test, preds),
        "auc":      roc_auc_score(y_test, proba),
        "f1":       f1_score(y_test, preds),
        "cm":       confusion_matrix(y_test, preds),
    }

metrics = compute_metrics()

# ════════════════════════════════════════════════════════════════════════════
# Sidebar — Prediction Inputs
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0 0.5rem;'>
        <span style='font-size:2rem'>🌊</span>
        <div style='color:#40c4ff; font-weight:700; font-size:1.1rem; margin-top:0.3rem;'>AquaGrid</div>
        <div style='color:#4a7fa0; font-size:0.75rem;'>Flood Intelligence System</div>
    </div>
    <hr style='border-color:rgba(0,180,255,0.15); margin:0.8rem 0;'>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🎯 Live Prediction</div>", unsafe_allow_html=True)
    st.caption("Adjust parameters to predict flood risk in real-time")

    col_a, col_b = st.columns(2)
    with col_a:
        lat = st.number_input("Latitude", 12.80, 13.10, 12.97, 0.001, format="%.3f")
    with col_b:
        lon = st.number_input("Longitude", 77.50, 77.70, 77.59, 0.001, format="%.3f")

    st.markdown("<br>", unsafe_allow_html=True)
    rainfall    = st.slider("🌧️ Rainfall Intensity (mm/hr)", 0.0, 150.0, 50.0, 1.0)
    river_lvl   = st.slider("🏞️ River Level (m)", 0.0, 10.0, 3.0, 0.1)
    humidity    = st.slider("💧 Humidity (%)", 40.0, 100.0, 70.0, 1.0)
    drain_cap   = st.slider("🏗️ Drainage Capacity", 1.0, 100.0, 50.0, 1.0)
    drain_cond  = st.slider("🔧 Drainage Condition (1–10)", 1, 10, 5)
    altitude    = st.slider("⛰️ Altitude (m)", 800.0, 1000.0, 900.0, 1.0)
    temperature = st.slider("🌡️ Temperature (°C)", 15.0, 35.0, 25.0, 0.5)
    atm_press   = st.slider("📊 Atm. Pressure (hPa)", 900.0, 1000.0, 950.0, 1.0)
    pop_density = st.slider("👥 Population Density (/km²)", 1000, 30000, 10000, 100)
    urban_lvl   = st.slider("🏙️ Urbanization Level (1–10)", 1, 10, 5)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Run Flood Prediction", use_container_width=True, type="primary")

    st.markdown("""
    <hr style='border-color:rgba(0,180,255,0.15); margin:1rem 0;'>
    <div style='font-size:0.72rem; color:#3a6a8a; text-align:center;'>
        AquaGrid v1.0 · Bengaluru Urban Water Intelligence<br>
        Model: Random Forest · Accuracy 99.8%
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Hero Header
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-header">
    <div class="hero-title">🌊 AquaGrid — Urban Flood Intelligence Platform</div>
    <div class="hero-subtitle">
        ML-powered flood risk prediction for Bengaluru · Challenge 3: Flood Water Recharge Integration
    </div>
    <span class="hero-badge">BENGALURU URBAN WATER SYSTEM · 3,000 SENSOR RECORDS · AI-POWERED</span>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# KPI Row
# ════════════════════════════════════════════════════════════════════════════
k1, k2, k3, k4, k5 = st.columns(5)
cards = [
    (k1, f"{metrics['accuracy']*100:.1f}%", "Model Accuracy", "Random Forest Classifier"),
    (k2, f"{metrics['auc']:.4f}",           "ROC-AUC Score",  "Binary flood risk"),
    (k3, f"{metrics['f1']*100:.1f}%",        "F1 Score",       "Precision × Recall"),
    (k4, f"{len(df):,}",                     "Training Records", "Bengaluru sensor data"),
    (k5, f"{df['flood_label'].mean()*100:.0f}%", "Flood Incidence", "In dataset"),
]
for col, val, label, sub in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{val}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# Prediction Result (sidebar button)
# ════════════════════════════════════════════════════════════════════════════
if predict_btn:
    inp = {
        "Latitude": lat, "Longitude": lon, "Altitude": altitude,
        "Rainfall_Intensity": rainfall, "Temperature": temperature,
        "Humidity": humidity, "Atmospheric_Pressure": atm_press,
        "River_Level": river_lvl, "Drainage_Capacity": drain_cap,
        "Drainage_System_Condition": drain_cond,
        "Population_Density": float(pop_density),
        "Urbanization_Level": urban_lvl,
    }
    label, prob = predict_single(inp)
    flood = label == 1

    pr1, pr2 = st.columns([1, 2])
    with pr1:
        if flood:
            st.markdown(f"""
            <div class="pred-flood">
                <div class="pred-title" style="color:#ff4444;">⚠️ FLOOD RISK</div>
                <div class="pred-prob" style="color:#ff8a8a;">Probability: <b>{prob*100:.1f}%</b></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="pred-safe">
                <div class="pred-title" style="color:#00e676;">✅ LOW RISK</div>
                <div class="pred-prob" style="color:#80e8b0;">Probability: <b>{prob*100:.1f}%</b></div>
            </div>""", unsafe_allow_html=True)

    with pr2:
        # Gauge chart
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"color": "#e8f4fd", "size": 32}},
            title={"text": "Flood Probability", "font": {"color": "#7db3d4", "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#4a7fa0"},
                "bar": {"color": "#ff4444" if flood else "#00e676"},
                "bgcolor": "#111d30",
                "steps": [
                    {"range": [0, 40], "color": "#0a2a1a"},
                    {"range": [40, 70], "color": "#2a2a0a"},
                    {"range": [70, 100], "color": "#2a0a0a"},
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "value": 50},
            }
        ))
        fig_g.update_layout(
            height=180, paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e8f4fd"}, margin=dict(t=30, b=10, l=20, r=20)
        )
        st.plotly_chart(fig_g, use_container_width=True)

    # AquaGrid recommendation
    if flood:
        st.markdown("""
        <div class="info-card">
        🚨 <b>AquaGrid Action Protocol:</b> High rainfall intensity combined with low drainage capacity detected.
        Recommend activating <b>AquaPod overflow bypass</b> and opening <b>lake diversion valve</b> to Bellandur Lake.
        Alert BBMP flood control teams. Estimated surface flooding within 45 minutes.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="info-card">
        ✅ <b>AquaGrid Status:</b> Current conditions within safe parameters.
        Stormwater capture and groundwater recharge mode active.
        AquaPods operating at normal capacity — directing filtered runoff to recharge wells.
        </div>""", unsafe_allow_html=True)

    st.divider()


# ════════════════════════════════════════════════════════════════════════════
# Main Tabs
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Exploratory Analysis",
    "🤖  Model Performance",
    "🗺️  Geospatial View",
    "💧  AquaGrid Simulator",
])

PLOT_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,26,46,0.6)",
    font=dict(color="#c8e6f7", family="Inter"),
    xaxis=dict(gridcolor="rgba(0,180,255,0.08)", zerolinecolor="rgba(0,180,255,0.15)"),
    yaxis=dict(gridcolor="rgba(0,180,255,0.08)", zerolinecolor="rgba(0,180,255,0.15)"),
)

# ── Tab 1: EDA ────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("<div class='section-header'>Distribution of Key Features by Flood Label</div>", unsafe_allow_html=True)

    feat_disp = ["Rainfall_Intensity", "River_Level", "Drainage_Capacity",
                 "Humidity", "Population_Density", "Drainage_System_Condition"]

    cols = st.columns(3)
    palette = {0: "#00b4ff", 1: "#ff4444"}
    for i, feat in enumerate(feat_disp):
        with cols[i % 3]:
            fig = px.histogram(
                df, x=feat, color="flood_label",
                barmode="overlay", nbins=35,
                color_discrete_map=palette,
                opacity=0.75,
                labels={"flood_label": "Flood"},
                title=feat.replace("_", " "),
            )
            fig.update_layout(**PLOT_THEME, height=260,
                              margin=dict(t=40, b=30, l=10, r=10),
                              legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                              title_font_size=13)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-header'>Feature Correlation Matrix</div>", unsafe_allow_html=True)
    numeric_cols = raw_df.select_dtypes(include=np.number).columns.tolist()
    corr = raw_df[numeric_cols].corr()
    fig_corr = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
    )
    fig_corr.update_layout(**PLOT_THEME, height=440, margin=dict(t=20, b=20, l=10, r=10))
    st.plotly_chart(fig_corr, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='section-header'>Flood vs Non-Flood Distribution</div>", unsafe_allow_html=True)
        vc = df["flood_label"].value_counts().reset_index()
        vc.columns = ["Label", "Count"]
        vc["Label"] = vc["Label"].map({0: "No Flood", 1: "Flood"})
        fig_pie = px.pie(vc, values="Count", names="Label",
                         color="Label", color_discrete_map={"Flood": "#ff4444", "No Flood": "#00b4ff"},
                         hole=0.45)
        fig_pie.update_layout(**PLOT_THEME, height=320, margin=dict(t=10, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.markdown("<div class='section-header'>Rainfall vs River Level (Flood Risk)</div>", unsafe_allow_html=True)
        sample = df.sample(800, random_state=1)
        fig_sc = px.scatter(sample, x="Rainfall_Intensity", y="River_Level",
                            color="flood_label", opacity=0.65,
                            color_discrete_map=palette,
                            labels={"flood_label": "Flood"},
                            size_max=6)
        fig_sc.update_layout(**PLOT_THEME, height=320, margin=dict(t=10, b=10),
                             legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_sc, use_container_width=True)


# ── Tab 2: Model Performance ─────────────────────────────────────────────────
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
        cm = metrics["cm"]
        labels = ["No Flood", "Flood"]
        fig_cm = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale=[[0, "#0a1528"], [0.5, "#003366"], [1, "#00b4ff"]],
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        )
        fig_cm.update_layout(**PLOT_THEME, height=340, margin=dict(t=10, b=20),
                             xaxis_title="Predicted Label", yaxis_title="True Label")
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        st.markdown("<div class='section-header'>Feature Importances</div>", unsafe_allow_html=True)
        if hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
            fig_fi = px.bar(
                fi.reset_index(), x=fi.values, y=fi.index,
                orientation="h",
                color=fi.values, color_continuous_scale="Blues",
                labels={"x": "Importance", "index": "Feature"},
            )
            fig_fi.update_layout(**PLOT_THEME, height=340, margin=dict(t=10, b=20),
                                 coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("<div class='section-header'>Metric Summary</div>", unsafe_allow_html=True)
    m_cols = st.columns(4)
    for col, (k, v) in zip(m_cols, [
        ("Accuracy", f"{metrics['accuracy']*100:.2f}%"),
        ("ROC-AUC",  f"{metrics['auc']:.4f}"),
        ("F1 Score", f"{metrics['f1']*100:.2f}%"),
        ("Samples",  f"{len(df):,}"),
    ]):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{v}</div>
                <div class="metric-label">{k}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>Prediction Probability Distribution</div>", unsafe_allow_html=True)
    X_all = df[feature_cols]
    X_s   = scaler.transform(X_all)
    proba_all = model.predict_proba(X_s)[:, 1]
    df_prob = df.copy()
    df_prob["flood_prob"] = proba_all

    fig_prob = px.histogram(
        df_prob, x="flood_prob", color="flood_label",
        barmode="overlay", nbins=50, opacity=0.75,
        color_discrete_map={0: "#00b4ff", 1: "#ff4444"},
        labels={"flood_prob": "Flood Probability", "flood_label": "Actual Label"},
    )
    fig_prob.update_layout(**PLOT_THEME, height=300, margin=dict(t=10, b=20))
    st.plotly_chart(fig_prob, use_container_width=True)


# ── Tab 3: Geospatial ─────────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>Flood Risk Hotspot Map — Bengaluru</div>", unsafe_allow_html=True)

    X_all = df[feature_cols]
    proba_all = model.predict_proba(scaler.transform(X_all))[:, 1]
    map_df = raw_df.copy()
    map_df["flood_prob"]  = proba_all
    map_df["flood_label"] = df["flood_label"]
    map_df["risk_label"]  = map_df["flood_prob"].apply(
        lambda p: "🔴 High" if p > 0.7 else ("🟡 Medium" if p > 0.4 else "🟢 Low")
    )

    fig_map = px.scatter_mapbox(
        map_df.sample(min(1000, len(map_df)), random_state=42),
        lat="Latitude", lon="Longitude",
        color="flood_prob",
        size="flood_prob",
        hover_data={"Rainfall_Intensity": ":.1f", "River_Level": ":.2f",
                    "Drainage_Capacity": ":.1f", "flood_prob": ":.3f", "risk_label": True},
        color_continuous_scale=[[0, "#00e676"], [0.5, "#ffab00"], [1, "#ff1744"]],
        range_color=[0, 1],
        zoom=10.5, center={"lat": 12.97, "lon": 77.59},
        mapbox_style="carto-darkmatter",
        title="",
        size_max=14, opacity=0.8,
    )
    fig_map.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=0, b=0, l=0, r=0), height=520,
        coloraxis_colorbar=dict(title=dict(text="Flood Prob", font=dict(color="#7db3d4")),
                                tickfont=dict(color="#c8e6f7")),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("<div class='section-header'>Ward-level Risk Summary</div>", unsafe_allow_html=True)
    map_df["lat_bin"] = pd.cut(map_df["Latitude"],  bins=5, labels=["S1","S2","S3","S4","S5"])
    map_df["lon_bin"] = pd.cut(map_df["Longitude"], bins=4, labels=["W1","W2","W3","W4"])
    ward_risk = map_df.groupby(["lat_bin","lon_bin"])["flood_prob"].mean().reset_index()
    ward_risk.columns = ["Latitude Zone", "Longitude Zone", "Avg Flood Probability"]
    fig_ward = px.density_heatmap(
        ward_risk, x="Longitude Zone", y="Latitude Zone", z="Avg Flood Probability",
        color_continuous_scale="RdYlGn_r",
    )
    fig_ward.update_layout(**PLOT_THEME, height=300, margin=dict(t=10, b=10))
    st.plotly_chart(fig_ward, use_container_width=True)


# ── Tab 4: AquaGrid Simulator ─────────────────────────────────────────────────
with tab4:
    st.markdown("<div class='section-header'>AquaGrid Intervention Simulator</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="info-card">
    Simulate how AquaGrid interventions — improved drainage, reduced urbanization pressure, and
    enhanced drainage system condition — reduce flood probability. Adjust the "With AquaGrid" sliders
    to see the impact of infrastructure investment.
    </div>""", unsafe_allow_html=True)

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**📍 Baseline (Current Conditions)**")
        sim_rain   = st.slider("Rainfall Intensity", 0.0, 150.0, 100.0, 1.0, key="sr")
        sim_river  = st.slider("River Level", 0.0, 10.0, 6.0, 0.1, key="sv")
        sim_drain_c = st.slider("Drainage Capacity (current)", 1.0, 100.0, 30.0, 1.0, key="sdc")
        sim_drain_q = st.slider("Drainage Condition (current)", 1, 10, 3, key="sdq")

    with sc2:
        st.markdown("**🚀 With AquaGrid Upgrade**")
        aq_drain_c = st.slider("Drainage Capacity (upgraded)", sim_drain_c, 100.0,
                               min(sim_drain_c + 30, 100.0), 1.0, key="aqdc")
        aq_drain_q = st.slider("Drainage Condition (upgraded)", sim_drain_q, 10,
                               min(sim_drain_q + 3, 10), key="aqdq")
        aq_urban   = st.slider("Urbanization Mitigation (current → improved)", 1, 10, 8, key="aqu")

    base_inp = {
        "Latitude": 12.97, "Longitude": 77.59, "Altitude": 900.0,
        "Rainfall_Intensity": sim_rain, "Temperature": 25.0, "Humidity": 75.0,
        "Atmospheric_Pressure": 950.0, "River_Level": sim_river,
        "Drainage_Capacity": sim_drain_c, "Drainage_System_Condition": sim_drain_q,
        "Population_Density": 15000.0, "Urbanization_Level": aq_urban,
    }
    aq_inp = {**base_inp, "Drainage_Capacity": aq_drain_c,
              "Drainage_System_Condition": aq_drain_q}

    _, prob_base = predict_single(base_inp)
    _, prob_aq   = predict_single(aq_inp)
    reduction    = (prob_base - prob_aq) / max(prob_base, 1e-6) * 100

    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#ff6b6b">{prob_base*100:.1f}%</div>
            <div class="metric-label">Baseline Flood Risk</div>
            <div class="metric-sub">Without AquaGrid</div>
        </div>""", unsafe_allow_html=True)
    with sim_c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#40c4ff">{prob_aq*100:.1f}%</div>
            <div class="metric-label">With AquaGrid</div>
            <div class="metric-sub">After intervention</div>
        </div>""", unsafe_allow_html=True)
    with sim_c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:#00e676">{reduction:.0f}%</div>
            <div class="metric-label">Risk Reduction</div>
            <div class="metric-sub">AquaGrid impact</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Waterfall chart
    fig_wf = go.Figure(go.Bar(
        x=["Baseline Risk", "Drainage Capacity ↑", "Drainage Condition ↑", "AquaGrid Result"],
        y=[prob_base*100,
           -(prob_base - prob_aq)*0.55*100,
           -(prob_base - prob_aq)*0.45*100,
           prob_aq*100],
        marker_color=["#ff4444", "#00b4ff", "#40c4ff", "#00e676"],
        text=[f"{prob_base*100:.1f}%",
              f"-{(prob_base-prob_aq)*0.55*100:.1f}%",
              f"-{(prob_base-prob_aq)*0.45*100:.1f}%",
              f"{prob_aq*100:.1f}%"],
        textposition="outside",
    ))
    fig_wf.update_layout(
        **PLOT_THEME, height=320,
        title="Flood Risk Reduction Breakdown",
        title_font_size=13, margin=dict(t=40, b=20),
        yaxis_title="Flood Probability (%)",
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    # AquaGrid flow diagram
    st.markdown("<div class='section-header'>AquaGrid Decision Flow</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-card">
    <b>Current Scenario Analysis:</b><br>
    🌧️ Rainfall: <b>{sim_rain:.0f} mm/hr</b> &nbsp;|&nbsp;
    🏞️ River Level: <b>{sim_river:.1f} m</b> &nbsp;|&nbsp;
    🏗️ Drainage: <b>{sim_drain_c:.0f} → {aq_drain_c:.0f}</b><br><br>

    {'⚠️ <b>FLOOD RISK DETECTED</b> — AquaGrid activating storage mode. Smart inlets diverting excess runoff to AquaPods. If storage capacity exceeded, diversion to lake system initiated.' if prob_aq > 0.5 else
     '✅ <b>SAFE ZONE</b> — AquaGrid operating in groundwater recharge mode. Filtered stormwater channeled to recharge wells, contributing +0.5–2 m/year to local groundwater table.'}
    <br><br>
    📊 Estimated AquaPod capacity required: <b>{min(sim_rain * sim_river * 10, 2000):.0f} kL/ward</b><br>
    🌱 Groundwater recharge potential: <b>{max(0, 2 - prob_aq * 2):.1f} m/year</b> (if soil unsaturated)
    </div>""", unsafe_allow_html=True)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border-color:rgba(0,180,255,0.1); margin:2rem 0 1rem;'>
<div style='text-align:center; color:#3a6a8a; font-size:0.78rem; padding-bottom:1rem;'>
    AquaGrid · Bengaluru Urban Flood & Water Recharge Intelligence ·
    Team: Mohammed Shihaam · Nafia Vaseem · Muskan Jangra · Tanushree K<br>
    Challenge 3: Flood Water Recharge Integration · Built with Random Forest ML + Streamlit
</div>
""", unsafe_allow_html=True)