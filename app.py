
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score, f1_score
from datetime import datetime

st.set_page_config(page_title="GlucoVision AI | T1D Forecasting", page_icon="🩺", layout="wide")

st.markdown("""
<style>
:root {
    --gv-bg: #081321;
    --gv-panel: #111f31;
    --gv-panel-2: #17283d;
    --gv-text: #edf5ff;
    --gv-muted: #9fb2c8;
    --gv-teal: #35d0bd;
    --gv-blue: #58a6ff;
}
.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(38, 116, 145, .22), transparent 30%),
        radial-gradient(circle at 90% 8%, rgba(44, 91, 160, .20), transparent 28%),
        var(--gv-bg);
    color: var(--gv-text);
}
[data-testid="stHeader"] { background: rgba(8, 19, 33, .85); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102238 0%, #0b1727 100%);
    border-right: 1px solid rgba(110, 170, 210, .18);
}
h1, h2, h3 { color: #f4f8ff !important; letter-spacing: -.025em; }
p, label, [data-testid="stMarkdownContainer"] { color: #d7e4f3; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(23, 40, 61, .96), rgba(14, 29, 46, .96));
    border: 1px solid rgba(93, 171, 205, .22);
    border-radius: 16px;
    padding: 18px 18px 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, .18);
}
[data-testid="stMetricLabel"] { color: #a9bfd4 !important; }
[data-testid="stMetricValue"] { color: #f4fbff !important; }
[data-testid="stMetricDelta"] { color: var(--gv-teal) !important; }
div[data-baseweb="select"] > div {
    background: #172b42;
    border: 1px solid rgba(91, 177, 205, .38);
    border-radius: 10px;
    color: #f4f8ff;
}
div[data-baseweb="popover"] { color: #132338; }
.stButton button, .stDownloadButton button {
    border-radius: 10px;
    border: 1px solid rgba(53, 208, 189, .55);
    background: linear-gradient(90deg, #147f83, #176c9d);
    color: white;
}
hr { border-color: rgba(130, 170, 205, .20); }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(93, 171, 205, .20);
    border-radius: 12px;
    overflow: hidden;
}
small, .stCaption { color: var(--gv-muted) !important; }
</style>
""", unsafe_allow_html=True)


st.title("🩺 GlucoVision AI")
st.caption("Interpretable glucose forecasting & hypo-/hyperglycemia early-warning research dashboard")
st.info(
    "Research prototype only — not a medical device. Predictions and alerts must not be used to "
    "make insulin, food, or treatment decisions. Always follow your clinician's care plan and "
    "confirm concerning readings with your prescribed monitoring method."
)

LOW = 70.0
HIGH = 180.0
HORIZONS = {"30 minutes": 6, "60 minutes": 12}
REQUIRED_HELP = "Upload a CSV with timestamp and glucose readings. Five-minute CGM intervals are assumed by default."

def make_demo_data(n=900, seed=7):
    rng = np.random.default_rng(seed)
    t = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=n, freq="5min")
    hour = t.hour.to_numpy() + t.minute.to_numpy()/60
    daily = 112 + 24*np.sin(2*np.pi*(hour-6)/24)
    meal = np.zeros(n)
    for idx in range(40, n, 72):
        meal[idx:min(idx+18, n)] += np.linspace(0, 55, min(18, n-idx))
        if idx+18 < n:
            meal[idx+18:min(idx+48, n)] += np.linspace(55, 0, min(30, n-idx-18))
    noise = rng.normal(0, 5, n)
    glucose = np.clip(daily + meal + noise + np.cumsum(rng.normal(0, 0.45, n)), 52, 260)
    carbs = np.zeros(n)
    insulin = np.zeros(n)
    for idx in range(40, n, 72):
        carbs[idx] = rng.uniform(25, 65)
        insulin[idx+1:min(idx+5, n)] = rng.uniform(0.5, 1.8)
    return pd.DataFrame({"timestamp": t, "glucose": glucose.round(1), "insulin": insulin, "carbs": carbs})

def prepare_data(df, time_col, glucose_col, insulin_col, carbs_col, interval=5):
    out = pd.DataFrame()
    out["timestamp"] = pd.to_datetime(df[time_col], errors="coerce") if time_col else pd.RangeIndex(len(df))
    out["glucose"] = pd.to_numeric(df[glucose_col], errors="coerce")
    out["insulin"] = pd.to_numeric(df[insulin_col], errors="coerce").fillna(0) if insulin_col else 0.0
    out["carbs"] = pd.to_numeric(df[carbs_col], errors="coerce").fillna(0) if carbs_col else 0.0
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["glucose"]).reset_index(drop=True)
    return out

def feature_frame(raw, interval=5):
    x = pd.DataFrame(index=raw.index)
    g = raw["glucose"].astype(float)
    for lag in [0, 1, 2, 3, 6, 9, 12]:
        x[f"glucose_lag_{lag}"] = g.shift(lag) if lag else g
    x["glucose_mean_3"] = g.rolling(3).mean()
    x["glucose_mean_6"] = g.rolling(6).mean()
    x["glucose_std_6"] = g.rolling(6).std().fillna(0)
    insulin = pd.Series(raw["insulin"], index=raw.index).astype(float)
    carbs = pd.Series(raw["carbs"], index=raw.index).astype(float)
    x["insulin_recent_30m"] = insulin.rolling(max(1, int(30/interval))).sum()
    x["insulin_recent_60m"] = insulin.rolling(max(1, int(60/interval))).sum()
    x["carbs_recent_30m"] = carbs.rolling(max(1, int(30/interval))).sum()
    x["carbs_recent_60m"] = carbs.rolling(max(1, int(60/interval))).sum()
    if "timestamp" in raw and pd.api.types.is_datetime64_any_dtype(raw["timestamp"]):
        mins = raw["timestamp"].dt.hour * 60 + raw["timestamp"].dt.minute
    else:
        mins = pd.Series(np.arange(len(raw))*interval, index=raw.index) % 1440
    x["time_sin"] = np.sin(2*np.pi*mins/1440)
    x["time_cos"] = np.cos(2*np.pi*mins/1440)
    return x.replace([np.inf, -np.inf], np.nan)

def make_model(name):
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=180, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
    if name == "Extra Trees":
        return ExtraTreesRegressor(n_estimators=180, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1)
    return HistGradientBoostingRegressor(max_iter=160, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)

def classify(value):
    if value < LOW:
        return "Predicted low", "🔴", "Below 70 mg/dL"
    if value > HIGH:
        return "Predicted high", "🟠", "Above 180 mg/dL"
    return "Within reference band", "🟢", "70–180 mg/dL"

def train_for_horizon(raw, steps, interval, model_name):
    feats = feature_frame(raw, interval)
    target = raw["glucose"].shift(-steps)
    dataset = feats.join(target.rename("target")).dropna()
    if len(dataset) < 40:
        raise ValueError("Not enough usable rows. Please upload at least 60–80 CGM readings.")
    X, y = dataset.drop(columns="target"), dataset["target"]
    split = max(int(len(dataset)*0.8), 1)
    if len(dataset)-split < 5:
        split = len(dataset)-5
    model = make_model(model_name)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred_test = model.predict(X.iloc[split:])
    actual_test = y.iloc[split:]
    rmse = float(np.sqrt(mean_squared_error(actual_test, pred_test)))
    mae = float(mean_absolute_error(actual_test, pred_test))
    model.fit(X, y)
    latest = feats.iloc[[-1]].copy()
    if latest.isna().any().any():
        raise ValueError("Latest readings do not contain enough history to build forecast features.")
    forecast = float(model.predict(latest)[0])
    return model, forecast, rmse, mae, actual_test, pred_test, list(X.columns)

def safe_importance(model, features):
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "feature_importances"):
        vals = model.feature_importances_
    else:
        return None
    return pd.DataFrame({"Feature": features, "Importance": vals}).sort_values("Importance", ascending=False)

with st.sidebar:
    st.header("⚙️ Data & settings")
    source = st.radio("Data source", ["Use sample dataset", "Upload my CSV"])
    interval = st.selectbox("CGM sampling interval", [5, 10, 15], index=0, help="The sample project describes CGM readings approximately every 5 minutes.")
    model_name = st.selectbox("Forecasting model", ["Gradient Boosting", "Random Forest", "Extra Trees"])
    st.divider()
    st.markdown("**Reference thresholds**")
    st.metric("Low threshold", "70 mg/dL")
    st.metric("High threshold", "180 mg/dL")
    st.caption("Thresholds follow the project synopsis.")

if source == "Use sample dataset":
    raw_file = make_demo_data()
    st.warning("You are viewing generated demonstration data, not a real patient's CGM record.")
else:
    uploaded = st.file_uploader("Upload CGM CSV", type=["csv"])
    if uploaded is None:
        st.markdown(REQUIRED_HELP)
        st.stop()
    try:
        raw_file = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read this CSV: {e}")
        st.stop()

if source == "Use sample dataset":
    time_col, glucose_col, insulin_col, carbs_col = "timestamp", "glucose", "insulin", "carbs"
else:
    cols = list(raw_file.columns)
    st.subheader("Map your CSV columns")
    c1, c2 = st.columns(2)
    with c1:
        time_col = st.selectbox("Timestamp column", ["(no timestamp)"] + cols)
        glucose_guess = next((c for c in cols if "gluc" in c.lower() or "bg" == c.lower()), cols[0])
        glucose_col = st.selectbox("Glucose column (mg/dL)", cols, index=cols.index(glucose_guess))
    with c2:
        insulin_guess = next((c for c in cols if "insulin" in c.lower()), "(not available)")
        carbs_guess = next((c for c in cols if any(k in c.lower() for k in ["carb", "meal"])), "(not available)")
        insulin_col = st.selectbox("Insulin column (optional)", ["(not available)"] + cols, index=(cols.index(insulin_guess)+1 if insulin_guess != "(not available)" else 0))
        carbs_col = st.selectbox("Carbohydrate column (optional)", ["(not available)"] + cols, index=(cols.index(carbs_guess)+1 if carbs_guess != "(not available)" else 0))
    time_col = None if time_col == "(no timestamp)" else time_col
    insulin_col = None if insulin_col == "(not available)" else insulin_col
    carbs_col = None if carbs_col == "(not available)" else carbs_col

try:
    raw = prepare_data(raw_file, time_col, glucose_col, insulin_col, carbs_col, interval)
except Exception as e:
    st.error(f"Data preparation failed: {e}")
    st.stop()

if len(raw) < 80:
    st.error(f"Only {len(raw)} valid rows found. Please provide at least 80 readings for this prototype.")
    st.stop()

st.subheader("📊 Glucose overview")
latest_glucose = float(raw["glucose"].iloc[-1])
status, emoji, status_detail = classify(latest_glucose)
a,b,c,d = st.columns(4)

# Choose which glucose statistic is displayed in the first overview card.
with a:
    glucose_view = st.selectbox(
        "Glucose level",
        ["Latest glucose", "Average glucose", "Minimum glucose", "Maximum glucose"],
        key="glucose_overview_metric"
    )
    glucose_values = {
        "Latest glucose": latest_glucose,
        "Average glucose": float(raw["glucose"].mean()),
        "Minimum glucose": float(raw["glucose"].min()),
        "Maximum glucose": float(raw["glucose"].max()),
    }
    st.metric(glucose_view, f"{glucose_values[glucose_view]:.1f} mg/dL")

b.metric("Readings loaded", f"{len(raw):,}")
c.metric("Current range status", status)
d.metric("Mean glucose", f"{raw['glucose'].mean():.1f} mg/dL")

fig, ax = plt.subplots(figsize=(12, 3.4))
ax.plot(raw["glucose"].tail(180).to_numpy(), linewidth=1.8, label="CGM glucose")
ax.axhspan(LOW, HIGH, alpha=0.12, label="70–180 mg/dL reference band")
ax.axhline(LOW, linestyle="--", linewidth=1)
ax.axhline(HIGH, linestyle="--", linewidth=1)
ax.set_ylabel("Glucose (mg/dL)")
ax.set_xlabel("Recent readings")
ax.legend(loc="upper left", ncol=2)
ax.grid(alpha=0.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.subheader("🔮 Glucose forecasting")
results = {}
try:
    for label, steps in HORIZONS.items():
        results[label] = train_for_horizon(raw, steps, interval, model_name)
except Exception as e:
    st.error(f"Forecast could not be generated: {e}")
    st.stop()

f1, f2 = st.columns(2)
for col, label in [(f1, "30 minutes"), (f2, "60 minutes")]:
    model, forecast, rmse, mae, actual, pred, features = results[label]
    state, icon, detail = classify(forecast)
    with col:
        st.metric(f"{label} predicted glucose", f"{forecast:.1f} mg/dL", delta=f"{forecast-latest_glucose:+.1f} mg/dL")
        st.write(f"{icon} **{state}** — {detail}")
        st.caption(f"Chronological holdout evaluation · RMSE {rmse:.2f} mg/dL · MAE {mae:.2f} mg/dL")

st.subheader("🚨 Early-warning assessment")
for label in HORIZONS:
    forecast = results[label][1]
    state, icon, detail = classify(forecast)
    if forecast < LOW:
        st.error(f"{label}: predicted value {forecast:.1f} mg/dL is below 70 mg/dL.")
    elif forecast > HIGH:
        st.warning(f"{label}: predicted value {forecast:.1f} mg/dL is above 180 mg/dL.")
    else:
        st.success(f"{label}: predicted value {forecast:.1f} mg/dL is within the 70–180 mg/dL reference band.")
st.caption("These are model-generated research flags, not medical instructions or a substitute for a CGM alert.")

st.subheader("🧠 Model explainability")
selected_horizon = st.selectbox("Explain forecast horizon", list(HORIZONS.keys()))
model, forecast, rmse, mae, actual, pred, features = results[selected_horizon]
importance = safe_importance(model, features)
if importance is not None:
    top = importance.head(10).sort_values("Importance")
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.barh(top["Feature"], top["Importance"])
    ax2.set_xlabel("Relative feature importance")
    ax2.set_title("Top model features")
    ax2.grid(axis="x", alpha=0.2)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)
    st.caption("Feature importance describes model reliance; it does not prove causation. This is not SHAP.")
else:
    st.info("Feature importance is not available for this selected model.")

st.subheader("📈 Evaluation")
metrics = []
for label in HORIZONS:
    _, _, rmse, mae, actual, pred, _ = results[label]
    actual_lowhigh = ((actual.to_numpy() < LOW) | (actual.to_numpy() > HIGH)).astype(int)
    pred_lowhigh = ((pred < LOW) | (pred > HIGH)).astype(int)
    metrics.append({
        "Forecast horizon": label,
        "RMSE (mg/dL)": round(rmse, 2),
        "MAE (mg/dL)": round(mae, 2),
        "Alert precision": round(precision_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3),
        "Alert sensitivity": round(recall_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3),
        "Alert F1": round(f1_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3)
    })
st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)
st.caption("Evaluation uses a chronological 80/20 split. The Clarke Error Grid and SHAP analysis are not implemented in this lightweight Streamlit prototype; they should be added for the full research evaluation.")

with st.expander("📄 View recent CGM records"):
    st.dataframe(raw.tail(30), use_container_width=True, hide_index=True)

with st.expander("ℹ️ About this project"):
    st.markdown("""
    **Project:** Interpretable TCN for Glucose Forecasting and Hypo-/Hyperglycemia Detection in Type 1 Diabetes

    **Project inputs:** CGM glucose, insulin, carbohydrates and time-of-day features.

    **Project objectives:** Forecast glucose 30 and 60 minutes ahead, detect predicted hypo-/hyperglycemia, compare models and explain predictions.

    **Dataset direction:** OhioT1DM. Access to the research dataset requires its data-use agreement. This prototype accepts a user-provided CSV and does not bundle patient data.

    **Prototype distinction:** This deployable demonstration uses scikit-learn tree-based regressors. It is not yet the final TCN/GRU/CNN-GRU/XGBoost benchmark described in the synopsis.
    """)
st.divider()
st.caption("VVIT · Department of Artificial Intelligence and Machine Learning · Academic research prototype")
