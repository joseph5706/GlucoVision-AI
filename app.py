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
  --bg: #090d18; --panel: #151b2b; --panel2: #20263a;
  --text: #f5f6ff; --muted: #aab1c5; --cyan: #55e6d0;
  --blue: #7797ff; --pink: #f27ac7; --purple: #9b7bff;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], .stApp {
  background: #090d18 !important; color: var(--text) !important;
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse at 15% 0%, rgba(76,105,255,.22), transparent 34%),
    radial-gradient(ellipse at 88% 12%, rgba(225,80,184,.16), transparent 30%),
    linear-gradient(145deg,#090d18 0%,#111629 55%,#0b1422 100%) !important;
}
[data-testid="stHeader"] { background: rgba(9,13,24,.88) !important; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#151b2e 0%,#101525 100%) !important;
  border-right: 1px solid rgba(151,164,255,.18);
}
[data-testid="stSidebar"] * { color: #edf1ff !important; }
h1,h2,h3,h4,p,label,span,li,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {
  color: var(--text);
}
h1 { letter-spacing:-.04em; }
h2,h3 { letter-spacing:-.025em; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg,rgba(37,45,72,.96),rgba(20,27,45,.98)) !important;
  border: 1px solid rgba(139,157,255,.25) !important;
  border-radius: 19px !important; padding: 18px 18px 15px !important;
  box-shadow: 0 12px 32px rgba(0,0,0,.24), inset 0 1px rgba(255,255,255,.04);
  min-height: 118px;
}
[data-testid="stMetricLabel"] p { color:#b9c4dc !important; font-size:.9rem !important; }
[data-testid="stMetricValue"] { color:#fff !important; }
[data-testid="stMetricDelta"] { color:var(--cyan) !important; }
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
  background:#202941 !important; color:#f5f6ff !important;
  border:1px solid rgba(126,153,255,.34) !important; border-radius:12px !important;
}
div[data-baseweb="select"] * { color:#f5f6ff !important; }
[data-testid="stExpander"] {
  background:rgba(25,33,53,.85); border:1px solid rgba(139,157,255,.2);
  border-radius:15px;
}
.stButton button, .stDownloadButton button {
  background:linear-gradient(105deg,#586fe7,#9b62d8 58%,#dc69b4) !important;
  color:white !important; border:0 !important; border-radius:12px !important;
  font-weight:600; box-shadow:0 7px 20px rgba(108,92,220,.22);
}
hr { border-color:rgba(159,174,220,.17) !important; }
[data-testid="stAlert"] { border-radius:14px !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border:1px solid rgba(139,157,255,.2); border-radius:14px; overflow:hidden;
}
[data-testid="stPlotlyChart"], [data-testid="stImage"] { border-radius:16px; }
small, .stCaption, [data-testid="stCaptionContainer"] * { color:var(--muted) !important; }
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
HORIZONS = {"30 minutes": 30, "60 minutes": 60}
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
    if pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
        out = out.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    out["insulin"] = pd.to_numeric(out["insulin"], errors="coerce").fillna(0.0)
    out["carbs"] = pd.to_numeric(out["carbs"], errors="coerce").fillna(0.0)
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

def train_for_horizon(raw, horizon_minutes, interval, model_name):
    # Convert the requested forecast duration into rows using the selected CGM interval.
    steps = max(1, int(round(float(horizon_minutes) / float(interval))))
    feats = feature_frame(raw, interval)
    target = raw["glucose"].shift(-steps)
    dataset = feats.join(target.rename("target")).replace([np.inf, -np.inf], np.nan).dropna()
    if len(dataset) < 40:
        raise ValueError(
            f"Only {len(dataset)} usable training rows remain for a {horizon_minutes}-minute "
            f"forecast. Check the CSV columns and sampling interval; more CGM readings may be needed."
        )
    X, y = dataset.drop(columns="target"), dataset["target"]
    split = int(len(dataset) * 0.8)
    split = min(max(split, 1), len(dataset) - 5)
    model = make_model(model_name)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred_test = model.predict(X.iloc[split:])
    actual_test = y.iloc[split:]
    rmse = float(np.sqrt(mean_squared_error(actual_test, pred_test)))
    mae = float(mean_absolute_error(actual_test, pred_test))
    # Refit on all available labelled rows, then predict from the latest complete feature row.
    model.fit(X, y)
    latest = feats.iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    if latest.isna().any().any():
        raise ValueError("The latest CGM row has incomplete forecast features. Check recent glucose readings.")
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
if raw["glucose"].nunique() < 2:
    st.error("The selected glucose column contains no useful variation. Please map the correct glucose column.")
    st.stop()
if (raw["glucose"] < 20).any() or (raw["glucose"] > 600).any():
    st.warning("Some glucose values are outside the expected 20–600 mg/dL sanity range. Verify the CSV units and column mapping.")

st.subheader("📊 Glucose overview")
latest_glucose = float(raw["glucose"].iloc[-1])
status, emoji, status_detail = classify(latest_glucose)
st.markdown("#### Explore glucose ranges")
range_options = {
    "All readings": (float("-inf"), float("inf")),
    "Below 70 mg/dL": (float("-inf"), 70.0),
    "70–99 mg/dL": (70.0, 100.0),
    "100–139 mg/dL": (100.0, 140.0),
    "140–180 mg/dL": (140.0, 181.0),
    "Above 180 mg/dL": (181.0, float("inf")),
    "Custom range": None,
}
range_col, metric1, metric2, metric3 = st.columns([1.35, 1, 1, 1])
with range_col:
    selected_range = st.selectbox("Select glucose range (mg/dL)", list(range_options), key="glucose_range_selector")
    if selected_range == "Custom range":
        custom_low, custom_high = st.slider(
            "Custom glucose range",
            min_value=40, max_value=300, value=(70, 180), step=1,
            key="custom_glucose_range"
        )
        low_bound, high_bound = float(custom_low), float(custom_high)
    else:
        low_bound, high_bound = range_options[selected_range]
    if np.isinf(low_bound) and np.isinf(high_bound):
        in_range = raw["glucose"]
    elif np.isinf(low_bound):
        in_range = raw.loc[raw["glucose"] < high_bound, "glucose"]
    elif np.isinf(high_bound):
        in_range = raw.loc[raw["glucose"] >= low_bound, "glucose"]
    else:
        in_range = raw.loc[(raw["glucose"] >= low_bound) & (raw["glucose"] <= high_bound), "glucose"]

range_count = int(len(in_range))
range_percent = (range_count / len(raw) * 100) if len(raw) else 0.0
metric1.metric("Readings in selected range", f"{range_count:,}", delta=f"{range_percent:.1f}% of data")
metric2.metric("Current range status", status)
metric3.metric("Mean glucose", f"{raw['glucose'].mean():.1f} mg/dL")
st.caption(
    f"Selected range: {selected_range} · "
    f"Average within selection: {float(in_range.mean()):.1f} mg/dL" if range_count
    else f"Selected range: {selected_range} · No readings found in this range."
)

fig, ax = plt.subplots(figsize=(12, 3.4), facecolor="#111827")
ax.set_facecolor("#151d30")
ax.plot(raw["glucose"].tail(180).to_numpy(), linewidth=2.2, color="#55e6d0", label="CGM glucose")
ax.axhspan(LOW, HIGH, color="#8f83ff", alpha=0.13, label="70–180 mg/dL reference band")
ax.axhline(LOW, linestyle="--", linewidth=1, color="#f27ac7")
ax.axhline(HIGH, linestyle="--", linewidth=1, color="#f27ac7")
ax.set_ylabel("Glucose (mg/dL)", color="#dce5ff")
ax.set_xlabel("Recent readings", color="#dce5ff")
ax.tick_params(colors="#c5cde2")
for spine in ax.spines.values():
    spine.set_color("#46516b")
ax.legend(loc="upper left", ncol=2, facecolor="#202941", edgecolor="#46516b", labelcolor="#f5f6ff")
ax.grid(alpha=0.16, color="#8b9ac0")
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.subheader("🔮 Glucose forecasting")
results = {}
st.caption(f"Training {model_name} with {len(raw):,} cleaned readings · {interval}-minute CGM interval")
try:
    for label, minutes in HORIZONS.items():
        results[label] = train_for_horizon(raw, minutes, interval, model_name)
except Exception as e:
    st.error(f"Forecast could not be generated: {type(e).__name__}: {e}")
    st.info(
        "Check that the selected glucose column contains numeric mg/dL values, "
        "the timestamp column is mapped correctly, and the CGM interval matches the CSV."
    )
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
    fig2, ax2 = plt.subplots(figsize=(9, 4), facecolor="#111827")
    ax2.set_facecolor("#151d30")
    ax2.barh(top["Feature"], top["Importance"], color="#9b7bff")
    ax2.set_xlabel("Relative feature importance", color="#dce5ff")
    ax2.set_title("Top model features", color="#f5f6ff")
    ax2.tick_params(colors="#c5cde2")
    for spine in ax2.spines.values():
        spine.set_color("#46516b")
    ax2.grid(axis="x", alpha=0.16, color="#8b9ac0")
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
