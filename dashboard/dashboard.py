# dashboard/dashboard.py
# Victor Ogunkunle: Interactive dashboard for the Rain in Australia project.
# Run from the project root:  streamlit run dashboard/dashboard.py

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling.preprocessing import INPUT_COLS  # Leonel's feature list

MODEL_PATH = ROOT / "models" / "xgboost.joblib"
DATA_PATHS = [ROOT / "data" / "weather_clean.csv",      # Toyo's cleaned file
              ROOT / "data" / "raw" / "weatherAUS.csv"]  # raw Kaggle file

RAIN_COLORS = {"Yes": "#2a78d6", "No": "#eb6834"}  # blue = rain, orange = dry
TEST_START = "2016-01-01"                           # Leonel's chronological test split

NUM_COLS = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
            "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
            "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
            "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm"]
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.set_page_config(page_title="Rain Tomorrow Dashboard", page_icon="🌧️", layout="wide")


# Data
@st.cache_data
def load_data():
    path = next((p for p in DATA_PATHS if p.exists()), None)
    if path is None:
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.dropna(subset=["RainTomorrow"])
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df["DayOfYear"] = df["Date"].dt.dayofyear
    df["RainTomorrowFlag"] = (df["RainTomorrow"] == "Yes").astype(int)
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def train_model(df):
    """Fallback: rebuild Leonel's tuned XGBoost pipeline on pre-2016 data and save it."""
    from src.modeling.model_dispatcher import get_models
    pipe = get_models()["xgboost"]
    fit = df[df["Date"] < TEST_START]
    pipe.fit(fit[INPUT_COLS], fit["RainTomorrowFlag"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)


df = load_data()
if df is None:
    st.error("Dataset not found. Put Toyo's `weather_clean.csv` in `data/` "
             "(or the Kaggle `weatherAUS.csv` in `data/raw/`).")
    st.stop()


# Sidebar filters (apply to every chart)
st.sidebar.header("Filters")
all_locations = sorted(df["Location"].unique())
locations = st.sidebar.multiselect("Locations", all_locations,
                                   placeholder="All locations")
years = st.sidebar.slider("Years", int(df["Year"].min()), int(df["Year"].max()),
                          (int(df["Year"].min()), int(df["Year"].max())))
months = st.sidebar.multiselect("Months", list(range(1, 13)),
                                format_func=lambda m: MONTHS[m - 1],
                                placeholder="All months")

view = df[df["Year"].between(*years)]
if locations:
    view = view[view["Location"].isin(locations)]
if months:
    view = view[view["Month"].isin(months)]

st.sidebar.caption(f"{len(view):,} of {len(df):,} days selected")


# Header and KPIs
st.title("🌧️ Will it rain tomorrow?")
st.caption("Rain in Australia, 2007–2017. Rain tomorrow means at least 1 mm.")

if view.empty:
    st.warning("No days match these filters.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Days", f"{len(view):,}")
k2.metric("Rain-tomorrow rate", f"{view['RainTomorrowFlag'].mean():.1%}")
k3.metric("Average daily rainfall", f"{view['Rainfall'].mean():.1f} mm")
k4.metric("Locations", view["Location"].nunique())

tab6, tab7, tab8, tab9, tab_pred, tab_model, tab_shap = st.tabs([
    "Chart 6 · Scatter", "Chart 7 · Rain by category",
    "Chart 8 · Distribution slider", "Rain over time","🔮 Rain predictor", "📊 Model", "Shap Interaction"])


# Chart 6: interactive scatter coloured by RainTomorrow
with tab6:
    st.subheader("How two of today's measurements relate to rain tomorrow")
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox("X axis", NUM_COLS, index=NUM_COLS.index("Humidity3pm"))
    y_col = c2.selectbox("Y axis", NUM_COLS, index=NUM_COLS.index("Pressure3pm"))
    n_points = c3.slider("Points to show", 1000, 10000, 4000, 1000)

    pts = view.dropna(subset=[x_col, y_col])
    pts = pts.sample(min(n_points, len(pts)), random_state=42)
    fig6 = px.scatter(pts, x=x_col, y=y_col, color="RainTomorrow",
                      color_discrete_map=RAIN_COLORS, opacity=0.6,
                      category_orders={"RainTomorrow": ["No", "Yes"]},
                      hover_data=["Location", "Date"])
    fig6.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
    fig6.update_layout(legend_title_text="Rain tomorrow", height=520)
    st.plotly_chart(fig6, width="stretch")
    st.caption("Rainy days next day cluster at high afternoon humidity and low pressure. "
               "Drag to zoom, double-click to reset, click the legend to hide a group.")


# Chart 7: filterable bar chart of rain rate by a category
with tab7:
    st.subheader("Rain-tomorrow rate by category")
    group_options = {"Cloud cover at 3pm (oktas)": "Cloud3pm",
                     "Rain today": "RainToday",
                     "Month": "Month",
                     "Wind gust direction": "WindGustDir",
                     "Location": "Location"}
    c1, c2 = st.columns([1, 2])
    group_label = c1.selectbox("Group by", list(group_options))
    group_col = group_options[group_label]

    rates = (view.dropna(subset=[group_col])
             .groupby(group_col)["RainTomorrowFlag"]
             .agg(rate="mean", days="count").reset_index())
    if group_col == "Month":
        rates[group_col] = rates[group_col].map(lambda m: MONTHS[int(m) - 1])
    elif group_col == "Cloud3pm":
        rates[group_col] = rates[group_col].astype(int).astype(str)
    elif group_col == "WindGustDir":
        rates[group_col] = pd.Categorical(rates[group_col], COMPASS, ordered=True)
        rates = rates.sort_values(group_col)
    rates[group_col] = rates[group_col].astype(str)

    keep = c2.multiselect("Show only", rates[group_col].tolist(),
                          placeholder="All groups")
    if keep:
        rates = rates[rates[group_col].isin(keep)]
    if st.checkbox("Sort by rain rate", value=(group_col == "Location")):
        rates = rates.sort_values("rate", ascending=False)

    fig7 = px.bar(rates, x=group_col, y="rate", hover_data={"days": ":,"},
                  labels={"rate": "Rain-tomorrow rate", group_col: group_label})
    fig7.update_traces(marker_color=RAIN_COLORS["Yes"],
                       hovertemplate="%{x}<br>Rain rate: %{y:.1%}<br>Days: %{customdata[0]:,}")
    fig7.add_hline(y=view["RainTomorrowFlag"].mean(), line_dash="dash",
                   line_color="gray", annotation_text="Overall rate",
                   annotation_position="top left")
    fig7.update_layout(yaxis_tickformat=".0%", height=480, bargap=0.25)
    fig7.update_xaxes(type="category")
    st.plotly_chart(fig7, width="stretch")


# Chart 8: distribution with a range slider
with tab8:
    st.subheader("Explore one measurement with a range slider")
    c1, c2 = st.columns([1, 2])
    feat = c1.selectbox("Measurement", NUM_COLS, index=NUM_COLS.index("Humidity3pm"))
    s = view[feat].dropna()
    lo, hi = float(s.min()), float(s.max())
    rng = c2.slider("Range", lo, hi, (lo, hi))

    sel = view[view[feat].between(*rng)]
    fig8 = px.histogram(sel, x=feat, color="RainTomorrow", nbins=40,
                        barmode="overlay", opacity=0.65,
                        color_discrete_map=RAIN_COLORS,
                        category_orders={"RainTomorrow": ["No", "Yes"]})
    fig8.update_layout(legend_title_text="Rain tomorrow", height=480,
                       yaxis_title="Days")
    st.plotly_chart(fig8, width="stretch")

    m1, m2 = st.columns(2)
    m1.metric("Days in range", f"{len(sel):,}")
    m2.metric("Rain-tomorrow rate in range",
              f"{sel['RainTomorrowFlag'].mean():.1%}" if len(sel) else "—",
              delta=(f"{sel['RainTomorrowFlag'].mean() - view['RainTomorrowFlag'].mean():+.1%} vs all"
                     if len(sel) else None))

# Chart 9: interactive rain
with tab9:
    c1, c2 = st.columns([1, 3])
    with c1:
        st.subheader("Daily Rainfall Dashboard")
        
    with c2:
        d1, d2 = st.slider("Date range",
                           min_value=view['Date'].min().date(),
                           max_value=view['Date'].max().date(),
                           value=(view['Date'].min().date(), view['Date'].max().date()))

    st.caption("Mean rainfall across all stations with rolling averages")

    view_rain = view[(view['Date'].dt.date >= d1) & (view['Date'].dt.date <= d2)]
    daily_rain = view_rain.groupby('Date')['Rainfall'].mean().sort_index()
    rolling_30 = daily_rain.rolling(30).mean()
    rolling_7 = daily_rain.rolling(7).mean()

    fig9 = make_subplots(rows=3, cols=1, shared_xaxes=True,
                         subplot_titles=("Daily Mean Rainfall",
                                         "30-day Rolling Mean",
                                         "7-day Rolling Mean"),
                         vertical_spacing=0.08)
    fig9.add_trace(px.line(daily_rain, color_discrete_sequence=['#2c3e50']).data[0], row=1, col=1)
    fig9.add_trace(px.line(rolling_30, color_discrete_sequence=['#e74c3c']).data[0], row=2, col=1)
    fig9.add_trace(px.line(rolling_7, color_discrete_sequence=['#e74e3c']).data[0], row=3, col=1)
    fig9.update_layout(height=700, showlegend=False)
    st.plotly_chart(fig9, width="stretch")  
  
               
# Prediction simulator
with tab_pred:
    st.subheader("Why XGBoost? (model choice)")
    st.markdown("""
    XGBoost was chosen over Logistic Regression / Linear SVC because:

    - It handles **mixed feature types** (numeric + one-hot) natively.
    - It captures **non-linear interactions** (e.g. humidity × pressure → rain)
      that a linear model cannot represent.
    - It has **built-in regularization** (`subsample`, `colsample_bytree`,
      `min_child_weight`) which controls overfitting on ~100K rows.
    - It trains **fast** and is **SHAP-friendly** via `TreeExplainer`, which gives
      exact, per-prediction explanations.

    The target is imbalanced (**77 % No / 23 % Yes**), so **PR-AUC** is the primary
    metric. On the chronological test split the tuned model reaches
    **PR-AUC = 0.7416, ROC-AUC = 0.8863, F1 = 0.6619**.
    """)
    
    st.subheader("Rain predictor")
    model = load_model()
    if model is None:
        st.warning(f"No trained model at `{MODEL_PATH.relative_to(ROOT)}`. "
                   "Ask Leonel for `xgboost.joblib`, or train it here.")
        if st.button("Train the model now (takes a few minutes)"):
            with st.spinner("Training XGBoost on 2007–2015 data…"):
                train_model(df)
            load_model.clear()
            st.rerun()
        st.stop()

    st.caption("Enter today's weather. Leave a box empty if it wasn't measured.")

    # Default values: median of each column; "Load a real day" overwrites them.
    if "pred_defaults" not in st.session_state:
        st.session_state.pred_defaults = None
    if st.button("🎲 Load a real day from the test period"):
        row = df[df["Date"] >= TEST_START].sample(1).iloc[0]
        st.session_state.pred_defaults = row
    real = st.session_state.pred_defaults

    def default(col):
        if real is not None:
            v = real[col]
            return None if pd.isna(v) else float(v)
        return float(df[col].median())

    def pick(options, col, fallback):
        v = real[col] if real is not None else fallback
        return options.index(v) if v in options else options.index(fallback)

    with st.form("predict"):
        c1, c2, c3, c4 = st.columns(4)
        loc = c1.selectbox("Location", all_locations, index=pick(all_locations, "Location", "Sydney"))
        date = c2.date_input("Date", value=real["Date"] if real is not None else pd.Timestamp("2016-11-23"))
        rain_today = c3.radio("Rain today?", ["No", "Yes"], horizontal=True,
                              index=pick(["No", "Yes"], "RainToday", "No"))
        rainfall = c4.number_input("Rainfall today (mm)", 0.0, 400.0, default("Rainfall") or 0.0)

        c1, c2, c3, c4 = st.columns(4)
        min_t = c1.number_input("Min temp (°C)", -10.0, 50.0, default("MinTemp"))
        max_t = c2.number_input("Max temp (°C)", -10.0, 50.0, default("MaxTemp"))
        t9 = c3.number_input("Temp 9am (°C)", -10.0, 50.0, default("Temp9am"))
        t3 = c4.number_input("Temp 3pm (°C)", -10.0, 50.0, default("Temp3pm"))

        c1, c2, c3, c4 = st.columns(4)
        h9 = c1.number_input("Humidity 9am (%)", 0.0, 100.0, default("Humidity9am"))
        h3 = c2.number_input("Humidity 3pm (%)", 0.0, 100.0, default("Humidity3pm"))
        p9 = c3.number_input("Pressure 9am (hPa)", 970.0, 1050.0, default("Pressure9am"))
        p3 = c4.number_input("Pressure 3pm (hPa)", 970.0, 1050.0, default("Pressure3pm"))

        c1, c2, c3, c4 = st.columns(4)
        gust = c1.number_input("Wind gust speed (km/h)", 0.0, 150.0, default("WindGustSpeed"))
        ws9 = c2.number_input("Wind speed 9am (km/h)", 0.0, 150.0, default("WindSpeed9am"))
        ws3 = c3.number_input("Wind speed 3pm (km/h)", 0.0, 150.0, default("WindSpeed3pm"))
        gust_dir = c4.selectbox("Wind gust direction", COMPASS, index=pick(COMPASS, "WindGustDir", "W"))

        c1, c2, c3, c4 = st.columns(4)
        dir9 = c1.selectbox("Wind direction 9am", COMPASS, index=pick(COMPASS, "WindDir9am", "N"))
        dir3 = c2.selectbox("Wind direction 3pm", COMPASS, index=pick(COMPASS, "WindDir3pm", "SE"))
        sun = c3.number_input("Sunshine (hours)", 0.0, 15.0, default("Sunshine"))
        evap = c4.number_input("Evaporation (mm)", 0.0, 150.0, default("Evaporation"))

        c1, c2, _, _ = st.columns(4)
        cl9 = c1.number_input("Cloud 9am (oktas, 0–8)", 0.0, 8.0, default("Cloud9am"), step=1.0)
        cl3 = c2.number_input("Cloud 3pm (oktas, 0–8)", 0.0, 8.0, default("Cloud3pm"), step=1.0)

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        date = pd.Timestamp(date)
        values = {
            "Rainfall": rainfall, "Evaporation": evap, "WindGustSpeed": gust,
            "WindSpeed9am": ws9, "WindSpeed3pm": ws3, "MinTemp": min_t, "MaxTemp": max_t,
            "Temp9am": t9, "Temp3pm": t3, "Pressure9am": p9, "Pressure3pm": p3,
            "Humidity9am": h9, "Humidity3pm": h3, "Sunshine": sun,
            "Cloud9am": cl9, "Cloud3pm": cl3, "Location": loc, "WindGustDir": gust_dir,
            "WindDir9am": dir9, "WindDir3pm": dir3, "RainToday": rain_today,
            "Month": date.month, "DayOfYear": date.dayofyear,
        }
        row = pd.DataFrame([values])[INPUT_COLS]
        num = [c for c in INPUT_COLS if c not in
               ("Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday")]
        row[num] = row[num].astype(float)  # empty boxes become NaN; the pipeline imputes them

        proba = float(model.predict_proba(row)[0, 1])
        r1, r2 = st.columns([1, 1])
        r1.metric("Chance of rain tomorrow", f"{proba:.0%}")
        r1.markdown("### 🌧️ Rain expected" if proba >= 0.5 else "### ☀️ No rain expected")
        r1.caption("Decision threshold: 50%")
        if real is not None:
            r1.caption(f"What actually happened: rain tomorrow = **{real['RainTomorrow']}**")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": RAIN_COLORS["Yes"]},
                   "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
        gauge.update_layout(height=260, margin=dict(t=20, b=10, l=30, r=30))
        r2.plotly_chart(gauge, width="stretch")


# Model info (Leonel's results)
with tab_model:
    st.subheader("Best model: XGBoost (tuned)")
    metrics_file = ROOT / "reports" / "test_metrics.csv"
    if metrics_file.exists():
        m = pd.read_csv(metrics_file).iloc[0]
        a, b, c = st.columns(3)
        a.metric("PR-AUC (test)", f"{m['pr_auc']:.3f}")
        b.metric("ROC-AUC (test)", f"{m['roc_auc']:.3f}")
        c.metric("F1 (test)", f"{m['f1']:.3f}")
    st.caption("Trained on 2007–2015, tested once on 2016–2017. "
               "Compared against Logistic Regression and LinearSVC.")
               
    st.markdown("""
    1. Cross-validation (5 chronological folds, mean ± std)

    | Model | PR-AUC | F1 |
    |---|---|---|
    | Logistic Regression | 0.702 ± 0.020 | 0.630 ± 0.015 |
    | LinearSVC | 0.702 ± 0.019 | 0.581 ± 0.020 |
    | **XGBoost (tuned)** | **0.759 ± 0.015** | **0.662 ± 0.017** |

    2. Test set (one-time evaluation)

    | Model | PR-AUC | ROC-AUC | F1 |
    |---|---|---|---|
    | **XGBoost (tuned)** | **0.7416** | **0.8863** | **0.6619** |
    """)
    figs = ROOT / "reports" / "figures"
    for name, title in [("importance_xgboost.png", "Top features"),
                        ("roc_pr_xgboost.png", "ROC and precision-recall curves"),
                        ("confusion_matrix_xgboost.png", "Confusion matrix")]:
        if (figs / name).exists():
            st.markdown(f"**{title}**")
            st.image(str(figs / name), width="stretch")
            

# ─── Tab 3: Assignment 4 — Interactive SHAP Analysis ────────────────────────
with tab_shap:
    st.header("Interactive SHAP Analysis")
    st.markdown("""
    This tab shows the **interactive SHAP visualizations**.
    All values are computed on the held-out **test set** (2016–2017) with the tuned
    XGBoost pipeline saved in `models/xgboost.joblib`.
    """)

    # ── Load / compute SHAP data ──────────────────────────────────────────
    @st.cache_resource
    def load_shap_data():
        npz_path = ROOT / "reports" / "shap_data.npz"
        if npz_path.exists():
            d = np.load(npz_path, allow_pickle=False)
            return d['shap_values'], d['X'], d['feature_names'], d['y']

        # Fallback: compute on the fly (first run may take ~10 s)
        import shap
        df = pd.read_csv(ROOT / "data" / "interim" / "test.csv", parse_dates=['Date'])
        df = add_date_features(df).dropna(subset=['RainTomorrow'])
        pre = pipe.named_steps['preprocess']
        X_all = pre.transform(df[INPUT_COLS])
        fn = pre.get_feature_names_out()
        n = min(3000, len(df))
        explainer = shap.TreeExplainer(pipe.named_steps['model'])
        sv = explainer.shap_values(X_all[:n])
        if isinstance(sv, list):
            sv = sv[1]
        y = df['RainTomorrow'].map({'Yes': 1, 'No': 0}).values[:n]
        return sv.astype(np.float32), X_all[:n].astype(np.float32), fn, y.astype(np.int8)

    try:
        shap_values, X_shap, feature_names, y_shap = load_shap_data()
    except Exception as e:
        st.error(f"Could not load SHAP data: {e}")
        st.stop()

    n_feat = len(feature_names)
    display_names = [n.split('__')[-1] for n in feature_names]
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Columns that were log1p-transformed → show on original scale
    LOG_BASES = {'Rainfall', 'Evaporation', 'WindGustSpeed',
                 'WindSpeed9am', 'WindSpeed3pm'}
    is_log_col = np.array([
        (n.startswith('skewed__') and n.split('__')[-1] in LOG_BASES)
        for n in feature_names])

    def feat_values(idx):
        """Feature values on the interpretable (original) scale."""
        v = X_shap[:, idx].astype(float)
        if is_log_col[idx]:
            v = np.expm1(v)
        return v

    def norm01(v):
        lo, hi = np.nanmin(v), np.nanmax(v)
        return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

    # ── Visualization 1: Interactive SHAP summary (beeswarm) ──────────────
    st.subheader("Visualization 1 — Interactive SHAP Summary Plot")
    st.markdown("""
    **What it shows:** each dot is one test-day prediction. The y-axis ranks
    features by mean |SHAP value| (global importance); the x-axis is the SHAP
    value — how far that feature pushed the prediction toward rain (right) or
    away from rain (left). Colour encodes the feature's value (blue = low,
    red = high, normalised per feature). Hover any point for exact values.

    **Inference:** `Humidity3pm` and `WindGustSpeed` dominate — high humidity
    pushes predictions strongly toward rain while high sunshine/sun exposure
    pushes them away. Features near the top with wide horizontal spread
    (e.g. pressure) act as "switches": low values → rain, high values → no rain.
    """)

    top_k = st.slider("Number of features to display", 5, 30, 15, key="sum_k")
    order = np.argsort(mean_abs_shap)[::-1][:top_k][::-1]  # top feature last→top of plot

    fig_sum = go.Figure()
    rng = np.random.default_rng(42)
    for rank, idx in enumerate(order):
        vals = feat_values(idx)
        jit = rng.uniform(-0.32, 0.32, size=len(shap_values))
        fig_sum.add_trace(go.Scatter(
            x=shap_values[:, idx],
            y=rank + jit,
            mode='markers',
            marker=dict(size=4, color=norm01(vals), colorscale='RdBu_r',
                        cmin=0, cmax=1, showscale=False,
                        colorbar=dict(title="feature value")),
            name=display_names[idx],
            customdata=np.column_stack([vals, shap_values[:, idx]]),
            hovertemplate=(f"{display_names[idx]}<br>"
                           "value: %{customdata[0]:.2f}<br>"
                           "SHAP: %{customdata[1]:.3f}<extra></extra>"),
        ))
    fig_sum.update_layout(
        height=max(420, 26 * top_k),
        xaxis_title="SHAP value (impact on rain probability)",
        yaxis=dict(tickmode='array',
                   tickvals=list(range(len(order))),
                   ticktext=[display_names[i] for i in order],
                   range=[-0.6, len(order) - 0.4]),
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_sum, use_container_width=True)
    st.caption("Features are on the original scale where applicable "
               "(log1p-transformed columns are shown after `expm1`).")

    # ── Visualization 2: Interactive SHAP dependence plot ─────────────────
    st.subheader("Visualization 2 — Interactive SHAP Dependence Plot")
    st.markdown("""
    **What it shows:** for a chosen feature (x-axis), each dot is one test-day;
    y is that feature's SHAP value (its isolated effect on the prediction) and
    colour encodes a second feature you pick — revealing **interactions**.

    **Inference:** pick `Humidity3pm` as x and `MaxTemp`/`Pressure9am` as colour.
    Above ~85 % humidity the SHAP value rises sharply toward +3 — and warm days
    (red) push it even higher, consistent with convective rainfall physics.
    With `Pressure9am` as colour, high humidity + **low** pressure (blue) gives
    the strongest rain signal: moist unstable air. Wind gust speed shows a
    weaker but monotone effect — calm days ≈ 0, storm-force gusts ≈ +2.5.
    """)

    # Options sorted by importance so the strongest features come first
    feat_options = sorted(range(n_feat), key=lambda i: -mean_abs_shap[i])
    opt_labels = {i: display_names[i] for i in feat_options}

    dep_cols = st.columns(2)
    with dep_cols[0]:
        x_choice = st.selectbox(
            "Feature (x-axis)", feat_options,
            index=feat_options.index(
                next(i for i, n in enumerate(feature_names)
                     if n.endswith('Humidity3pm'))),
            format_func=lambda i: opt_labels[i], key="dep_x")
    with dep_cols[1]:
        color_default = next(
            (i for i, n in enumerate(feature_names) if n.endswith('MaxTemp')),
            feat_options[1])
        c_choice = st.selectbox(
            "Colour by (interaction)", feat_options,
            index=feat_options.index(color_default),
            format_func=lambda i: opt_labels[i], key="dep_c")

    x_vals = feat_values(x_choice)
    c_vals_raw = feat_values(c_choice)
    fig_dep = go.Figure(go.Scatter(
        x=x_vals,
        y=shap_values[:, x_choice],
        mode='markers',
        marker=dict(size=5, color=norm01(c_vals_raw), colorscale='Viridis',
                    colorbar=dict(title=display_names[c_choice])),
        customdata=np.column_stack([x_vals, shap_values[:, x_choice], c_vals_raw]),
        hovertemplate=(f"{display_names[x_choice]}: %{{customdata[0]:.2f}}<br>"
                       "SHAP: %{customdata[1]:.3f}<br>"
                       f"{display_names[c_choice]}: %{{customdata[2]:.2f}}"
                       "<extra></extra>"),
    ))
    fig_dep.add_hline(y=0, line_dash='dash', line_color='grey', opacity=0.5)
    fig_dep.update_layout(
        height=480,
        xaxis_title=display_names[x_choice],
        yaxis_title=f"SHAP value — {display_names[x_choice]}",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_dep, use_container_width=True)

    # ── Visualization 3: Interactive global feature importance ────────────
    st.subheader("Visualization 3 — Interactive Global Feature Importance")
    st.markdown("""
    **What it shows:** mean |SHAP value| per feature — the average magnitude of
    each feature's contribution across all test predictions. Hover for exact
    values; the ranking is stable because it aggregates 4,000 predictions.

    **Inference:** 
    Humidity and Pressure dominate because they are direct measures of the two
    ingredients of rain; wind and sunshine act as
    secondary modulating signals. Date/location features rank lower, meaning
    the model relies mostly on same-day weather rather than season or city.
    """)

    imp_n = st.slider("Top N features", 5, 40, 15, key="imp_n")
    imp_order = np.argsort(mean_abs_shap)[::-1][:imp_n][::-1]
    fig_imp = go.Figure(go.Bar(
        x=mean_abs_shap[imp_order],
        y=[display_names[i] for i in imp_order],
        orientation='h',
        marker_color='#2c3e50',
        customdata=mean_abs_shap[imp_order],
        hovertemplate="%{y}<br>mean |SHAP|: %{customdata:.4f}<extra></extra>",
    ))
    fig_imp.update_layout(
        height=max(380, 24 * imp_n),
        xaxis_title="Mean |SHAP value|",
        yaxis=dict(autorange='reversed'),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("""
    ---
    **Summary of inference:** XGBoost's non-linearity is essential — the
    dependence and interaction views show threshold and combined effects
    (humidity × temperature, humidity × pressure) that a linear model such as
    Logistic Regression cannot capture. Humidity3pm is the strongest
    current-condition predictor, WindGustSpeed is secondary, and pressure acts
    as a bimodal switch (low → rain, high → no rain).
    """)
