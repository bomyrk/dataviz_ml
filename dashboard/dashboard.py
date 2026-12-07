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
from src.modeling.preprocessing import INPUT_COLS  # the model's input columns

MODEL_PATH = ROOT / "models" / "xgboost.joblib"
DATA_PATHS = [ROOT / "data" / "weather_clean.csv",      # cleaned data file
              ROOT / "data" / "raw" / "weatherAUS.csv"]  # raw Kaggle file

RAIN_COLORS = {"Yes": "#2a78d6", "No": "#eb6834"}  # blue = rain, orange = dry
SEASON_COLORS = {"Summer": "#e76f51", "Autumn": "#f4a261", "Winter": "#2a78d6", "Spring": "#2a9d8f"}
TEST_START = "2016-01-01"                           # chronological test split

NUM_COLS = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
            "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
            "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
            "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm"]
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASONS = {12: "Summer", 1: "Summer", 2: "Summer", 3: "Autumn", 4: "Autumn", 5: "Autumn",
           6: "Winter", 7: "Winter", 8: "Winter", 9: "Spring", 10: "Spring", 11: "Spring"}
SEASON_ORDER = ["Summer", "Autumn", "Winter", "Spring"]
MAJOR_CITIES = ["Sydney", "Melbourne", "Brisbane", "Perth", "Adelaide"]

COORDS = {  # approximate (lat, lon) of each station
    "Albury": (-36.08, 146.92), "BadgerysCreek": (-33.88, 150.74), "Cobar": (-31.50, 145.83),
    "CoffsHarbour": (-30.30, 153.11), "Moree": (-29.46, 149.84), "Newcastle": (-32.93, 151.78),
    "NorahHead": (-33.28, 151.57), "NorfolkIsland": (-29.04, 167.95), "Penrith": (-33.75, 150.69),
    "Richmond": (-33.60, 150.75), "Sydney": (-33.87, 151.21), "SydneyAirport": (-33.94, 151.17),
    "WaggaWagga": (-35.12, 147.37), "Williamtown": (-32.80, 151.84), "Wollongong": (-34.43, 150.89),
    "Canberra": (-35.28, 149.13), "Tuggeranong": (-35.42, 149.09), "MountGinini": (-35.53, 148.77),
    "Ballarat": (-37.56, 143.85), "Bendigo": (-36.76, 144.28), "Sale": (-38.10, 147.07),
    "MelbourneAirport": (-37.67, 144.84), "Melbourne": (-37.81, 144.96), "Mildura": (-34.19, 142.16),
    "Nhil": (-36.33, 141.65), "Portland": (-38.35, 141.60), "Watsonia": (-37.71, 145.08),
    "Dartmoor": (-37.92, 141.28), "Brisbane": (-27.47, 153.03), "Cairns": (-16.92, 145.77),
    "GoldCoast": (-28.02, 153.40), "Townsville": (-19.26, 146.82), "Adelaide": (-34.93, 138.60),
    "MountGambier": (-37.83, 140.78), "Nuriootpa": (-34.47, 138.99), "Woomera": (-31.20, 136.82),
    "Albany": (-35.02, 117.88), "Witchcliffe": (-34.03, 115.10), "PearceRAAF": (-31.67, 116.02),
    "PerthAirport": (-31.94, 115.97), "Perth": (-31.95, 115.86), "SalmonGums": (-32.98, 121.64),
    "Walpole": (-34.98, 116.73), "Hobart": (-42.88, 147.33), "Launceston": (-41.44, 147.14),
    "AliceSprings": (-23.70, 133.88), "Darwin": (-12.46, 130.84), "Katherine": (-14.47, 132.26),
    "Uluru": (-25.34, 131.04)}

# Results recorded by the data preparation notebook (preprocessing_summary.json)
RAW_ROWS = 145460
VALIDATION_CHECKS = {
    "Duplicate rows": 0, "Duplicate date + location": 0, "MinTemp above MaxTemp": 0,
    "Negative rainfall": 0, "Humidity outside 0-100": 0, "Humidity exactly 0 (set to missing)": 5,
    "Cloud above 8 oktas (set to missing)": 3, "Wind speed above gust speed (kept)": 5,
    "RainToday disagrees with Rainfall": 0}
SMOTE_ROWS = 154442
IMBALANCE_CHECK = {
    "No resampling":          {"ROC-AUC": 0.8693, "Precision": 0.7337, "Recall": 0.5186, "F1": 0.6077},
    "Balanced class weights": {"ROC-AUC": 0.8700, "Precision": 0.5240, "Recall": 0.7754, "F1": 0.6254},
    "SMOTENC":                {"ROC-AUC": 0.8682, "Precision": 0.5286, "Recall": 0.7687, "F1": 0.6264}}

st.set_page_config(page_title="Rain Tomorrow Dashboard", page_icon="🌧️", layout="wide")


# Data and model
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
    df["Season"] = df["Month"].map(SEASONS)
    df["RainTomorrowFlag"] = (df["RainTomorrow"] == "Yes").astype(int)
    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def train_model(df):
    """Rebuild the tuned XGBoost pipeline on pre-2016 data and save it."""
    from src.modeling.model_dispatcher import get_models
    pipe = get_models()["xgboost"]
    fit = df[df["Date"] < TEST_START]
    pipe.fit(fit[INPUT_COLS], fit["RainTomorrowFlag"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)


def model_missing_message():
    st.warning(f"No trained model at `{MODEL_PATH.relative_to(ROOT)}`. Train it once here.")
    if st.button("Train the model now (takes about a minute)", key=f"train_{st.session_state.get('_tk', 0)}"):
        with st.spinner("Training XGBoost on 2007–2015 data…"):
            train_model(df)
        load_model.clear()
        st.rerun()


@st.cache_data
def test_predictions(_model, df):
    test = df[df["Date"] >= TEST_START]
    return test["RainTomorrowFlag"].to_numpy(), _model.predict_proba(test[INPUT_COLS])[:, 1]


MODEL_NAMES = {"logistic_regression": "Logistic Regression", "linear_svc": "LinearSVC", "xgboost": "XGBoost"}


@st.cache_resource
def compare_models(_xgb, df):
    """Train the two baseline models with the same code as XGBoost and score all three on 2016–2017."""
    from src.modeling.model_dispatcher import get_models
    from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                                 precision_score, recall_score, f1_score)
    train, test = df[df["Date"] < TEST_START], df[df["Date"] >= TEST_START]
    y = test["RainTomorrowFlag"].to_numpy()
    out, curves = {}, {}
    for key, name in MODEL_NAMES.items():
        if key == "xgboost":
            pipe = _xgb
            score = pipe.predict_proba(test[INPUT_COLS])[:, 1]
        else:
            pipe = get_models()[key].fit(train[INPUT_COLS], train["RainTomorrowFlag"])
            score = pipe.decision_function(test[INPUT_COLS])  # LinearSVC has no probabilities
        pred = pipe.predict(test[INPUT_COLS])
        out[name] = {"ROC-AUC": roc_auc_score(y, score), "PR-AUC": average_precision_score(y, score),
                     "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
                     "Recall": recall_score(y, pred), "F1": f1_score(y, pred)}
        curves[name] = score
    return pd.DataFrame(out).T, curves, y


def tuning_scores():
    """Best cross-validation PR-AUC found while tuning each model (reports/tuned_*.json)."""
    import json
    rows = []
    for key, name in MODEL_NAMES.items():
        f = ROOT / "reports" / f"tuned_{key}.json"
        if f.exists():
            rows.append({"Model": name, "Cross-validation PR-AUC": json.loads(f.read_text())["best_value"]})
    return pd.DataFrame(rows)


@st.cache_resource
def maxtemp_models(df):
    """Predict MaxTemp from MinTemp, Humidity3pm, Sunshine and Pressure3pm (80/20 split)."""
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    feats = ["MinTemp", "Humidity3pm", "Sunshine", "Pressure3pm"]
    reg = df.dropna(subset=["MaxTemp"])
    tr, te = train_test_split(reg, test_size=0.2, random_state=42)
    loc_med = tr.groupby(["Location", "Month"])[feats].median().reset_index()
    glob_med = tr[feats].median()

    def impute(d):  # median of the same location and month, learned from training data only
        m = d[["Location", "Month"]].merge(loc_med, on=["Location", "Month"], how="left")
        out = d.copy()
        for f in feats:
            out[f] = out[f].fillna(pd.Series(m[f].values, index=d.index)).fillna(glob_med[f])
        return out

    tr, te = impute(tr), impute(te)
    models = {"Linear Regression": LinearRegression(),
              "Gradient Boosting": HistGradientBoostingRegressor(random_state=42)}
    scores, preds = {}, {}
    for name, m in models.items():
        m.fit(tr[feats], tr["MaxTemp"])
        p = m.predict(te[feats])
        preds[name] = p
        scores[name] = {"R²": r2_score(te["MaxTemp"], p),
                        "RMSE (°C)": mean_squared_error(te["MaxTemp"], p) ** 0.5,
                        "MAE (°C)": mean_absolute_error(te["MaxTemp"], p)}
    coefs = pd.Series(models["Linear Regression"].coef_, index=feats)
    return te[["Location", "Date", "MaxTemp"]].assign(**{k: v for k, v in preds.items()}), scores, coefs


@st.cache_data
def location_profiles(df):
    """One row per location: its climate profile."""
    g = df.groupby("Location")
    return pd.DataFrame({
        "Avg temperature (°C)": ((df["MinTemp"] + df["MaxTemp"]) / 2).groupby(df["Location"]).mean(),
        "Annual rainfall (mm)": g["Rainfall"].mean() * 365,
        "Humidity (%)": df[["Humidity9am", "Humidity3pm"]].mean(axis=1).groupby(df["Location"]).mean(),
        "Sunshine (hours)": g["Sunshine"].mean(),
        "Wind speed (km/h)": df[["WindGustSpeed", "WindSpeed9am", "WindSpeed3pm"]].mean(axis=1)
                             .groupby(df["Location"]).mean(),
    })


def add_coords(t, col="Location"):
    t = t.copy()
    t["lat"] = t[col].map(lambda l: COORDS.get(l, (np.nan, np.nan))[0])
    t["lon"] = t[col].map(lambda l: COORDS.get(l, (np.nan, np.nan))[1])
    return t


def australia_map(fig):
    """Lat/lon scatter laid out like a map (works offline). Norfolk Island is left off the view."""
    fig.update_xaxes(range=[112, 156], title="Longitude", showgrid=False, constrain="domain")
    fig.update_yaxes(range=[-44, -10], title="Latitude", showgrid=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="#dbe9f6")
    return fig


df = load_data()
if df is None:
    st.error("Dataset not found. Put the cleaned `weather_clean.csv` in `data/` "
             "(or the Kaggle `weatherAUS.csv` in `data/raw/`).")
    st.stop()


# Sidebar filters (apply to the exploration and rain pattern charts)
st.sidebar.header("Filters")
all_locations = sorted(df["Location"].unique())
locations = st.sidebar.multiselect("Locations", all_locations, placeholder="All locations")
years = st.sidebar.slider("Years", int(df["Year"].min()), int(df["Year"].max()),
                          (int(df["Year"].min()), int(df["Year"].max())))
months = st.sidebar.multiselect("Months", list(range(1, 13)), format_func=lambda m: MONTHS[m - 1],
                                placeholder="All months")

view = df[df["Year"].between(*years)]
if locations:
    view = view[view["Location"].isin(locations)]
if months:
    view = view[view["Month"].isin(months)]

st.sidebar.caption(f"{len(view):,} of {len(df):,} days selected")
st.sidebar.caption("Filters apply to the Data Exploration and Rain Patterns tabs.")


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

tab_prep, tab_eda, tab_rain, tab9, tab_pred, tab_model, tab_shap = st.tabs([
    "🧹 Data Preparation", "🔎 Data Exploration", "🌧️ Rain Patterns", "📈 Rain over time",
    "🔮 Rain Predictor", "📊 Model Performance", "🧠 SHAP Interaction"])


# ═══ DATA PREPARATION ═══════════════════════════════════════════════════════
with tab_prep:
    st.subheader("How the raw data was checked and cleaned")
    st.caption("These charts use the full dataset, so the sidebar filters do not apply here.")

    a, b, c, d = st.columns(4)
    a.metric("Raw rows", f"{RAW_ROWS:,}")
    b.metric("Rows with no RainTomorrow (dropped)", f"{RAW_ROWS - len(df):,}")
    c.metric("Clean rows", f"{len(df):,}")
    d.metric("Locations", df["Location"].nunique())

    p1, p2, p3, p4 = st.tabs(["Validation checks", "Missing values", "Outliers", "Split and class balance"])

    with p1:
        checks = pd.DataFrame({"Check": list(VALIDATION_CHECKS), "Rows or values": list(VALIDATION_CHECKS.values())})
        checks["Result"] = np.where(checks["Rows or values"] == 0, "✅ Passed", "⚠️ Fixed or noted")
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption("Every check passed except 13 sensor errors out of 145,460 rows. Impossible humidity "
                   "and cloud readings were set to missing, and wind readings were kept because the "
                   "correct value is unknown.")

    with p2:
        c1, c2 = st.columns([1, 2])
        miss_loc = c1.selectbox("Location", ["All locations"] + all_locations, key="miss_loc")
        sub = df if miss_loc == "All locations" else df[df["Location"] == miss_loc]
        cols = NUM_COLS + ["WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
        miss = pd.DataFrame({"Column": cols, "Missing (%)": [sub[c].isna().mean() * 100 for c in cols]})
        if miss_loc == "All locations":
            miss["Locations with no data"] = [int(df.groupby("Location")[c].apply(lambda s: s.isna().all()).sum())
                                              for c in cols]
        miss = miss.sort_values("Missing (%)")
        only = c2.checkbox("Show only columns with missing values", value=True)
        if only:
            miss = miss[miss["Missing (%)"] > 0]
        fig = px.bar(miss, x="Missing (%)", y="Column", orientation="h",
                     hover_data=[c for c in miss.columns if c not in ("Column",)])
        fig.update_traces(marker_color="#eb6834")
        fig.update_layout(height=520, xaxis_range=[0, 100], yaxis_title=None)
        st.plotly_chart(fig, width="stretch")
        st.caption("Sunshine, Evaporation and Cloud are missing for 40–48% of days because 12 to 19 "
                   "stations never measured them. Missing numbers were filled with the training median "
                   "and flagged, and missing wind directions became 'Unknown'.")

    with p3:
        c1, c2 = st.columns([1, 2])
        out_col = c1.selectbox("Measurement", [c for c in NUM_COLS if c != "Rainfall"] + ["Rainfall"],
                               index=NUM_COLS.index("WindGustSpeed") - 1, key="out_col")
        train = df[df["split"] == "train"] if "split" in df.columns else df
        s = train[out_col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        below, above = int((s < lo).sum()), int((s > hi).sum())

        if out_col == "Rainfall":
            show_log = c2.radio("Scale", ["Original (mm)", "After log(1 + x)"], horizontal=True)
            vals = np.log1p(s) if show_log != "Original (mm)" else s
            fig = px.histogram(vals, nbins=60)
            fig.update_traces(marker_color="#2a78d6")
            fig.update_layout(height=420, showlegend=False, xaxis_title=show_log, yaxis_title="Days")
            st.plotly_chart(fig, width="stretch")
            st.caption("About 63% of days have no rain, so capping would erase the difference between "
                       "light rain and a storm. Rainfall was log-transformed instead, which pulls in the "
                       "long tail.")
        else:
            fig = go.Figure(go.Box(x=s.sample(min(20000, len(s)), random_state=1), name=out_col,
                                   marker_color="#2a78d6", boxpoints="outliers", orientation="h"))
            for v, label in [(lo, "Lower cap"), (hi, "Upper cap")]:
                fig.add_vline(x=v, line_dash="dash", line_color="#eb6834",
                              annotation_text=f"{label}: {v:.1f}", annotation_position="top")
            fig.update_layout(height=360, showlegend=False, xaxis_title=out_col)
            st.plotly_chart(fig, width="stretch")
            m1, m2, m3 = st.columns(3)
            m1.metric("Below lower cap", f"{below:,}")
            m2.metric("Above upper cap", f"{above:,}")
            m3.metric("Share capped", f"{(below + above) / len(train):.2%}")
            st.caption("Outliers were capped at 1.5 × IQR using limits learned from the training set only. "
                       "Extreme values are kept at the limit rather than removed.")

    with p4:
        c1, c2 = st.columns(2)
        if "split" in df.columns:
            sp = (df.groupby("split")["RainTomorrowFlag"].agg(rows="count", rate="mean")
                  .reindex(["train", "val", "test"]).reset_index())
            sp["split"] = sp["split"].map({"train": "Train", "val": "Validation", "test": "Test"})
            sp = pd.concat([sp, pd.DataFrame([{"split": "Train after SMOTE", "rows": SMOTE_ROWS, "rate": 0.5}])])
            sp["Rain"] = sp["rows"] * sp["rate"]
            sp["No rain"] = sp["rows"] - sp["Rain"]
            long = sp.melt(id_vars="split", value_vars=["No rain", "Rain"], var_name="Outcome", value_name="Days")
            fig = px.bar(long, x="split", y="Days", color="Outcome", barmode="stack",
                         color_discrete_map={"Rain": RAIN_COLORS["Yes"], "No rain": RAIN_COLORS["No"]})
            fig.update_layout(height=420, xaxis_title=None, title="Stratified 70/15/15 split")
            c1.plotly_chart(fig, width="stretch")

        imb = pd.DataFrame(IMBALANCE_CHECK).T.reset_index(names="Approach")
        metric_pick = c2.multiselect("Metrics", ["ROC-AUC", "Precision", "Recall", "F1"],
                                     default=["Precision", "Recall", "F1"])
        long = imb.melt(id_vars="Approach", value_vars=metric_pick, var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="Approach", barmode="group", text_auto=".2f",
                     color_discrete_sequence=["#9aa5b1", "#2a78d6", "#2a9d8f"])
        fig.update_layout(height=420, yaxis_range=[0, 1], title="Handling class imbalance (validation set)")
        c2.plotly_chart(fig, width="stretch")
        st.caption("All three sets keep the same 22.4% rain rate. Balancing the classes raised recall "
                   "from 52% to about 77%, so far fewer rainy days are missed. SMOTE gave no real gain "
                   "over class weights, so class weights were recommended.")


# ═══ DATA EXPLORATION ═══════════════════════════════════════════════════════
with tab_eda:
    e1, e2, e3, e4, e5, e6, e7 = st.tabs([
        "Rainy vs dry days", "Rainfall by location", "Temperature trends", "Seasonal patterns",
        "Climate zones", "Records", "Predicting max temperature"])

    with e1:
        c1, c2 = st.columns([1, 1])
        counts = view["RainTomorrow"].value_counts().reindex(["No", "Yes"]).fillna(0)
        fig = px.pie(names=["No rain tomorrow", "Rain tomorrow"], values=counts.values, hole=0.5,
                     color=["No rain tomorrow", "Rain tomorrow"],
                     color_discrete_map={"No rain tomorrow": RAIN_COLORS["No"], "Rain tomorrow": RAIN_COLORS["Yes"]})
        fig.update_traces(textinfo="percent+label", pull=[0, 0.05])
        fig.update_layout(height=420, showlegend=False, title="Share of days followed by rain")
        c1.plotly_chart(fig, width="stretch")

        split_by = c2.selectbox("Compare across", ["Season", "Year", "Month"], key="split_by")
        r = view.groupby(split_by)["RainTomorrowFlag"].mean().reset_index()
        if split_by == "Season":
            r[split_by] = pd.Categorical(r[split_by], SEASON_ORDER, ordered=True)
            r = r.sort_values(split_by)
        elif split_by == "Month":
            r[split_by] = r[split_by].map(lambda m: MONTHS[m - 1])
        fig = px.bar(r, x=split_by, y="RainTomorrowFlag", labels={"RainTomorrowFlag": "Rain-tomorrow rate"})
        fig.update_traces(marker_color=RAIN_COLORS["Yes"])
        fig.update_layout(height=420, yaxis_tickformat=".0%")
        fig.update_xaxes(type="category")
        c2.plotly_chart(fig, width="stretch")
        st.caption("Rain is the less common outcome, so a model could look accurate just by always "
                   "guessing 'no rain'. That is why the rain model is judged on recall, F1 and ROC-AUC "
                   "rather than accuracy alone.")

    with e2:
        measures = {"Average annual rainfall (mm)": ("Rainfall", lambda s: s.mean() * 365),
                    "Rain-tomorrow rate (%)": ("RainTomorrowFlag", lambda s: s.mean() * 100),
                    "Average max temperature (°C)": ("MaxTemp", "mean"),
                    "Average sunshine (hours)": ("Sunshine", "mean"),
                    "Average 3pm humidity (%)": ("Humidity3pm", "mean")}
        c1, c2 = st.columns([2, 1])
        mname = c1.selectbox("Measure", list(measures), key="loc_measure")
        top_n = c2.slider("Locations in ranking", 5, 49, 15, key="loc_top")
        col, fn = measures[mname]
        by_loc = view.groupby("Location")[col].agg(fn).rename(mname).reset_index().dropna()
        by_loc = add_coords(by_loc)

        c1, c2 = st.columns([3, 2])
        fig = px.scatter(by_loc, x="lon", y="lat", size=by_loc[mname].clip(lower=0) + 1e-6,
                         color=mname, hover_name="Location", color_continuous_scale="YlGnBu",
                         size_max=28, hover_data={"lon": False, "lat": False, mname: ":.1f"})
        c1.plotly_chart(australia_map(fig), width="stretch")
        rank = by_loc.nlargest(top_n, mname).sort_values(mname)
        fig = px.bar(rank, x=mname, y="Location", orientation="h", color=mname,
                     color_continuous_scale="YlGnBu")
        fig.update_layout(height=520, coloraxis_showscale=False, yaxis_title=None)
        c2.plotly_chart(fig, width="stretch")
        st.caption("Rainfall differs hugely across Australia. Cairns gets about 2,100 mm a year and "
                   "Woomera about 180 mm, nearly 12 times less. The wet places are the tropical north "
                   "and the east coast, and the dry places are the inland desert.")

    with e3:
        c1, c2, c3 = st.columns([2, 1, 1])
        cities = c1.multiselect("Cities", all_locations, default=MAJOR_CITIES, key="trend_cities")
        tmeasure = c2.selectbox("Measure", ["MaxTemp", "MinTemp", "Temp3pm", "Humidity3pm", "Rainfall"],
                                key="trend_measure")
        freq = c3.radio("Average per", ["Month", "Year"], horizontal=True, key="trend_freq")
        sub = df[df["Location"].isin(cities) & df["Year"].between(*years)]
        if sub.empty:
            st.info("Pick at least one city.")
        else:
            t = (sub.groupby(["Location", pd.Grouper(key="Date", freq="MS" if freq == "Month" else "YS")])
                 [tmeasure].mean().reset_index())
            fig = px.line(t, x="Date", y=tmeasure, color="Location", markers=(freq == "Year"))
            fig.update_layout(height=480, yaxis_title=f"Average {tmeasure}", legend_title=None)
            st.plotly_chart(fig, width="stretch")
            summary = sub.groupby("Location")[tmeasure].agg(["mean", "min", "max"]).round(1)
            st.dataframe(summary.rename(columns={"mean": "Average", "min": "Lowest day", "max": "Highest day"}),
                         width="stretch")
        st.caption("Every city peaks in December–February and dips in June–August, repeating each "
                   "year. Brisbane is the warmest of the major cities and Melbourne the coolest, while "
                   "Adelaide has the biggest gap between summer and winter.")

    with e4:
        c1, c2 = st.columns([2, 1])
        scities = c1.multiselect("Cities", all_locations, default=MAJOR_CITIES, key="season_cities")
        smeasures = {"Average daily rainfall (mm)": "Rainfall", "Rain-tomorrow rate": "RainTomorrowFlag",
                     "Average max temperature (°C)": "MaxTemp", "Average 3pm humidity (%)": "Humidity3pm"}
        smname = c2.selectbox("Measure", list(smeasures), key="season_measure")
        sub = df[df["Location"].isin(scities) & df["Year"].between(*years)]
        if sub.empty:
            st.info("Pick at least one city.")
        else:
            seas = sub.groupby(["Location", "Season"])[smeasures[smname]].mean().reset_index()
            fig = px.bar(seas, y="Location", x=smeasures[smname], color="Season", orientation="h",
                         barmode="group", category_orders={"Season": SEASON_ORDER, "Location": scities},
                         color_discrete_map=SEASON_COLORS, labels={smeasures[smname]: smname})
            fig.update_layout(height=max(380, 90 * len(scities)), yaxis_title=None)
            if smname == "Rain-tomorrow rate":
                fig.update_layout(xaxis_tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
        st.caption("The rainy season depends on where you are. Brisbane is wettest in summer, Perth and "
                   "Adelaide are wettest in winter and dry in summer, and Sydney and Melbourne get rain "
                   "fairly evenly through the year.")

    with e5:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import silhouette_score

        prof = location_profiles(df)
        c1, c2 = st.columns([2, 1])
        feats = c1.multiselect("Climate features used for grouping", list(prof.columns),
                               default=list(prof.columns), key="zone_feats")
        k = c2.slider("Number of climate zones", 2, 6, 4, key="zone_k")
        if len(feats) < 2:
            st.info("Pick at least two features.")
        else:
            X = prof[feats].fillna(prof[feats].median())
            Z = StandardScaler().fit_transform(X)
            labels = KMeans(k, n_init=10, random_state=42).fit_predict(Z)
            zones = add_coords(prof.assign(Zone=[f"Zone {l + 1}" for l in labels]).reset_index(names="Location"))
            st.metric("Silhouette score (higher = better-separated zones)", f"{silhouette_score(Z, labels):.3f}")

            c1, c2 = st.columns([3, 2])
            fig = px.scatter(zones, x="lon", y="lat", color="Zone", symbol="Zone",
                                 hover_name="Location", hover_data={f: ":.1f" for f in feats} | {"lat": False, "lon": False},
                                 category_orders={"Zone": sorted(zones["Zone"].unique())})
            fig.update_traces(marker_size=13, marker_line=dict(width=1, color="white"))
            c1.plotly_chart(australia_map(fig), width="stretch")
            xf = c2.selectbox("X axis", list(prof.columns), index=0, key="zone_x")
            yf = c2.selectbox("Y axis", list(prof.columns), index=1, key="zone_y")
            fig = px.scatter(zones, x=xf, y=yf, color="Zone", symbol="Zone", hover_name="Location",
                             category_orders={"Zone": sorted(zones["Zone"].unique())})
            fig.update_traces(marker_size=11)
            fig.update_layout(height=400)
            c2.plotly_chart(fig, width="stretch")
            st.dataframe(zones.groupby("Zone")[feats].mean().round(1)
                         .assign(Locations=zones.groupby("Zone")["Location"].apply(lambda s: ", ".join(s))),
                         width="stretch")
        st.caption("With 4 zones the locations split into a cool, moderately wet south-east, a dry and "
                   "sunny interior and west, a warm and very wet tropical north and east coast, and a "
                   "mild zone with calm winds. The zones largely follow geography.")

    with e6:
        records = {"Hottest days (max temperature, °C)": ("MaxTemp", False),
                   "Coldest nights (min temperature, °C)": ("MinTemp", True),
                   "Wettest days (rainfall, mm)": ("Rainfall", False),
                   "Strongest wind gusts (km/h)": ("WindGustSpeed", False)}
        c1, c2 = st.columns([2, 1])
        rname = c1.selectbox("Record", list(records), key="rec_name")
        rn = c2.slider("Show top", 3, 15, 5, key="rec_n")
        rcol, asc = records[rname]
        best_day = view.loc[view[rcol].idxmin() if asc else view[rcol].idxmax()]
        annual = (view.groupby("Location")["Rainfall"].mean() * 365)

        m1, m2 = st.columns(2)
        m1.metric("Wettest location (average per year)", annual.idxmax(), f"{annual.max():,.0f} mm a year",
                  delta_color="off")
        single = {"MaxTemp": "Hottest day recorded (°C)", "MinTemp": "Coldest night recorded (°C)",
                  "Rainfall": "Wettest day recorded (mm)", "WindGustSpeed": "Strongest gust recorded (km/h)"}
        m2.metric(single[rcol], f"{best_day[rcol]:.1f}",
                  f"{best_day['Location']}, {best_day['Date']:%d %b %Y}", delta_color="off")

        per_loc = (view.groupby("Location")[rcol].min() if asc else view.groupby("Location")[rcol].max())
        top = (per_loc.nsmallest(rn) if asc else per_loc.nlargest(rn)).reset_index()
        top["Record holder"] = top["Location"] == best_day["Location"]
        fig = px.bar(top.iloc[::-1], x=rcol, y="Location", orientation="h", color="Record holder",
                     color_discrete_map={True: "#d1495b", False: "#b0bec5"}, text=rcol)
        fig.update_layout(height=max(300, 45 * rn), showlegend=False, yaxis_title=None,
                          title=f"Top {rn} locations by their single most extreme day")
        st.plotly_chart(fig, width="stretch")
        st.caption("Across all the data, Cairns is the wettest location at about 2,100 mm a year, and "
                   "the hottest day was 48.1°C in Woomera on 25 January 2011, from two opposite "
                   "climates. The records update with the sidebar filters.")

    with e7:
        res, scores, coefs = maxtemp_models(df)
        sc = pd.DataFrame(scores).T.round(3)
        c1, c2 = st.columns([1, 2])
        c1.markdown("**Model scores on the 20% test set**")
        c1.dataframe(sc, width="stretch")
        mpick = c1.radio("Model to plot", list(scores), index=1, key="mt_model")
        mloc = c1.selectbox("Location", ["All locations"] + all_locations, key="mt_loc")
        pts = res if mloc == "All locations" else res[res["Location"] == mloc]
        pts = pts.sample(min(3000, len(pts)), random_state=1)

        fig = px.scatter(pts, x="MaxTemp", y=mpick, opacity=0.4, hover_data=["Location", "Date"],
                         labels={"MaxTemp": "Actual max temperature (°C)", mpick: "Predicted (°C)"})
        lim = [pts["MaxTemp"].min(), pts["MaxTemp"].max()]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="gray"),
                                 name="Perfect prediction"))
        fig.update_traces(marker=dict(color="#2a78d6"), selector=dict(mode="markers"))
        fig.update_layout(height=420, title="Actual vs predicted")
        c2.plotly_chart(fig, width="stretch")

        c1, c2 = st.columns(2)
        fig = px.histogram(pts["MaxTemp"] - pts[mpick], nbins=50,
                           labels={"value": "Error: actual − predicted (°C)"})
        fig.update_traces(marker_color="#2a9d8f")
        fig.update_layout(height=340, showlegend=False, title="Prediction errors", yaxis_title="Days")
        c1.plotly_chart(fig, width="stretch")
        cf = coefs.sort_values().reset_index()
        cf.columns = ["Feature", "Change in MaxTemp per unit (°C)"]
        fig = px.bar(cf, x="Change in MaxTemp per unit (°C)", y="Feature", orientation="h",
                     color=cf["Change in MaxTemp per unit (°C)"] > 0,
                     color_discrete_map={True: "#e76f51", False: "#2a78d6"})
        fig.update_layout(height=340, showlegend=False, yaxis_title=None,
                          title="Linear Regression coefficients")
        c2.plotly_chart(fig, width="stretch")
        st.caption("A day's maximum temperature can be predicted to within about 2–3°C from the night's "
                   "minimum temperature, sunshine, humidity and pressure. Warmer nights and more sunshine "
                   "mean a hotter day, and higher humidity a slightly cooler one. Gradient Boosting is a "
                   "little more accurate than Linear Regression.")


# ═══ RAIN PATTERNS ══════════════════════════════════════════════════════════
with tab_rain:
    r1, r2, r3 = st.tabs(["Interactive scatter", "Rain rate by group", "Distribution with a slider"])

    with r1:
        st.subheader("How two of today's measurements relate to rain tomorrow")
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("X axis", NUM_COLS, index=NUM_COLS.index("Humidity3pm"))
        y_col = c2.selectbox("Y axis", NUM_COLS, index=NUM_COLS.index("Pressure3pm"))
        n_points = c3.slider("Points to show", 1000, 10000, 4000, 1000)

        pts = view.dropna(subset=[x_col, y_col])
        pts = pts.sample(min(n_points, len(pts)), random_state=42)
        fig = px.scatter(pts, x=x_col, y=y_col, color="RainTomorrow",
                         color_discrete_map=RAIN_COLORS, opacity=0.6,
                         category_orders={"RainTomorrow": ["No", "Yes"]},
                         hover_data=["Location", "Date"])
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
        fig.update_layout(legend_title_text="Rain tomorrow", height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption("Rainy days next day cluster at high afternoon humidity and low pressure. "
                   "Drag to zoom, double-click to reset, click the legend to hide a group.")

    with r2:
        st.subheader("Rain-tomorrow rate by category")
        group_options = {"Cloud cover at 3pm (oktas)": "Cloud3pm", "Rain today": "RainToday",
                         "Month": "Month", "Wind gust direction": "WindGustDir", "Location": "Location"}
        c1, c2 = st.columns([1, 2])
        group_label = c1.selectbox("Group by", list(group_options))
        group_col = group_options[group_label]

        rates = (view.dropna(subset=[group_col]).groupby(group_col)["RainTomorrowFlag"]
                 .agg(rate="mean", days="count").reset_index())
        if group_col == "Month":
            rates[group_col] = rates[group_col].map(lambda m: MONTHS[int(m) - 1])
        elif group_col == "Cloud3pm":
            rates[group_col] = rates[group_col].astype(int).astype(str)
        elif group_col == "WindGustDir":
            rates[group_col] = pd.Categorical(rates[group_col], COMPASS, ordered=True)
            rates = rates.sort_values(group_col)
        rates[group_col] = rates[group_col].astype(str)

        keep = c2.multiselect("Show only", rates[group_col].tolist(), placeholder="All groups")
        if keep:
            rates = rates[rates[group_col].isin(keep)]
        if st.checkbox("Sort by rain rate", value=(group_col == "Location")):
            rates = rates.sort_values("rate", ascending=False)

        fig = px.bar(rates, x=group_col, y="rate", hover_data={"days": ":,"},
                     labels={"rate": "Rain-tomorrow rate", group_col: group_label})
        fig.update_traces(marker_color=RAIN_COLORS["Yes"],
                          hovertemplate="%{x}<br>Rain rate: %{y:.1%}<br>Days: %{customdata[0]:,}")
        fig.add_hline(y=view["RainTomorrowFlag"].mean(), line_dash="dash", line_color="gray",
                      annotation_text="Overall rate", annotation_position="top left")
        fig.update_layout(yaxis_tickformat=".0%", height=480, bargap=0.25)
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, width="stretch")

    with r3:
        st.subheader("Explore one measurement with a range slider")
        c1, c2 = st.columns([1, 2])
        feat = c1.selectbox("Measurement", NUM_COLS, index=NUM_COLS.index("Humidity3pm"))
        s = view[feat].dropna()
        lo, hi = float(s.min()), float(s.max())
        rng = c2.slider("Range", lo, hi, (lo, hi))

        sel = view[view[feat].between(*rng)]
        fig = px.histogram(sel, x=feat, color="RainTomorrow", nbins=40, barmode="overlay", opacity=0.65,
                           color_discrete_map=RAIN_COLORS, category_orders={"RainTomorrow": ["No", "Yes"]})
        fig.update_layout(legend_title_text="Rain tomorrow", height=480, yaxis_title="Days")
        st.plotly_chart(fig, width="stretch")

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
  
               
# ═══ RAIN PREDICTOR ═════════════════════════════════════════════════════════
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
        st.session_state["_tk"] = 1
        model_missing_message()
    else:
        st.caption("Enter today's weather. Leave a box empty if it wasn't measured.")

        if "pred_defaults" not in st.session_state:
            st.session_state.pred_defaults = None
        if st.button("🎲 Load a real day from the test period"):
            st.session_state.pred_defaults = df[df["Date"] >= TEST_START].sample(1).iloc[0]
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
            r1c, r2c = st.columns([1, 1])
            r1c.metric("Chance of rain tomorrow", f"{proba:.0%}")
            r1c.markdown("### 🌧️ Rain expected" if proba >= 0.5 else "### ☀️ No rain expected")
            r1c.caption("Decision threshold: 50%")
            if real is not None:
                r1c.caption(f"What actually happened: rain tomorrow = **{real['RainTomorrow']}**")

            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100, number={"suffix": "%"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RAIN_COLORS["Yes"]},
                       "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
            gauge.update_layout(height=260, margin=dict(t=20, b=10, l=30, r=30))
            r2c.plotly_chart(gauge, width="stretch")


# ═══ MODEL PERFORMANCE ══════════════════════════════════════════════════════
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

    st.divider()
    st.subheader("Model comparison")
    st.caption("All models are trained on 2007–2015 and tested on 2016–2017, data they never saw.")
    model = load_model()
    if model is None:
        st.session_state["_tk"] = 2
        model_missing_message()
    else:
        from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve, precision_score,
                                     recall_score, f1_score, accuracy_score)
        mc1, mc2 = st.tabs(["Head-to-head comparison", "Best model in detail"])

        with mc1:
            with st.spinner("Training Logistic Regression and LinearSVC for comparison…"):
                table, curves, y_cmp = compare_models(model, df)

            best = table["PR-AUC"].idxmax()
            k = st.columns(3)
            k[0].metric("Best model", best)
            k[1].metric("Its PR-AUC", f"{table.loc[best, 'PR-AUC']:.3f}",
                        f"{table.loc[best, 'PR-AUC'] - table['PR-AUC'].drop(best).max():+.3f} vs next best")
            k[2].metric("Its ROC-AUC", f"{table.loc[best, 'ROC-AUC']:.3f}")

            st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cfe3f7"), width="stretch")

            c1, c2 = st.columns(2)
            metrics = c1.multiselect("Metrics to compare", list(table.columns),
                                     default=["ROC-AUC", "PR-AUC", "Recall", "F1"], key="cmp_metrics")
            long = table[metrics].reset_index(names="Model").melt(id_vars="Model", var_name="Metric",
                                                                    value_name="Score")
            fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".2f",
                         color_discrete_sequence=["#9aa5b1", "#2a9d8f", "#2a78d6"])
            fig.update_layout(height=440, yaxis_range=[0, 1], title="Scores on the 2016–2017 test set")
            c1.plotly_chart(fig, width="stretch")

            curve_type = c2.radio("Curve", ["ROC curve", "Precision-recall curve"], horizontal=True,
                                  key="cmp_curve")
            show = c2.multiselect("Models", list(curves), default=list(curves), key="cmp_models")
            fig = go.Figure()
            colors = {"Logistic Regression": "#9aa5b1", "LinearSVC": "#2a9d8f", "XGBoost": "#2a78d6"}
            for name in show:
                if curve_type == "ROC curve":
                    x, yv, _ = roc_curve(y_cmp, curves[name])
                    label = f"{name} (AUC {table.loc[name, 'ROC-AUC']:.3f})"
                else:
                    yv, x, _ = precision_recall_curve(y_cmp, curves[name])
                    label = f"{name} (PR-AUC {table.loc[name, 'PR-AUC']:.3f})"
                fig.add_trace(go.Scatter(x=x, y=yv, mode="lines", name=label, line=dict(color=colors[name])))
            if curve_type == "ROC curve":
                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                                         line=dict(dash="dash", color="gray")))
                fig.update_layout(xaxis_title="False alarm rate", yaxis_title="Rainy days caught")
            else:
                fig.add_hline(y=y_cmp.mean(), line_dash="dash", line_color="gray",
                              annotation_text="Random guess (22% rain)")
                fig.update_layout(xaxis_title="Recall (rainy days caught)", yaxis_title="Precision")
            fig.update_layout(height=440, title=curve_type, legend=dict(x=0.45, y=0.05))
            c2.plotly_chart(fig, width="stretch")

            cv = tuning_scores()
            if not cv.empty:
                c1, c2 = st.columns(2)
                fig = px.bar(cv, x="Model", y="Cross-validation PR-AUC", text_auto=".3f", color="Model",
                             color_discrete_map=colors)
                fig.update_layout(height=360, showlegend=False, yaxis_range=[0, 1],
                                  title="Best score during tuning (5-fold, time-ordered)")
                c1.plotly_chart(fig, width="stretch")
            else:
                c2 = st
            eda = pd.DataFrame({"Logistic Regression": [0.865, 0.620, 0.767, 0.520],
                                "Gradient Boosting": [0.887, 0.646, 0.796, 0.543]},
                               index=["ROC-AUC", "F1", "Recall", "Precision"]).T.reset_index(names="Model")
            long = eda.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".2f",
                         color_discrete_sequence=["#9aa5b1", "#e76f51"])
            fig.update_layout(height=360, yaxis_range=[0, 1],
                              title="Earlier check during data exploration (random 80/20 split)")
            c2.plotly_chart(fig, width="stretch")

            st.caption("XGBoost is the best model on every ranking measure. It raises PR-AUC, the main "
                       "measure for a rare outcome like rain, from about 0.68 for the two linear models "
                       "to about 0.74, and its ROC-AUC from 0.86 to 0.89. The linear models cannot "
                       "capture how features interact, such as high humidity together with falling "
                       "pressure. The earlier check during data exploration found the same pattern: the "
                       "tree-based Gradient Boosting beat Logistic Regression.")

        with mc2:
            y_true, y_prob = test_predictions(model, df)
            thr = st.slider("Decision threshold: predict rain when the chance is at least",
                            0.05, 0.95, 0.50, 0.05)
            y_hat = (y_prob >= thr).astype(int)

            m = st.columns(5)
            m[0].metric("ROC-AUC", f"{roc_auc_score(y_true, y_prob):.3f}")
            m[1].metric("Accuracy", f"{accuracy_score(y_true, y_hat):.1%}")
            m[2].metric("Precision", f"{precision_score(y_true, y_hat, zero_division=0):.1%}",
                        help="Of the days the model called rain, how many really rained")
            m[3].metric("Recall", f"{recall_score(y_true, y_hat):.1%}",
                        help="Of the days that really rained, how many the model caught")
            m[4].metric("F1", f"{f1_score(y_true, y_hat):.3f}")

            c1, c2 = st.columns(2)
            cm = pd.crosstab(pd.Series(y_true, name="Actual").map({0: "No rain", 1: "Rain"}),
                             pd.Series(y_hat, name="Predicted").map({0: "No rain", 1: "Rain"}))
            cm = cm.reindex(index=["No rain", "Rain"], columns=["No rain", "Rain"]).fillna(0).astype(int)
            fig = px.imshow(cm, text_auto=",", color_continuous_scale="Blues", aspect="auto",
                            labels=dict(color="Days"))
            fig.update_layout(height=400, title=f"Confusion matrix at {thr:.0%}", coloraxis_showscale=False)
            c1.plotly_chart(fig, width="stretch")

            fpr, tpr, thr_list = roc_curve(y_true, y_prob)
            i = int(np.argmin(np.abs(thr_list - thr)))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="XGBoost", line=dict(color="#2a78d6")))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                                     line=dict(dash="dash", color="gray")))
            fig.add_trace(go.Scatter(x=[fpr[i]], y=[tpr[i]], mode="markers", name="Current threshold",
                                     marker=dict(size=13, color="#d1495b")))
            fig.update_layout(height=400, title="ROC curve", xaxis_title="False alarm rate",
                              yaxis_title="Rainy days caught")
            c2.plotly_chart(fig, width="stretch")
            st.caption("Moving the threshold trades false alarms for missed rain. A lower threshold catches "
                       "more rainy days but raises more false alarms; a higher one does the opposite.")

            names = model.named_steps["preprocess"].get_feature_names_out()
            imp = pd.Series(model.named_steps["model"].feature_importances_, index=names)
            imp.index = imp.index.str.split("__").str[-1]
            if st.checkbox("Combine one-hot columns into their original feature", value=True):
                imp.index = [next((b for b in ("Location", "WindGustDir", "WindDir9am", "WindDir3pm")
                                   if n.startswith(b + "_")), n) for n in imp.index]
                imp = imp.groupby(level=0).sum()
            top_k = st.slider("Features to show", 5, 25, 12)
            top = imp.nlargest(top_k).sort_values().reset_index()
            top.columns = ["Feature", "Importance"]
            fig = px.bar(top, x="Importance", y="Feature", orientation="h")
            fig.update_traces(marker_color="#2a78d6")
            fig.update_layout(height=max(320, 30 * top_k), yaxis_title=None,
                              title="What the model relies on most")
            st.plotly_chart(fig, width="stretch")
            st.caption("Afternoon humidity is by far the most useful signal, followed by pressure, wind "
                       "gusts and cloud, which matches the patterns in the Rain Patterns tab.")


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
