

from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Delivery Delay Predictor", page_icon="🚚", layout="wide")

ART = Path("artifacts")
ART.mkdir(exist_ok=True)

# ---- EDIT THESE -------------------------------------------------------------
GDRIVE_FILE_ID = "YOUR_FILE_ID"   # Google Drive ID of model.joblib
TEST_MAE = 17.0                   # test MAE from your notebook (16.967 for tuned RF)
# -----------------------------------------------------------------------------

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
RISK_COLORS = {"Low Risk": "#2e9e5b", "Medium Risk": "#e0a100", "High Risk": "#d64545"}
FALLBACK_CATS = {
    "Weather": ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms"],
    "Traffic": ["Low", "Medium", "High", "Jam"],
    "Vehicle": ["motorcycle", "scooter", "van"],
    "Area": ["Urban", "Metropolitan", "Semi-Urban", "Other"],
    "Category": ["Grocery", "Electronics", "Clothing", "Sports", "Books", "Toys"],
    "Order_DayOfWeek": DAYS,
}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model_path = ART / "model.joblib"

    # Large model files can't live on GitHub, so fetch from Google Drive once.
    if not model_path.exists():
        import gdown  # handles Drive's large-file confirmation page

        gdown.download(id=GDRIVE_FILE_ID, output=str(model_path), quiet=True)

    model = joblib.load(model_path)
    preprocessor = joblib.load(ART / "preprocessor.joblib")
    feats = joblib.load(ART / "feature_names.joblib")
    bands = joblib.load(ART / "band_thresholds.joblib")

    explainer = None
    try:
        import shap

        explainer = shap.TreeExplainer(model)
    except Exception:
        pass
    return model, preprocessor, feats, bands, explainer


def parse_bands(bands):
    """Return (p50, p75) from whatever shape band_thresholds.joblib has."""
    values = list(bands.values()) if isinstance(bands, dict) else list(np.ravel(bands))
    nums = sorted(float(v) for v in values if np.isscalar(v))
    if len(nums) < 2:
        raise ValueError(f"Could not read two thresholds from band_thresholds.joblib: {bands!r}")
    return nums[0], nums[1]


def get_categories(pre):
    """Read category options from the fitted OneHotEncoder, fall back to defaults."""
    cats = dict(FALLBACK_CATS)
    try:
        for _, trans, cols in pre.transformers_:
            enc = trans.steps[-1][1] if hasattr(trans, "steps") else trans
            if hasattr(enc, "categories_"):
                for col, values in zip(cols, enc.categories_):
                    cats[col] = [str(v) for v in values]
    except Exception:
        pass
    return cats


try:
    model, preprocessor, feats, bands, explainer = load_artifacts()
    P50, P75 = parse_bands(bands)
except Exception as e:
    st.title("🚚 Delivery Delay Predictor")
    st.error(f"Could not load model files: {e}")
    st.stop()

CATS = get_categories(preprocessor)
RAW_COLS = list(getattr(preprocessor, "feature_names_in_", FALLBACK_CATS.keys()))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(a))


def risk_level(minutes):
    if minutes <= P50:
        return "Low Risk"
    if minutes <= P75:
        return "Medium Risk"
    return "High Risk"


def predict(df):
    X = preprocessor.transform(df[RAW_COLS])
    return model.predict(X), X


def explain(df):
    """SHAP contributions for one row, grouped back to the original inputs."""
    if explainer is None:
        return None
    X = preprocessor.transform(df[RAW_COLS])
    if hasattr(X, "toarray"):
        X = X.toarray()
    vals = explainer.shap_values(X)[0]
    names = preprocessor.get_feature_names_out()
    g = pd.DataFrame({"col": names, "shap": vals})
    g["Feature"] = g["col"].str.replace(r"^(num|cat|remainder)__", "", regex=True)
    for original in RAW_COLS:
        g.loc[g["Feature"].str.startswith(original + "_"), "Feature"] = original
    g = g.groupby("Feature", as_index=False)["shap"].sum()
    g["Value"] = g["Feature"].map(lambda f: str(df.iloc[0][f]) if f in df.columns else "")
    g["Label"] = g["Feature"].str.replace("_", " ")
    g["Direction"] = np.where(g["shap"] >= 0, "Adds time", "Saves time")
    return g.reindex(g["shap"].abs().sort_values(ascending=False).index).head(8)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🚚 Delivery Delay Predictor")
st.caption("Predict delivery time before it happens and flag deliveries with relatively high delivery-time risk.")

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch (CSV)", "About"])

with tab1:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("Delivery details")
        c1, c2 = st.columns(2)
        weather = c1.selectbox("Weather", CATS["Weather"])
        traffic = c2.selectbox("Traffic", CATS["Traffic"])
        vehicle = c1.selectbox("Vehicle", CATS["Vehicle"])
        area = c2.selectbox("Area", CATS["Area"])
        category = st.selectbox("Product category", CATS["Category"])

        c3, c4 = st.columns(2)
        age = c3.number_input("Agent age", 18, 60, 30)
        rating = c4.number_input("Agent rating", 1.0, 5.0, 4.7, step=0.1)

        c5, c6 = st.columns(2)
        day = c5.selectbox("Order day", DAYS, index=4)
        hour = c6.slider("Order hour", 0, 23, 18)
        wait = st.slider("Pickup wait (minutes)", 0, 60, 10)

        mode = st.radio("Distance input", ["Enter km", "Use coordinates"], horizontal=True)
        if mode == "Enter km":
            dist = st.number_input("Delivery distance (km)", 0.0, 200.0, 8.0, step=0.5)
        else:
            k1, k2 = st.columns(2)
            a = k1.number_input("Store latitude", value=12.9716, format="%.5f")
            b = k2.number_input("Store longitude", value=77.5946, format="%.5f")
            c = k1.number_input("Drop latitude", value=12.9916, format="%.5f")
            d = k2.number_input("Drop longitude", value=77.6146, format="%.5f")
            dist = haversine_km(a, b, c, d)
            st.caption(f"Haversine distance: **{dist:.2f} km**")

    all_inputs = {
        "Agent_Age": age,
        "Agent_Rating": rating,
        "Delivery_Distance_km": dist,
        "Pickup_Wait_Minutes": wait,
        "Order_Hour": hour,
        "Is_Weekend": int(day in ("Saturday", "Sunday")),
        "Weather": weather,
        "Traffic": traffic,
        "Vehicle": vehicle,
        "Area": area,
        "Category": category,
        "Order_DayOfWeek": day,
    }
    row = pd.DataFrame([all_inputs])
    missing_cols = [c for c in RAW_COLS if c not in row.columns]
    if missing_cols:
        st.error(f"Your preprocessor expects columns this form doesn't have: {missing_cols}")
        st.stop()

    pred = float(predict(row)[0][0])
    level = risk_level(pred)

    with right:
        st.subheader("Prediction")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted delivery time", f"{pred:.0f} min")
        m2.metric("Typical error", f"± {TEST_MAE:.0f} min")
        m3.markdown(
            "<div style='margin-top:6px;font-size:0.85rem;color:gray'>Relative risk</div>"
            f"<div style='font-size:1.6rem;font-weight:700;color:{RISK_COLORS[level]}'>{level}</div>",
            unsafe_allow_html=True,
        )

        top = max(P75 * 1.5, pred * 1.1)
        bands_df = pd.DataFrame(
            {"start": [0, P50, P75], "end": [P50, P75, top], "Risk": list(RISK_COLORS)}
        )
        bar = (
            alt.Chart(bands_df)
            .mark_bar(height=26)
            .encode(
                x=alt.X("start:Q", title="Predicted delivery time (min)", scale=alt.Scale(domain=[0, top])),
                x2="end:Q",
                color=alt.Color(
                    "Risk:N",
                    scale=alt.Scale(domain=list(RISK_COLORS), range=list(RISK_COLORS.values())),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
            )
        )
        mark = alt.Chart(pd.DataFrame({"x": [pred]})).mark_rule(color="black", strokeWidth=3).encode(x="x:Q")
        st.altair_chart((bar + mark).properties(height=80), use_container_width=True)
        st.caption(f"Low ≤ {P50:.0f} min · Medium ≤ {P75:.0f} min · High > {P75:.0f} min")

        st.subheader("Why this prediction?")
        contrib = explain(row)
        if contrib is None:
            st.info("Install `shap` to see per-prediction explanations.")
        else:
            chart = (
                alt.Chart(contrib)
                .mark_bar()
                .encode(
                    x=alt.X("shap:Q", title="Effect on predicted time (min)"),
                    y=alt.Y("Label:N", sort="-x", title=None),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(domain=["Adds time", "Saves time"], range=["#d64545", "#2e9e5b"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Label", "Value", alt.Tooltip("shap:Q", format="+.1f")],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, use_container_width=True)

    st.info(
        "Risk is **relative**: the dataset has no promised delivery deadline, so High Risk means a "
        "longer predicted duration than most deliveries, not a confirmed late delivery."
    )

with tab2:
    st.subheader("Score many deliveries at once")
    st.write("Upload a CSV containing these columns:")
    st.code(", ".join(RAW_COLS), language="text")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        miss = [c for c in RAW_COLS if c not in data.columns]
        if miss:
            st.error(f"Missing columns: {', '.join(miss)}")
        else:
            preds, _ = predict(data)
            out = data.copy()
            out["Predicted_Delivery_Time"] = np.round(preds, 1)
            out["Risk_Level"] = [risk_level(p) for p in preds]
            counts = out["Risk_Level"].value_counts().reindex(list(RISK_COLORS), fill_value=0)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Deliveries", f"{len(out):,}")
            k2.metric("Low risk", f"{counts['Low Risk']:,}")
            k3.metric("Medium risk", f"{counts['Medium Risk']:,}")
            k4.metric("High risk", f"{counts['High Risk']:,}")
            st.dataframe(out.sort_values("Predicted_Delivery_Time", ascending=False),
                         use_container_width=True, hide_index=True)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")

with tab3:
    st.subheader("About the model")
    st.markdown(
        f"""
**Task:** predict delivery time (minutes) from order, agent, traffic, weather and location data.

**Model:** tuned Random Forest on a preprocessing pipeline (median imputation, scaling, one-hot encoding).

**Risk tiers:** from training-prediction percentiles. Low ≤ {P50:.0f} min, Medium ≤ {P75:.0f} min, High above that.

**Explanations:** SHAP shows how each input pushed this prediction up or down.

**Limitations**
- No promised deadline in the data, so risk is relative, not a confirmed late flag.
- Pickup wait is only known after pickup.
- Traffic and weather drive much of the accuracy, so live use needs real-time feeds.
        """
    )