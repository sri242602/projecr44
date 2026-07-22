import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Home Value AI", page_icon="🏡", layout="wide")

# =============================================================================
# Styling
# =============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }

    .app-title {
        font-size: 2.2rem; font-weight: 800; margin-bottom: 0.1rem;
        background: linear-gradient(90deg, #059669, #0EA5E9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .app-subtitle { color: #6B7280; font-size: 0.95rem; margin-bottom: 1.5rem; }

    section[data-testid="stSidebar"] { background: #0f172a; }
    section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p { color: #E2E8F0 !important; }

    .section-label {
        font-weight: 700; font-size: 0.8rem; letter-spacing: 0.04em;
        text-transform: uppercase; color: #38BDF8; margin: 0.8rem 0 0.3rem 0;
    }

    .predict-card {
        background: linear-gradient(135deg, #059669, #0EA5E9);
        border-radius: 18px; padding: 2rem; text-align: center; color: white;
        box-shadow: 0 10px 30px rgba(5,150,105,0.25);
    }
    .predict-value { font-size: 3rem; font-weight: 800; margin: 0.2rem 0; }
    .predict-label { font-size: 0.95rem; opacity: 0.9; letter-spacing: 0.03em; text-transform: uppercase; }

    .chip {
        display: inline-block; background: #F0FDF4; color: #065F46;
        border-radius: 999px; padding: 0.3rem 0.9rem; font-size: 0.8rem;
        margin: 0.15rem; font-weight: 600; border: 1px solid #A7F3D0;
    }

    .stButton > button {
        border-radius: 10px; border: none; font-weight: 700;
        padding: 0.7rem 1.2rem;
        background: linear-gradient(90deg, #059669, #0EA5E9); color: white;
        transition: all 0.15s ease;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }

    .warn-box {
        background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E;
        border-radius: 10px; padding: 0.8rem 1rem; font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="app-title">🏡 Home Value AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">California house price prediction, powered by your trained XGBoost model.</div>',
    unsafe_allow_html=True,
)

# =============================================================================
# Config — order matters and must match the notebook's training pipeline
# =============================================================================
MODEL_FILENAME = "best_xgboost_model_from_this_cell.pkl"

NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
]
OCEAN_CATEGORIES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]

# Reference statistics from the classic California Housing Prices dataset
# (used ONLY as a fallback if you don't upload the exact preprocessor.pkl
# that was fit during training — see the sidebar note below).
REFERENCE_STATS = {
    "longitude": (-119.57, 2.00),
    "latitude": (35.63, 2.14),
    "housing_median_age": (28.64, 12.59),
    "total_rooms": (2635.76, 2181.62),
    "total_bedrooms": (537.87, 421.38),
    "population": (1425.48, 1132.46),
    "households": (499.54, 382.33),
    "median_income": (3.87, 1.90),
    "rooms_per_household": (5.43, 2.47),
    "bedrooms_per_room": (0.21, 0.06),
    "population_per_household": (3.10, 1.10),
}


@st.cache_resource(show_spinner=False)
def load_model(uploaded_bytes=None):
    if uploaded_bytes is not None:
        return pickle.loads(uploaded_bytes)
    local_path = os.path.join(os.path.dirname(__file__), MODEL_FILENAME)
    with open(local_path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_preprocessor(uploaded_bytes):
    if uploaded_bytes is None:
        return None
    return pickle.loads(uploaded_bytes)


def build_raw_row(inputs: dict) -> pd.DataFrame:
    row = dict(inputs)
    row["rooms_per_household"] = row["total_rooms"] / max(row["households"], 1e-6)
    row["bedrooms_per_room"] = row["total_bedrooms"] / max(row["total_rooms"], 1e-6)
    row["population_per_household"] = row["population"] / max(row["households"], 1e-6)
    ordered = {k: row[k] for k in NUMERIC_FEATURES}
    ordered["ocean_proximity"] = row["ocean_proximity"]
    return pd.DataFrame([ordered])


def transform_with_fallback(raw_df: pd.DataFrame) -> np.ndarray:
    """Approximate standardization + manual one-hot, matching the training
    pipeline's column order, used only when no exact preprocessor is supplied."""
    num_vals = []
    for col in NUMERIC_FEATURES:
        mean, std = REFERENCE_STATS[col]
        num_vals.append((raw_df[col].iloc[0] - mean) / std)
    cat_vals = [1.0 if raw_df["ocean_proximity"].iloc[0] == c else 0.0 for c in OCEAN_CATEGORIES]
    return np.array([num_vals + cat_vals], dtype=float)


def transform_with_preprocessor(raw_df: pd.DataFrame, preprocessor) -> np.ndarray:
    return preprocessor.transform(raw_df)


# =============================================================================
# Sidebar — model & preprocessor source, then inputs
# =============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Model")
    model_file = st.file_uploader("Model .pkl (optional override)", type=["pkl"], key="model_upl")
    preproc_file = st.file_uploader(
        "Preprocessor .pkl (recommended, from your notebook)", type=["pkl"], key="prep_upl"
    )
    if preproc_file is None:
        st.markdown(
            '<div class="warn-box">No preprocessor uploaded — using approximate '
            "reference statistics for scaling. Upload your notebook's "
            "<code>preprocessor.pkl</code> for exact, training-accurate predictions.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### 🏠 Property Details")

    tab_loc, tab_size, tab_area = st.tabs(["Location", "Home", "Neighborhood"])

    with tab_loc:
        st.markdown('<div class="section-label">Coordinates</div>', unsafe_allow_html=True)
        longitude = st.slider("Longitude", -124.5, -114.0, -119.5, step=0.01)
        latitude = st.slider("Latitude", 32.5, 42.0, 36.5, step=0.01)
        ocean_proximity = st.selectbox("Ocean proximity", OCEAN_CATEGORIES, index=0)

    with tab_size:
        st.markdown('<div class="section-label">House</div>', unsafe_allow_html=True)
        housing_median_age = st.slider("Median age of houses (years)", 1, 52, 28)
        total_rooms = st.number_input("Total rooms (block)", min_value=1, value=2600, step=10)
        total_bedrooms = st.number_input("Total bedrooms (block)", min_value=1, value=540, step=5)
        households = st.number_input("Households (block)", min_value=1, value=500, step=5)

    with tab_area:
        st.markdown('<div class="section-label">Population & Income</div>', unsafe_allow_html=True)
        population = st.number_input("Population (block)", min_value=1, value=1400, step=10)
        median_income = st.slider("Median income (in $10,000s)", 0.5, 15.0, 3.9, step=0.1)

    st.divider()
    predict_clicked = st.button("🔮 Predict house value", use_container_width=True)

# =============================================================================
# Main area
# =============================================================================
inputs = dict(
    longitude=longitude, latitude=latitude, housing_median_age=housing_median_age,
    total_rooms=total_rooms, total_bedrooms=total_bedrooms, population=population,
    households=households, median_income=median_income, ocean_proximity=ocean_proximity,
)
raw_df = build_raw_row(inputs)

info_cols = st.columns(4)
info_cols[0].markdown(f'<span class="chip">🛏️ {raw_df["rooms_per_household"].iloc[0]:.2f} rooms/household</span>', unsafe_allow_html=True)
info_cols[1].markdown(f'<span class="chip">🚪 {raw_df["bedrooms_per_room"].iloc[0]:.2f} bedrooms/room</span>', unsafe_allow_html=True)
info_cols[2].markdown(f'<span class="chip">👨‍👩‍👧 {raw_df["population_per_household"].iloc[0]:.2f} people/household</span>', unsafe_allow_html=True)
info_cols[3].markdown(f'<span class="chip">🌊 {ocean_proximity}</span>', unsafe_allow_html=True)

st.markdown("")
map_col, result_col = st.columns([1, 1.2])

with map_col:
    st.markdown("##### 📍 Location preview")
    st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), size=200, color="#0EA5E9")

with result_col:
    st.markdown("##### 💰 Prediction")
    if predict_clicked:
        try:
            model_bytes = model_file.read() if model_file is not None else None
            preproc_bytes = preproc_file.read() if preproc_file is not None else None

            model = load_model(model_bytes)
            preprocessor = load_preprocessor(preproc_bytes)

            if preprocessor is not None:
                X = transform_with_preprocessor(raw_df, preprocessor)
            else:
                X = transform_with_fallback(raw_df)

            pred_log = model.predict(X)
            prediction = float(np.expm1(pred_log)[0])

            st.markdown(
                f"""
                <div class="predict-card">
                    <div class="predict-label">Estimated Median House Value</div>
                    <div class="predict-value">${prediction:,.0f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if preproc_file is None:
                st.caption("⚠️ Approximate scaling used — upload preprocessor.pkl for exact results.")

            try:
                importances = getattr(model, "feature_importances_", None)
                if importances is not None:
                    feat_names = NUMERIC_FEATURES + OCEAN_CATEGORIES
                    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances})
                    imp_df = imp_df.sort_values("importance", ascending=False).head(8)
                    st.markdown("###### Top drivers of this prediction (model-wide importance)")
                    st.bar_chart(imp_df.set_index("feature"))
            except Exception:
                pass

        except FileNotFoundError:
            st.error(
                f"Couldn't find `{MODEL_FILENAME}` next to app.py. "
                "Place the model file in the same folder, or upload it in the sidebar."
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.info("Set the property details in the sidebar, then click **Predict house value**.")

st.markdown("---")
with st.expander("ℹ️ About this app & accuracy notes"):
    st.markdown(
        """
        - This app loads your trained **XGBoost** regressor (`best_xgboost_model_from_this_cell.pkl`)
          and reproduces the feature engineering from your notebook: `rooms_per_household`,
          `bedrooms_per_room`, and `population_per_household`.
        - The model was trained on a **log-transformed target**, so predictions are converted
          back with `expm1`.
        - The model expects **scaled numeric features + one-hot encoded `ocean_proximity`**
          (16 features total). For exact, training-accurate scaling, upload the
          `preprocessor.pkl` you saved in the notebook (cell that fits `ColumnTransformer`).
          Without it, this app falls back to approximate reference statistics from the public
          California Housing Prices dataset, so predictions are indicative rather than exact.
        """
    )