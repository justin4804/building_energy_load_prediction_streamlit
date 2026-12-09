"""
Building Energy Load Estimator  (AIT511 Project-II, Problem 4.5)
Predicts Heating Load and Cooling Load of a simulated building from design parameters.
Data: UCI Energy Efficiency (simulated buildings, 12 base shapes, 768 rows).

Run:  streamlit run app.py
"""
import inspect
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

# =====================================================================================
#  >>> EDIT HERE if a different model should be used <<<
#  One entry per target: change "file", "label" and "owner" only (see README, "Swapping models").
#  The file must be a joblib dump of either
#     {"model": fitted_estimator_or_pipeline, "features": [column names]}   or   a fitted estimator/Pipeline
#     trained on a pandas DataFrame (column names are then read from model.feature_names_in_).
# =====================================================================================
MODEL_CONFIG = {
    "Heating": {"file": "models/heating_load_model.joblib", "label": "HistGradientBoosting", "owner": "[Teammate name]"},
    "Cooling": {"file": "models/cooling_load_model.joblib", "label": "GradientBoosting", "owner": "[Teammate name]"},
}
RESULTS_FILE = "results/team_results.csv"          # model comparison table (one row per model)
IMPORTANCE_FILE = "results/feature_importance.csv"  # Target, Model, Feature, Permutation_Importance
# =====================================================================================

READABLE = ["Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
            "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Dist"]
SHAPE_COLS = READABLE[:5]
# Alternative column names a model may have been trained with (X1..X8 = raw UCI names):
ALIASES = {**{f"X{i+1}": n for i, n in enumerate(READABLE)}, "Glazing_Distribution": "Glazing_Dist"}


def stretch(fn):
    """Full-width kwarg that works on both new (width="stretch") and older (use_container_width) Streamlit."""
    p = inspect.signature(fn).parameters.get("width")
    return {"width": "stretch"} if p is not None and isinstance(p.default, str) else {"use_container_width": True}


st.set_page_config(page_title="Building Energy Load Estimator", page_icon="🏢", layout="wide")


@st.cache_data
def load_csv(rel, **kw):
    p = BASE / rel
    return pd.read_csv(p, **kw) if p.exists() else None


@st.cache_resource
def load_bundle(rel):
    """Loads the saved model (and its feature list). Any preprocessing a model needs must be inside the saved Pipeline."""
    obj = joblib.load(BASE / rel)
    model, feats = (obj["model"], obj.get("features")) if isinstance(obj, dict) and "model" in obj else (obj, None)
    return model, list(feats if feats is not None else getattr(model, "feature_names_in_", READABLE))


def make_frame(row, feats):
    full = pd.DataFrame([row])
    for alias, name in ALIASES.items():
        full[alias] = full[name]
    missing = [f for f in feats if f not in full.columns]
    if missing:
        raise KeyError(f"Model expects feature(s) the app cannot build: {missing}. Add them to ALIASES in app.py (see README).")
    return full[feats]


# ----------------------------------------------------------------------------- load
shapes = load_csv("shapes.csv")
models, errors = {}, []
for tgt, cfg in MODEL_CONFIG.items():
    try:
        models[tgt] = load_bundle(cfg["file"])
    except Exception as e:
        errors.append(f"**{tgt}** model could not be loaded from `{cfg['file']}`: {e}")

st.title("🏢 Building Energy Load Estimator")
st.caption("Educational prediction from simulated data (UCI Energy Efficiency). Not an engineering calculation or energy certification.")
if errors or shapes is None:
    st.error("\n\n".join(errors) + ("\n\n`shapes.csv` is missing." if shapes is None else "") +
             "\n\nPut the trained `.joblib` files in `models/` (or edit `MODEL_CONFIG` at the top of `app.py`).")
    st.stop()

tab_pred, tab_perf, tab_imp, tab_about = st.tabs(["🔮 Predict", "📊 Model performance", "🧭 Feature importance", "ℹ️ About & limitations"])

# ----------------------------------------------------------------------------- inputs
with st.sidebar:
    st.header("Design inputs")
    labels = {i: f"Shape {i+1}: compactness {r.Relative_Compactness:.2f}, height {r.Overall_Height:g}" for i, r in shapes.iterrows()}
    shape_i = st.selectbox("Building shape", list(labels), format_func=labels.get,
                           help="The 12 base shapes in the dataset. Compactness, surface, wall and roof areas and height are fixed together for each shape.")
    st.caption("Shape values: " + ", ".join(f"{c.replace('_', ' ')} = {shapes.loc[shape_i, c]:g}" for c in SHAPE_COLS))
    orientation = st.selectbox("Orientation (dataset code)", [2, 3, 4, 5])
    glazing = st.select_slider("Glazing area (fraction of floor area)", options=[0.0, 0.10, 0.25, 0.40], value=0.25)
    if glazing == 0:
        dist = 0
        st.caption("Glazing distribution is 0 when there is no glazing.")
    else:
        dist = st.selectbox("Glazing distribution (pattern code)", [1, 2, 3, 4, 5], index=2)

row = {**shapes.loc[shape_i, SHAPE_COLS].to_dict(), "Orientation": orientation, "Glazing_Area": glazing, "Glazing_Dist": dist}

# ----------------------------------------------------------------------------- predict
with tab_pred:
    st.subheader("Predicted loads for the selected design")
    for col, (tgt, cfg) in zip(st.columns(len(MODEL_CONFIG)), MODEL_CONFIG.items()):
        model, feats = models[tgt]
        pred = float(model.predict(make_frame(row, feats))[0])
        col.metric(f"{tgt} Load", f"{pred:.2f}")
        # col.caption(f"Model: {cfg['label']} ({cfg['owner']})")
        col.caption(f"Model: {cfg['label']}")
    st.caption("Loads are in the dataset's units. Heating and Cooling are predicted by two separate models that use the same design inputs.")

# ----------------------------------------------------------------------------- performance
with tab_perf:
    st.subheader("Model comparison")
    res = load_csv(RESULTS_FILE)
    if res is not None:
        st.caption("Selection metric: 5-fold cross-validated RMSE on the training set (80/20 split, random_state=42). Test scores are reported once and not used for selection.")
        st.dataframe(res.sort_values(["Target", "CV_RMSE"]).round(4), hide_index=True, **stretch(st.dataframe))
        c1, c2 = st.columns(2)
        for c, t in zip((c1, c2), ("Heating_Load", "Cooling_Load")):
            c.markdown(f"**{t.replace('_', ' ')} - RMSE by model (lower is better)**")
            c.bar_chart(res[res.Target == t].set_index("Model")[["CV_RMSE", "Test_RMSE"]].sort_values("CV_RMSE"))
    st.subheader("Residual plots (test set)")
    for f in ["residuals_heating.png", "residuals_cooling.png"]:
        if (BASE / "assets" / f).exists():
            st.image(str(BASE / "assets" / f), **stretch(st.image))

# ----------------------------------------------------------------------------- importance
with tab_imp:
    st.subheader("Which design features drive the load?")
    st.caption("Permutation importance on the test set: increase in RMSE when the feature is shuffled (higher = the model relies on it more). "
               "It shows what the model uses, not a causal effect.")
    imp = load_csv(IMPORTANCE_FILE)
    if imp is not None:
        for col, (tgt, cfg) in zip(st.columns(len(MODEL_CONFIG)), MODEL_CONFIG.items()):
            t = f"{tgt}_Load"
            options = list(imp[imp.Target == t].Model.unique())
            default = options.index(cfg["label"]) if cfg["label"] in options else 0
            m = col.selectbox(f"{tgt} Load - model", options, index=default, key=f"imp_{tgt}")
            col.bar_chart(imp[(imp.Target == t) & (imp.Model == m)].set_index("Feature")["Permutation_Importance"].sort_values())
        st.info("Envelope geometry (relative compactness, surface, wall and roof area), building height and glazing area are the main drivers. "
                "Several of these features are strongly correlated, so their individual rankings can differ between models.")

# ----------------------------------------------------------------------------- about
with tab_about:
    st.subheader("Problem and intended use")
    st.write("Estimate a simulated residential building's **Heating Load** and **Cooling Load** from eight design parameters: relative compactness, "
             "surface area, wall area, roof area, overall height, orientation, glazing area and glazing distribution. Intended use: learning and quick "
             "what-if exploration of design choices within the dataset's building family. It is a regression problem with two continuous targets.")
    st.subheader("Models and preprocessing")
    for tgt, cfg in MODEL_CONFIG.items():
        st.write(f"- **{tgt}**: {cfg['label']}; input features: {', '.join(models[tgt][1])}")
    st.write("The saved model files contain the fitted models together with their feature lists. Tree-based models need no scaling or encoding, "
             "so no further preprocessing is applied; if a swapped-in model needs preprocessing, it must be saved inside its Pipeline and is then loaded with it. "
             "Models were selected by cross-validated RMSE on an 80/20 train split (random_state=42); the test set was used once at the end.")
    st.subheader("Limitations")
    st.write("- Data are **simulated** from **12 base shapes** (768 rows); results do not describe real measured buildings.\n"
             "- Tree-based models, including gradient boosting, cannot extrapolate: accuracy drops sharply for building shapes not seen in training.\n"
             "- Errors are larger for high-load buildings.\n"
             "- Feature importance is association, not causation.\n"
             "- Outputs are educational estimates, not engineering or certification results.")
    st.caption("Dataset: Tsanas & Xifara (2012), UCI Machine Learning Repository, Energy Efficiency (id 242).")
