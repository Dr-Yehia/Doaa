"""AI-Powered BoQ Cost Risk Analysis — Research Prototype.

A single-page Streamlit application that demonstrates, stage by stage, the
methodology proposed in "AI-Powered Cost Risk Analysis of Bill of Quantities
Items Using Semantic Text Matching, Machine Learning Validation, and
Risk-Based Contingency Estimation".

The interface mirrors Figure 1 of the research proposal (BoQ Cost Risk
Analysis Workflow): every numbered stage of the flowchart is rendered as a
sequential section, computed on a curated demonstration dataset embedded in
the repository. No file input is required.
"""

import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants (proposal Section: Research methodology, stages 9-10)
# ---------------------------------------------------------------------------

APP_TITLE = "AI-Powered BoQ Cost Risk Analysis"
APP_SUBTITLE = (
    "An Explainable Framework Integrating Semantic Text Matching, "
    "Formula-Based Risk Scoring, and Machine Learning Validation"
)

BOQ_PATH = "sample_boq.csv"
KB_PATH = "iso_reference.csv"

RISK_LEVELS = ["Critical", "High", "Medium", "Low", "Normal"]

RISK_RATES = {
    "Critical": 0.30,
    "High": 0.20,
    "Medium": 0.10,
    "Low": 0.05,
    "Normal": 0.03,
}

TREATMENT = {
    "Critical": "Avoidance",
    "High": "Reduction",
    "Medium": "Transfer",
    "Low": "Acceptance",
    "Normal": "Monitoring",
}

# Model performance constraints — decision gate of flowchart stage 5.
GATE_CONSTRAINTS = {
    "R²": (">=", 0.70),
    "RMSE": ("<=", 0.15),
    "MAE": ("<=", 0.10),
    "MAPE": ("<=", 0.10),
}

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------------------------

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="📊")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }
    .hero {
        border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 1.3rem 1.6rem; margin-bottom: 0.8rem;
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
    }
    .hero h1 { margin: 0 0 0.25rem 0; color: #111827; font-size: 1.7rem; }
    .hero p { color: #4B5563; margin: 0; font-size: 1.0rem; }
    .stage {
        border-left: 5px solid #0F4C81; background-color: #F7F9FC;
        border-radius: 8px; padding: 0.55rem 1rem; margin: 1.6rem 0 0.8rem 0;
    }
    .stage h3 { margin: 0; color: #0F4C81; font-size: 1.12rem; letter-spacing: 0.02em; }
    .stage span { color: #6B7280; font-size: 0.9rem; }
    .badge-ok, .badge-fail {
        display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px;
        font-weight: 600; font-size: 0.95rem;
    }
    .badge-ok { background-color: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .badge-fail { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .note {
        border-left: 4px solid #B45309; background-color: #FFFBEB;
        padding: 0.7rem 1rem; border-radius: 8px; color: #374151; font-size: 0.94rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def stage_header(number: str, title: str, caption: str) -> None:
    st.markdown(
        f"""
        <div class="stage">
          <h3>STAGE {number} — {title}</h3>
          <span>{caption}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Stage 1 — Data input and preprocessing
# ---------------------------------------------------------------------------


@st.cache_data
def load_data():
    boq = pd.read_csv(BOQ_PATH)
    kb = pd.read_csv(KB_PATH)
    return boq, kb


def preprocess(boq: pd.DataFrame):
    """Remove rows with invalid quantities or unit prices (proposal stage 2)."""
    df = boq.copy()
    for col in ["quantity", "unit_price", "total_cost", "reference_price", "reference_quantity"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = (df["quantity"] > 0) & (df["unit_price"] > 0)
    removed = df.loc[~valid]
    df = df.loc[valid].reset_index(drop=True)
    # Missing reference quantities are replaced by the actual quantity.
    df["reference_quantity"] = df["reference_quantity"].where(df["reference_quantity"] > 0, df["quantity"])
    df["reference_price"] = df["reference_price"].where(df["reference_price"] > 0, df["unit_price"])
    return df, removed


# ---------------------------------------------------------------------------
# Stages 2B & 3 — Semantic embedding and matching
# ---------------------------------------------------------------------------


@st.cache_resource
def get_sbert_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def semantic_matching(descriptions: tuple, kb_titles: tuple, kb_texts: tuple, backend: str):
    """Embed BoQ descriptions and reference clauses, return best cosine match.

    SBERT backend follows the proposal directly. The TF-IDF fallback applies a
    square-root calibration so that its lexical similarity scores occupy a
    range comparable to sentence-embedding cosine similarities, keeping the
    classification thresholds of the proposal applicable.
    """
    ref_text = [f"{t}. {x}" for t, x in zip(kb_titles, kb_texts)]
    boq_text = list(descriptions)
    if backend == "sbert":
        model = get_sbert_model()
        boq_emb = model.encode(boq_text, normalize_embeddings=True)
        ref_emb = model.encode(ref_text, normalize_embeddings=True)
        sim_matrix = boq_emb @ ref_emb.T
    else:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        matrix = vectorizer.fit_transform(boq_text + ref_text)
        sim_matrix = cosine_similarity(matrix[: len(boq_text)], matrix[len(boq_text):])
        sim_matrix = np.sqrt(np.clip(sim_matrix, 0, 1))
    best_idx = np.argmax(sim_matrix, axis=1)
    best_sim = sim_matrix[np.arange(sim_matrix.shape[0]), best_idx]
    return best_sim, best_idx


# ---------------------------------------------------------------------------
# Stages 2A, 4, 6, 7 — Risk scoring, classification, treatment, contingency
# ---------------------------------------------------------------------------


def classify_risk(rs: float, sim: float) -> str:
    """Dual-logic classification: high score OR low semantic alignment."""
    if rs > 0.80 or sim < 0.30:
        return "Critical"
    if rs > 0.60 or sim < 0.45:
        return "High"
    if rs > 0.40 or sim < 0.60:
        return "Medium"
    if rs > 0.20:
        return "Low"
    return "Normal"


def dominant_driver(pv_term: float, sim_term: float, qr_term: float) -> str:
    driver = max(
        (pv_term, "Review unit rate against market benchmarks"),
        (sim_term, "Clarify item description and scope definition"),
        (qr_term, "Verify quantity take-off against design documents"),
    )
    return driver[1]


def build_report(df: pd.DataFrame, kb: pd.DataFrame, weights, backend: str) -> pd.DataFrame:
    w_pv, w_sim, w_qr = weights
    out = df.copy()
    out["PV"] = out["unit_price"] / out["reference_price"] - 1
    out["QR"] = out["quantity"] / out["reference_quantity"] - 1
    sim, idx = semantic_matching(
        tuple(out["description"].astype(str)),
        tuple(kb["title"].astype(str)),
        tuple(kb["text"].astype(str)),
        backend,
    )
    out["SIM"] = sim
    out["matched_clause"] = kb.iloc[idx]["clause"].values
    out["matched_risk_category"] = kb.iloc[idx]["title"].values

    pv_term = w_pv * out["PV"].abs()
    sim_term = w_sim * (1 - out["SIM"])
    qr_term = w_qr * out["QR"].abs()
    out["Rs"] = np.clip(pv_term + sim_term + qr_term, 0, 1)

    out["risk_level"] = [classify_risk(r, s) for r, s in zip(out["Rs"], out["SIM"])]
    out["treatment_strategy"] = out["risk_level"].map(TREATMENT)
    out["contingency_rate"] = out["risk_level"].map(RISK_RATES)
    out["contingency_value"] = out["contingency_rate"] * out["total_cost"]
    out["recommendation"] = [
        dominant_driver(p, s, q) for p, s, q in zip(pv_term, sim_term, qr_term)
    ]
    return out


# ---------------------------------------------------------------------------
# Stage 5 — Machine learning training, validation, and decision gate
# ---------------------------------------------------------------------------

NUMERIC_FEATURES = ["quantity", "unit_price", "total_cost", "labor_hours", "people_count", "PV", "QR", "SIM"]
CATEGORICAL_FEATURES = ["category", "resource_type", "matched_risk_category"]


def train_validate(report: pd.DataFrame, test_size: float, seed: int):
    X = report[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    for c in NUMERIC_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].fillna("Unknown").astype(str)
    y = report["Rs"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)

    if CATBOOST_AVAILABLE:
        model = CatBoostRegressor(
            iterations=400, depth=6, learning_rate=0.08,
            loss_function="RMSE", random_seed=seed, verbose=False,
        )
        model.fit(X_train, y_train, cat_features=[X.columns.get_loc(c) for c in CATEGORICAL_FEATURES])
        model_name = "CatBoostRegressor"
    else:
        model = Pipeline(
            steps=[
                ("preprocess", ColumnTransformer(
                    transformers=[
                        ("num", StandardScaler(), NUMERIC_FEATURES),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                    ]
                )),
                ("model", RandomForestRegressor(n_estimators=300, random_state=seed)),
            ]
        )
        model.fit(X_train, y_train)
        model_name = "RandomForestRegressor (CatBoost unavailable)"

    pred = np.clip(model.predict(X_test), 0, 1)

    # MAPE restricted to targets above 0.05 to avoid division-by-near-zero
    # distortion on low-risk items.
    mape_mask = y_test >= 0.05
    mape = float(np.mean(np.abs(y_test[mape_mask] - pred[mape_mask]) / y_test[mape_mask])) if mape_mask.any() else np.nan

    metrics = {
        "Model": model_name,
        "R²": r2_score(y_test, pred),
        "RMSE": math.sqrt(mean_squared_error(y_test, pred)),
        "MAE": mean_absolute_error(y_test, pred),
        "MAPE": mape,
        "Train rows": len(X_train),
        "Test rows": len(X_test),
    }

    gate = []
    for name, (op, threshold) in GATE_CONSTRAINTS.items():
        value = metrics[name]
        passed = (value >= threshold) if op == ">=" else (value <= threshold)
        gate.append({"Constraint": name, "Threshold": f"{op} {threshold:.2f}", "Observed": round(float(value), 4), "Status": "PASS" if passed else "FAIL"})
    gate_df = pd.DataFrame(gate)
    accepted = bool((gate_df["Status"] == "PASS").all())

    validation = report.loc[X_test.index, ["item_code", "description", "SIM", "Rs", "risk_level"]].copy()
    validation["Rs_predicted"] = pred
    validation["absolute_error"] = (validation["Rs"] - validation["Rs_predicted"]).abs()
    validation["predicted_risk_level"] = [
        classify_risk(r, s) for r, s in zip(validation["Rs_predicted"], validation["SIM"])
    ]
    return metrics, gate_df, accepted, validation


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="hero">
      <h1>{APP_TITLE}</h1>
      <p>{APP_SUBTITLE}</p>
      <p style="margin-top:0.4rem; color:#6B7280; font-size:0.9rem;">
        Research prototype — methodology demonstration on a curated BoQ dataset,
        following the workflow of Figure 1 of the research proposal.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Scientific controls")
    st.caption("Sensitivity analysis of the composite risk score weights (proposal stage 7).")
    w_pv = st.slider("Weight — price deviation |PV|", 0.0, 1.0, 0.4, 0.05)
    w_sim = st.slider("Weight — semantic risk (1 − SIM)", 0.0, 1.0, 0.4, 0.05)
    w_qr = st.slider("Weight — quantity risk |QR|", 0.0, 1.0, 0.2, 0.05)
    total_w = w_pv + w_sim + w_qr
    if total_w == 0:
        st.error("Weights must not all be zero.")
        st.stop()
    weights = (w_pv / total_w, w_sim / total_w, w_qr / total_w)
    st.caption(f"Normalized weights: {weights[0]:.2f} / {weights[1]:.2f} / {weights[2]:.2f}")

    st.divider()
    st.header("Validation settings")
    test_size = st.slider("Test set proportion", 0.15, 0.40, 0.25, 0.05)
    agreement_threshold = st.number_input("Agreement threshold |ΔRs|", 0.01, 0.20, 0.05, 0.01)
    seed = st.number_input("Random seed (re-train / tune loop)", 0, 9999, RANDOM_STATE, 1)

    st.divider()
    backend = "sbert" if SBERT_AVAILABLE else "tfidf"
    st.markdown(
        f"**Semantic backend:** {'Sentence-BERT (all-MiniLM-L6-v2)' if backend == 'sbert' else 'TF-IDF lexical similarity (calibrated)'}  \n"
        f"**Validation model:** {'CatBoost' if CATBOOST_AVAILABLE else 'Random Forest fallback'}"
    )

boq_raw, kb = load_data()
df, removed = preprocess(boq_raw)

# ---- Stage 1 ----
stage_header("1", "BoQ DATA INPUT", "Item description, quantity, unit, unit price, total cost, reference price, reference quantity")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Items loaded", len(boq_raw))
c2.metric("Valid items after preprocessing", len(df))
c3.metric("Rows removed (invalid qty/price)", len(removed))
c4.metric("Reference risk clauses", len(kb))
with st.expander("View demonstration BoQ dataset"):
    st.dataframe(df, use_container_width=True, hide_index=True)
    if len(removed):
        st.caption("Removed during preprocessing (zero or missing quantity/unit price):")
        st.dataframe(removed[["item_code", "description", "quantity", "unit_price"]], use_container_width=True, hide_index=True)

# ---- Stages 2A & 2B ----
col_a, col_b = st.columns(2)
with col_a:
    stage_header("2A", "PRICE DEVIATION (PV)", "Actual unit price compared with the reference unit price")
    st.latex(r"PV = \frac{P_{actual}}{P_{reference}} - 1")
with col_b:
    stage_header("2B", "SEMANTIC EMBEDDING", "Item description converted into an embedding vector")
    if backend == "sbert":
        st.markdown("Each description is encoded with **Sentence-BERT** (`all-MiniLM-L6-v2`), producing a 384-dimensional sentence embedding (Reimers & Gurevych, 2019).")
    else:
        st.markdown(
            "Sentence-BERT is not installed in this deployment; descriptions are vectorized with a **calibrated TF-IDF** model "
            "(unigrams and bigrams, square-root calibrated cosine similarity). Installing `sentence-transformers` enables the SBERT backend automatically."
        )

report = build_report(df, kb, weights, backend)

# ---- Stage 3 ----
stage_header("3", "SEMANTIC MATCHING (SIM)", "Best-matching ISO 31000-aligned risk clause by cosine similarity")
st.latex(r"SIM = \frac{E_{BoQ} \cdot E_{Ref}}{\lVert E_{BoQ} \rVert \, \lVert E_{Ref} \rVert}")
c1, c2 = st.columns([2, 3])
with c1:
    st.metric("Mean similarity", f"{report['SIM'].mean():.3f}")
    st.metric("Items below 0.30 (semantic uncertainty)", int((report["SIM"] < 0.30).sum()))
with c2:
    fig = px.histogram(report, x="SIM", nbins=20, title="Distribution of semantic similarity scores")
    fig.update_layout(height=280, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---- Stage 4 ----
stage_header("4", "COMPOSITE RISK SCORE", "Explainable combination of price, semantic, and quantity risk")
st.latex(
    rf"R_s = {weights[0]:.2f}\,|PV| + {weights[1]:.2f}\,(1 - SIM) + {weights[2]:.2f}\,|QR|"
    r"\qquad QR = \frac{Q_{actual}}{Q_{reference}} - 1"
)
c1, c2 = st.columns([2, 3])
with c1:
    st.metric("Mean Rs", f"{report['Rs'].mean():.3f}")
    st.metric("Max Rs", f"{report['Rs'].max():.3f}")
with c2:
    fig = px.histogram(report, x="Rs", nbins=20, title="Distribution of composite risk scores")
    fig.update_layout(height=280, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---- Stage 5 ----
stage_header("5", "CATBOOST MODEL TRAINING & VALIDATION", "Model decision gate — performance constraints determine acceptance")
st.markdown(
    """
    <div class="note">
    The machine learning layer is trained on engineered features with the formula-based
    R<sub>s</sub> as a provisional target, as specified for the prototype phase of the proposal.
    The final research version will substitute a validated historical target.
    </div>
    """,
    unsafe_allow_html=True,
)

metrics, gate_df, accepted, validation = train_validate(report, test_size, int(seed))
validation["agreement"] = np.where(validation["absolute_error"] <= agreement_threshold, "AGREE", "REVIEW")

m1, m2, m3, m4 = st.columns(4)
m1.metric("R²", f"{metrics['R²']:.3f}")
m2.metric("RMSE", f"{metrics['RMSE']:.3f}")
m3.metric("MAE", f"{metrics['MAE']:.3f}")
m4.metric("MAPE", f"{metrics['MAPE']:.1%}" if not np.isnan(metrics["MAPE"]) else "n/a")
st.caption(
    f"Model: {metrics['Model']} | Train rows: {metrics['Train rows']} | Test rows: {metrics['Test rows']} | "
    "MAPE computed on test items with Rs ≥ 0.05 to avoid division-by-near-zero distortion."
)

g1, g2 = st.columns([3, 2])
with g1:
    st.markdown("**Model performance constraints (decision gate)**")
    st.dataframe(gate_df, use_container_width=True, hide_index=True)
with g2:
    if accepted:
        st.markdown('<span class="badge-ok">MODEL ACCEPTED — used to validate Rs</span>', unsafe_allow_html=True)
        st.caption("All constraints satisfied. The predicted score validates the formula-based score.")
    else:
        st.markdown('<span class="badge-fail">MODEL NOT ACCEPTED — re-train / tune</span>', unsafe_allow_html=True)
        st.caption("One or more constraints failed. Adjust the random seed, test proportion, or features in the sidebar and the model will re-train (flowchart feedback loop).")

fig = px.scatter(
    validation, x="Rs", y="Rs_predicted", color="agreement",
    hover_data=["item_code"], title="Formula-based score vs model-predicted score (test set)",
    color_discrete_map={"AGREE": "#15803D", "REVIEW": "#B91C1C"},
)
fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#9CA3AF"))
fig.update_layout(height=380, margin=dict(t=40, b=10))
st.plotly_chart(fig, use_container_width=True)
st.markdown(
    f"**Decision rule:** |R₍s₎(formula) − R₍s₎(predicted)| ≤ {agreement_threshold:.2f} → **AGREE**; otherwise the item is flagged **REVIEW** for expert judgment."
)

# ---- Stage 6 ----
stage_header("6", "RISK LEVEL CLASSIFICATION", "Critical / High / Medium / Low / Normal — dual logic on Rs and SIM")
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(
        report, x="risk_level", title="Risk-level distribution (all items)",
        category_orders={"risk_level": RISK_LEVELS},
        color="risk_level",
        color_discrete_map={"Critical": "#B91C1C", "High": "#EA580C", "Medium": "#CA8A04", "Low": "#15803D", "Normal": "#0369A1"},
    )
    fig.update_layout(height=320, showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    levels_present = [l for l in RISK_LEVELS if l in set(validation["risk_level"]) | set(validation["predicted_risk_level"])]
    cm = pd.crosstab(validation["risk_level"], validation["predicted_risk_level"]).reindex(index=levels_present, columns=levels_present, fill_value=0)
    fig = px.imshow(cm, text_auto=True, title="Confusion matrix — formula vs predicted level (test set)", labels=dict(x="Predicted", y="Formula", color="Items"))
    fig.update_layout(height=320, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

acc = accuracy_score(validation["risk_level"], validation["predicted_risk_level"])
prec = precision_score(validation["risk_level"], validation["predicted_risk_level"], average="weighted", zero_division=0)
rec = recall_score(validation["risk_level"], validation["predicted_risk_level"], average="weighted", zero_division=0)
f1 = f1_score(validation["risk_level"], validation["predicted_risk_level"], average="weighted", zero_division=0)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Accuracy", f"{acc:.3f}")
k2.metric("Precision (weighted)", f"{prec:.3f}")
k3.metric("Recall (weighted)", f"{rec:.3f}")
k4.metric("F1-score (weighted)", f"{f1:.3f}")

# ---- Stage 7 ----
stage_header("7", "TREATMENT STRATEGY & CONTINGENCY", "ISO 31000 treatment assignment and item-level financial reserve")
st.latex(r"Contingency = Rate \times Total\ Cost")
c1, c2 = st.columns([2, 3])
with c1:
    st.metric("Total estimated contingency", f"{report['contingency_value'].sum():,.0f}")
    st.metric("Contingency as % of BoQ value", f"{report['contingency_value'].sum() / report['total_cost'].sum():.1%}")
    st.dataframe(
        pd.DataFrame({
            "Risk level": RISK_LEVELS,
            "Treatment (ISO 31000)": [TREATMENT[l] for l in RISK_LEVELS],
            "Contingency rate": [f"{RISK_RATES[l]:.0%}" for l in RISK_LEVELS],
        }),
        use_container_width=True, hide_index=True,
    )
with c2:
    agg = report.groupby("risk_level", as_index=False)["contingency_value"].sum()
    fig = px.bar(
        agg, x="risk_level", y="contingency_value", title="Contingency allocation by risk level",
        category_orders={"risk_level": RISK_LEVELS}, color="risk_level",
        color_discrete_map={"Critical": "#B91C1C", "High": "#EA580C", "Medium": "#CA8A04", "Low": "#15803D", "Normal": "#0369A1"},
    )
    fig.update_layout(height=380, showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---- Stage 8 ----
stage_header("8", "FINAL RISK REPORT", "Risk level | SIM | Matched clause | Treatment | Contingency | Recommendation")
report_cols = [
    "item_code", "description", "category", "quantity", "unit_price", "total_cost",
    "PV", "QR", "SIM", "matched_clause", "matched_risk_category",
    "Rs", "risk_level", "treatment_strategy", "contingency_rate", "contingency_value", "recommendation",
]
final_report = report[report_cols].sort_values("Rs", ascending=False).reset_index(drop=True)
st.dataframe(
    final_report.style.format({
        "quantity": "{:,.1f}", "unit_price": "{:,.2f}", "total_cost": "{:,.2f}",
        "PV": "{:+.2%}", "QR": "{:+.2%}", "SIM": "{:.3f}", "Rs": "{:.3f}",
        "contingency_rate": "{:.0%}", "contingency_value": "{:,.2f}",
    }),
    use_container_width=True, hide_index=True, height=420,
)
st.download_button(
    label="Download item-level risk report (CSV)",
    data=final_report.to_csv(index=False),
    file_name="boq_cost_risk_report.csv",
    mime="text/csv",
    type="primary",
)

# ---- Methodology footer ----
st.divider()
with st.expander("Methodology and references"):
    st.markdown(
        """
        **Workflow.** This interface reproduces the eight-stage methodology of the research proposal:
        (1) BoQ data input and preprocessing; (2A) price deviation; (2B) semantic embedding;
        (3) semantic matching against an ISO 31000-aligned construction risk knowledge base;
        (4) explainable composite risk score; (5) machine learning training and validation with a
        formal model decision gate (R² ≥ 0.70, RMSE ≤ 0.15, MAE ≤ 0.10, MAPE ≤ 10%);
        (6) five-level risk classification with regression and classification metrics;
        (7) ISO 31000 treatment assignment and item-level contingency estimation;
        (8) final explainable risk report with per-item recommendations.

        **Scope.** The demonstration dataset and formula-derived training target serve to
        illustrate the framework; the full study will substitute a validated historical
        BoQ/WorkItems dataset and labelled targets before reporting final model performance.

        **Key references.**
        - Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* arXiv:1908.10084.
        - Prokhorenkova, L., et al. (2019). *CatBoost: unbiased boosting with categorical features.* arXiv:1706.09516.
        - ISO 31000:2018. *Risk management — Guidelines.* International Organization for Standardization.
        - Barredo Arrieta, A., et al. (2020). *Explainable Artificial Intelligence (XAI).* Information Fusion, 58.
        - scikit-learn documentation — regression and classification metrics.
        """
    )
