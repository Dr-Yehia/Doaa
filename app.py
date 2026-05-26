import io
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

try:
    from catboost import CatBoostRegressor, Pool
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False

APP_TITLE = "AI-Powered BoQ Cost Risk Analysis"
APP_SUBTITLE = "Formula-based prototype with CatBoost-ready validation layer"

DEFAULT_ISO_PATH = "iso_reference.csv"
DEFAULT_SAMPLE_PATH = "sample_boq.csv"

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

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="📊")

st.markdown(
    """
    <style>
    .main { background-color: #FFFFFF; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero {
        border: 1px solid #E5E7EB;
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        margin-bottom: 1rem;
    }
    .hero h1 { margin-bottom: 0.2rem; color: #111827; }
    .hero p { color: #4B5563; font-size: 1.02rem; }
    .metric-card {
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 1rem;
        background-color: #FFFFFF;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .note {
        border-left: 4px solid #0F4C81;
        background-color: #F7F9FC;
        padding: 0.9rem 1rem;
        border-radius: 10px;
        color: #374151;
    }
    .formula {
        font-family: Georgia, serif;
        font-size: 1.07rem;
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin: 0.4rem 0 0.8rem 0;
    }
    .small-muted { color: #6B7280; font-size: 0.92rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
      <h1>{APP_TITLE}</h1>
      <p>{APP_SUBTITLE}</p>
      <div class="note">
        <b>Research prototype note:</b> the current application calculates a formula-based risk score and includes a CatBoost-ready training/validation stage. The CatBoost output is a demonstration layer until a validated historical training dataset is provided and the trained model is formally integrated.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@dataclass
class ColumnMap:
    item_code: Optional[str]
    description: str
    quantity: str
    unit_price: str
    total_cost: str
    reference_price: Optional[str]
    reference_quantity: Optional[str]
    category: Optional[str]
    unit: Optional[str]
    row_type: Optional[str]
    labor_hours: Optional[str]
    people_count: Optional[str]
    material_machine_flag: Optional[str]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def read_uploaded_file(uploaded) -> pd.DataFrame:
    if uploaded is None:
        return pd.read_csv(DEFAULT_SAMPLE_PATH)
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    raise ValueError("Unsupported file type. Please upload CSV, XLSX, or XLS.")


def load_reference_table(uploaded_ref=None) -> pd.DataFrame:
    if uploaded_ref is None:
        return pd.read_csv(DEFAULT_ISO_PATH)
    name = uploaded_ref.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_ref)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_ref)
    raise ValueError("Unsupported reference file type. Please upload CSV, XLSX, or XLS.")


def guess_col(cols: List[str], keywords: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in cols}
    for key in keywords:
        for low, original in lower_map.items():
            if key.lower() in low:
                return original
    return None


def select_column(label: str, cols: List[str], default: Optional[str], required: bool = True) -> Optional[str]:
    options = cols if required else ["-- None --"] + cols
    if default in cols:
        index = options.index(default)
    else:
        index = 0
    selected = st.selectbox(label, options=options, index=index)
    if selected == "-- None --":
        return None
    return selected


def compute_reference(series: pd.Series, group: Optional[pd.Series] = None) -> pd.Series:
    values = safe_numeric(series)
    if group is not None:
        tmp = pd.DataFrame({"value": values, "group": group.astype(str).fillna("Unknown")})
        ref = tmp.groupby("group")["value"].transform("median")
        return ref.fillna(values.median()).replace(0, np.nan)
    return pd.Series(values.median(), index=series.index).replace(0, np.nan)


def compute_semantic_similarity(descriptions: pd.Series, ref_table: pd.DataFrame) -> Tuple[np.ndarray, List[str], List[str]]:
    ref_text = (ref_table["title"].astype(str) + ". " + ref_table["text"].astype(str)).tolist()
    boq_text = descriptions.fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
    matrix = vectorizer.fit_transform(boq_text + ref_text)
    boq_matrix = matrix[: len(boq_text)]
    ref_matrix = matrix[len(boq_text) :]
    sim_matrix = cosine_similarity(boq_matrix, ref_matrix)
    best_idx = np.argmax(sim_matrix, axis=1)
    best_sim = sim_matrix[np.arange(sim_matrix.shape[0]), best_idx]
    clauses = ref_table.iloc[best_idx]["clause"].astype(str).tolist()
    titles = ref_table.iloc[best_idx]["title"].astype(str).tolist()
    return best_sim, clauses, titles


def classify_risk(rs: float, sim: float) -> str:
    if pd.isna(rs) or pd.isna(sim):
        return "Normal"
    if rs > 0.80 or sim < 0.30:
        return "Critical"
    if rs > 0.60 or sim < 0.45:
        return "High"
    if rs > 0.40 or sim < 0.60:
        return "Medium"
    if rs > 0.20:
        return "Low"
    return "Normal"


def build_report(df: pd.DataFrame, cmap: ColumnMap, ref_table: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    desc = out[cmap.description].fillna("").astype(str)
    quantity = safe_numeric(out[cmap.quantity])
    unit_price = safe_numeric(out[cmap.unit_price])
    total_cost = safe_numeric(out[cmap.total_cost])

    group = out[cmap.category] if cmap.category else None
    if cmap.reference_price:
        reference_price = safe_numeric(out[cmap.reference_price])
        reference_price = reference_price.replace(0, np.nan).fillna(compute_reference(out[cmap.unit_price], group))
    else:
        reference_price = compute_reference(out[cmap.unit_price], group)

    if cmap.reference_quantity:
        reference_quantity = safe_numeric(out[cmap.reference_quantity])
        reference_quantity = reference_quantity.replace(0, np.nan).fillna(compute_reference(out[cmap.quantity], group))
    else:
        reference_quantity = compute_reference(out[cmap.quantity], group)

    pv = (unit_price / reference_price) - 1
    qr = (quantity / reference_quantity) - 1
    sim, clauses, titles = compute_semantic_similarity(desc, ref_table)

    rs_raw = 0.4 * np.abs(pv.fillna(0)) + 0.4 * (1 - sim) + 0.2 * np.abs(qr.fillna(0))
    rs = np.clip(rs_raw, 0, 1)
    risk = [classify_risk(float(r), float(s)) for r, s in zip(rs, sim)]
    rate = pd.Series(risk).map(RISK_RATES).values
    contingency = total_cost.fillna(0).values * rate

    out["PV_price_deviation"] = pv
    out["QR_quantity_risk"] = qr
    out["SIM_semantic_similarity"] = sim
    out["matched_risk_reference"] = clauses
    out["matched_reference_title"] = titles
    out["Rs_formula_raw"] = rs_raw
    out["Rs_formula"] = rs
    out["risk_level"] = risk
    out["treatment_strategy"] = pd.Series(risk).map(TREATMENT).values
    out["contingency_rate"] = rate
    out["required_contingency"] = contingency
    out["prototype_status"] = "Formula-based output; pending validated CatBoost model integration"
    return out


def prepare_model_data(report: pd.DataFrame, cmap: ColumnMap) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    candidate_numeric = [
        cmap.quantity,
        cmap.unit_price,
        cmap.total_cost,
        cmap.labor_hours,
        cmap.people_count,
        "PV_price_deviation",
        "QR_quantity_risk",
        "SIM_semantic_similarity",
    ]
    candidate_categorical = [cmap.category, cmap.unit, cmap.row_type, cmap.material_machine_flag, "matched_risk_reference"]
    numeric_cols = [c for c in candidate_numeric if c and c in report.columns]
    categorical_cols = [c for c in candidate_categorical if c and c in report.columns]
    X = report[numeric_cols + categorical_cols].copy()
    for c in numeric_cols:
        X[c] = safe_numeric(X[c]).fillna(0)
    for c in categorical_cols:
        X[c] = X[c].fillna("Unknown").astype(str)
    y = safe_numeric(report["Rs_formula"]).fillna(0)
    return X, y, numeric_cols, categorical_cols


def train_validation_model(report: pd.DataFrame, cmap: ColumnMap, test_size: float = 0.2, random_state: int = 42):
    X, y, numeric_cols, categorical_cols = prepare_model_data(report, cmap)
    if len(report) < 8:
        raise ValueError("At least 8 rows are recommended for train/test validation. Upload a larger dataset for meaningful metrics.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    if CATBOOST_AVAILABLE:
        cat_features = [X.columns.get_loc(c) for c in categorical_cols]
        model = CatBoostRegressor(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
        )
        model.fit(X_train, y_train, cat_features=cat_features)
        pred = np.clip(model.predict(X_test), 0, 1)
        model_name = "CatBoostRegressor"
    else:
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ]
        )
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", RandomForestRegressor(n_estimators=200, random_state=random_state)),
            ]
        )
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, 1)
        model_name = "RandomForest fallback"

    rmse = math.sqrt(mean_squared_error(y_test, pred))
    metrics = {
        "Model": model_name,
        "R²": r2_score(y_test, pred),
        "RMSE": rmse,
        "MAE": mean_absolute_error(y_test, pred),
        "MAPE": mean_absolute_percentage_error(y_test.replace(0, np.nan).fillna(1e-6), pred),
        "Train rows": len(X_train),
        "Test rows": len(X_test),
    }
    validation = X_test.copy()
    validation["Rs_formula"] = y_test.values
    validation["Rs_predicted"] = pred
    validation["absolute_error"] = np.abs(validation["Rs_formula"] - validation["Rs_predicted"])
    validation["agreement"] = np.where(validation["absolute_error"] <= 0.05, "AGREE", "REVIEW")
    return model, metrics, validation


with st.sidebar:
    st.header("1. Data input")
    uploaded_file = st.file_uploader("Upload BoQ file", type=["csv", "xlsx", "xls"])
    uploaded_ref = st.file_uploader("Optional: upload risk reference table", type=["csv", "xlsx", "xls"])
    st.caption("No upload? The app uses a built-in sample dataset.")

try:
    df = read_uploaded_file(uploaded_file)
    ref_table = load_reference_table(uploaded_ref)
except Exception as exc:
    st.error(str(exc))
    st.stop()

if not {"clause", "title", "text"}.issubset(set(ref_table.columns)):
    st.error("Reference table must include: clause, title, text.")
    st.stop()

cols = df.columns.tolist()

with st.sidebar:
    st.header("2. Column mapping")
    item_code = select_column("Item code", cols, guess_col(cols, ["item_code", "ratecode", "code"]), required=False)
    description = select_column("Description", cols, guess_col(cols, ["description", "ratefinalname", "name"]), required=True)
    quantity = select_column("Quantity", cols, guess_col(cols, ["quantity", "resourcequantity"]), required=True)
    unit_price = select_column("Unit price", cols, guess_col(cols, ["unit_price", "resourcepriceperunitcurrent", "price"]), required=True)
    total_cost = select_column("Total cost", cols, guess_col(cols, ["total_cost", "totalcostperposition", "cost"]), required=True)
    reference_price = select_column("Reference price", cols, guess_col(cols, ["reference_price", "priceabstractresourceestpricemean", "mean"]), required=False)
    reference_quantity = select_column("Reference quantity", cols, guess_col(cols, ["reference_quantity", "parameterresourcequantity"]), required=False)
    category = select_column("Category / collection", cols, guess_col(cols, ["category", "collection", "masterformat"]), required=False)
    unit = select_column("Unit", cols, guess_col(cols, ["unit", "rateunit"]), required=False)
    row_type = select_column("Row type", cols, guess_col(cols, ["rowtype", "row_type"]), required=False)
    labor_hours = select_column("Labor hours", cols, guess_col(cols, ["laborhours", "labor_hours"]), required=False)
    people_count = select_column("People count", cols, guess_col(cols, ["people", "counttotalpeople"]), required=False)
    material_machine_flag = select_column("Material / machine flag", cols, guess_col(cols, ["flag", "ismaterial", "ismachine", "material_machine"]), required=False)

cmap = ColumnMap(
    item_code=item_code,
    description=description,
    quantity=quantity,
    unit_price=unit_price,
    total_cost=total_cost,
    reference_price=reference_price,
    reference_quantity=reference_quantity,
    category=category,
    unit=unit,
    row_type=row_type,
    labor_hours=labor_hours,
    people_count=people_count,
    material_machine_flag=material_machine_flag,
)

tabs = st.tabs(["Overview", "Risk Analysis", "CatBoost Validation", "Export", "Methodology & References"])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Rows loaded", f"{len(df):,}")
    with c2:
        st.metric("Columns", f"{len(df.columns):,}")
    with c3:
        st.metric("Reference clauses", f"{len(ref_table):,}")
    with c4:
        st.metric("CatBoost status", "Available" if CATBOOST_AVAILABLE else "Fallback mode")

    st.subheader("Prototype workflow")
    st.markdown(
        """
        1. Upload or load a BoQ dataset.  
        2. Map the required columns.  
        3. Calculate price deviation, quantity risk, and semantic similarity.  
        4. Compute the formula-based risk score.  
        5. Train or validate a CatBoost model when historical training data are available.  
        6. Export an item-level risk report.
        """
    )
    st.dataframe(df.head(25), use_container_width=True)

with tabs[1]:
    st.subheader("Formula-based item-level risk report")
    st.markdown(
        """
        <div class="formula">
        PV = P<sub>actual</sub> / P<sub>reference</sub> − 1<br>
        QR = Q<sub>actual</sub> / Q<sub>reference</sub> − 1<br>
        R<sub>s</sub> = 0.4|PV| + 0.4(1 − SIM) + 0.2|QR|<br>
        Contingency = Rate × Total Cost
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        report = build_report(df, cmap, ref_table)
    except Exception as exc:
        st.error(f"Could not build report: {exc}")
        st.stop()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Average Rs", f"{report['Rs_formula'].mean():.3f}")
    k2.metric("Average SIM", f"{report['SIM_semantic_similarity'].mean():.3f}")
    k3.metric("Critical items", int((report["risk_level"] == "Critical").sum()))
    k4.metric("High items", int((report["risk_level"] == "High").sum()))
    k5.metric("Total contingency", f"{report['required_contingency'].sum():,.2f}")

    fig = px.histogram(report, x="risk_level", title="Risk-level distribution", category_orders={"risk_level": ["Critical", "High", "Medium", "Low", "Normal"]})
    st.plotly_chart(fig, use_container_width=True)

    display_cols = []
    for c in [cmap.item_code, cmap.description, cmap.quantity, cmap.unit_price, cmap.total_cost]:
        if c and c in report.columns:
            display_cols.append(c)
    display_cols += [
        "PV_price_deviation",
        "QR_quantity_risk",
        "SIM_semantic_similarity",
        "matched_risk_reference",
        "Rs_formula",
        "risk_level",
        "treatment_strategy",
        "required_contingency",
        "prototype_status",
    ]
    st.dataframe(report[display_cols], use_container_width=True)
    st.session_state["report"] = report

with tabs[2]:
    st.subheader("CatBoost training and validation layer")
    st.markdown(
        """
        <div class="note">
        <b>Important:</b> this stage is designed to show the expected model workflow. In the current prototype, CatBoost can be trained using the formula-derived R<sub>s</sub> as a temporary target. The final research version should replace this with a validated historical/labelled target before claiming final model performance.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if "report" not in st.session_state:
        st.info("Run the Risk Analysis tab first.")
    else:
        report = st.session_state["report"]
        c1, c2 = st.columns([1, 3])
        with c1:
            test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
            threshold = st.number_input("Agreement threshold", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
            train_button = st.button("Train / validate model", type="primary")
        with c2:
            st.markdown(
                """
                **Decision rule:**  
                If |Rₛ(formula) − Rₛ(predicted)| ≤ threshold → **AGREE**.  
                If |Rₛ(formula) − Rₛ(predicted)| > threshold → **REVIEW / RETRAIN**.
                """
            )
        if train_button:
            try:
                model, metrics, validation = train_validation_model(report, cmap, test_size=test_size)
                validation["agreement"] = np.where(validation["absolute_error"] <= threshold, "AGREE", "REVIEW")
                st.success(f"Validation completed using {metrics['Model']}.")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("R²", f"{metrics['R²']:.3f}")
                m2.metric("RMSE", f"{metrics['RMSE']:.3f}")
                m3.metric("MAE", f"{metrics['MAE']:.3f}")
                m4.metric("MAPE", f"{metrics['MAPE']:.3f}")
                st.caption(f"Train rows: {metrics['Train rows']} | Test rows: {metrics['Test rows']}")
                st.dataframe(validation, use_container_width=True)
                fig = px.scatter(validation, x="Rs_formula", y="Rs_predicted", color="agreement", title="Formula score vs predicted score")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.warning(str(exc))

with tabs[3]:
    st.subheader("Export final report")
    if "report" not in st.session_state:
        st.info("Run the Risk Analysis tab first.")
    else:
        report = st.session_state["report"]
        buffer = io.StringIO()
        report.to_csv(buffer, index=False)
        st.download_button(
            label="Download risk report as CSV",
            data=buffer.getvalue(),
            file_name="boq_cost_risk_report.csv",
            mime="text/csv",
            type="primary",
        )
        st.dataframe(report.head(50), use_container_width=True)

with tabs[4]:
    st.subheader("Methodology")
    st.markdown(
        """
        **Price deviation** compares actual unit price with a reference price.  
        **Quantity risk** compares actual quantity with a reference quantity.  
        **Semantic similarity** uses vector similarity between the BoQ item description and a reference risk text.  
        **Composite risk score** combines price deviation, semantic distance, and quantity deviation.  
        **CatBoost validation** is included as a model-ready layer for future historical training and formal validation.
        """
    )
    st.subheader("References used for the prototype design")
    st.markdown(
        """
        - Streamlit documentation for web application deployment and file upload.  
        - Sentence-BERT paper for sentence embeddings and cosine-similarity semantic comparison.  
        - CatBoost documentation and original method papers for gradient boosting with categorical features.  
        - scikit-learn documentation for R², RMSE, MAE, and MAPE metrics.  
        - ISO 31000:2018 risk-management logic for risk treatment concepts.  
        """
    )
