# AI-Powered BoQ Cost Risk Analysis — Research Prototype

A single-page Streamlit application that demonstrates, stage by stage, the methodology of the research proposal *"AI-Powered Cost Risk Analysis of Bill of Quantities Items Using Semantic Text Matching, Machine Learning Validation, and Risk-Based Contingency Estimation"*.

The interface mirrors the **BoQ Cost Risk Analysis Workflow** (Figure 1 of the proposal). Every numbered stage of the flowchart is rendered as a sequential section, computed automatically on a curated demonstration dataset embedded in the repository — **no file input is required**.

## Workflow stages

| Stage | Description |
|-------|-------------|
| 1 | BoQ data input and preprocessing (invalid rows removed, missing references imputed) |
| 2A | Price deviation: `PV = P_actual / P_reference − 1` |
| 2B | Semantic embedding of item descriptions (Sentence-BERT, with calibrated TF-IDF fallback) |
| 3 | Semantic matching against an ISO 31000-aligned construction risk knowledge base (cosine similarity) |
| 4 | Composite risk score: `Rs = 0.4·\|PV\| + 0.4·(1 − SIM) + 0.2·\|QR\|` (weights adjustable for sensitivity analysis) |
| 5 | CatBoost training and validation with a formal **model decision gate**: R² ≥ 0.70, RMSE ≤ 0.15, MAE ≤ 0.10, MAPE ≤ 10% — Accepted / Not Accepted with a re-train loop |
| 6 | Five-level risk classification (Critical/High/Medium/Low/Normal) with regression **and** classification metrics (accuracy, precision, recall, F1, confusion matrix) |
| 7 | ISO 31000 treatment strategy and item-level contingency: `Contingency = Rate × Total Cost` |
| 8 | Final explainable item-level risk report with per-item recommendations, downloadable as CSV |

## Semantic backend

- **Sentence-BERT** (`all-MiniLM-L6-v2`) is used automatically when `sentence-transformers` is installed (uncomment the line in `requirements.txt`).
- Otherwise the app falls back to a **calibrated TF-IDF** lexical similarity (square-root calibration keeps the classification thresholds of the proposal applicable). The active backend is always displayed in the sidebar.

## Repository contents

- `app.py` — the application (all computation in pure functions, UI mirrors the flowchart).
- `sample_boq.csv` — curated demonstration BoQ dataset (40 valid items across 13 work categories, plus 2 deliberately invalid rows to demonstrate preprocessing).
- `iso_reference.csv` — construction risk knowledge base: 13 risk clauses written in construction vocabulary and mapped to ISO 31000:2018 clauses.
- `.streamlit/config.toml` — theme configuration.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

Point the deployment at `app.py`. The default (TF-IDF fallback) deployment is lightweight; enable SBERT by uncommenting `sentence-transformers` in `requirements.txt` if the hosting plan allows the PyTorch dependency.

## Research scope note

The demonstration dataset and the formula-derived training target serve to illustrate the framework. The full study will substitute a validated historical BoQ/WorkItems dataset and labelled targets before reporting final model performance.

## Key references

- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* arXiv:1908.10084.
- Prokhorenkova, L., et al. (2019). *CatBoost: unbiased boosting with categorical features.* arXiv:1706.09516.
- ISO 31000:2018. *Risk management — Guidelines.*
- Barredo Arrieta, A., et al. (2020). *Explainable Artificial Intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI.* Information Fusion, 58.
- scikit-learn documentation — regression and classification metrics.
