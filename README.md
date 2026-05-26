# AI-Powered BoQ Cost Risk Analysis Prototype

A Streamlit prototype for item-level Bill of Quantities (BoQ) cost risk analysis. The app calculates price deviation, semantic similarity, quantity risk, composite risk score, risk classification, treatment strategy, contingency, and optional CatBoost validation/training.

## Features

- Upload CSV/XLSX BoQ files.
- Map flexible column names from your dataset.
- Calculate:
  - Price deviation: `PV = P_actual / P_reference - 1`
  - Quantity risk: `QR = Q_actual / Q_reference - 1`
  - Semantic similarity: cosine similarity between BoQ item description and ISO-style risk reference clauses.
  - Composite risk score: `Rs = 0.4|PV| + 0.4(1 - SIM) + 0.2|QR|`
  - Contingency: `Contingency = Rate × Total Cost`
- Train/validate a CatBoost model using formula-based `Rs` as a temporary target.
- Compute validation metrics: R², RMSE, MAE, and MAPE.
- Export final item-level risk report as CSV.

## Important research note

The current prototype produces formula-based risk outputs and can train a demonstration CatBoost model using the formula-derived target. This output should be treated as a decision-support prototype until a validated historical labelled dataset is used to train and integrate the final model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload `app.py`, `requirements.txt`, `iso_reference.csv`, `sample_boq.csv`, and `.streamlit/config.toml`.
3. Go to Streamlit Community Cloud.
4. Select the repository and set the main file path to `app.py`.
5. Deploy.

## Main references

- Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.
- CatBoost: unbiased boosting with categorical features.
- ISO 31000:2018 risk-management principles.
- scikit-learn regression metrics documentation.
- Streamlit documentation.
