# GlucoVision AI — Streamlit prototype

A Python-only Streamlit demonstration for the VVIT mini-project:
**Interpretable TCN for Glucose Forecasting and Hypo-/Hyperglycemia Detection in Type 1 Diabetes**.

## Features
- CGM CSV upload and column mapping
- 30-minute and 60-minute glucose forecasting
- Hypoglycemia (<70 mg/dL) and hyperglycemia (>180 mg/dL) research flags
- Chronological holdout evaluation: RMSE, MAE, alert precision, sensitivity and F1
- Model feature-importance visualization
- Generated demonstration data (clearly labelled as synthetic)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `app.py` and `requirements.txt` (README is optional).
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose the repository, branch, and `app.py` as the main file.
5. Click **Deploy**.

## CSV format
The app can map your own column names. A simple format is:
- `timestamp`
- `glucose` (mg/dL)
- `insulin` (optional)
- `carbs` (optional)

The forecasting pipeline assumes a regular CGM sampling interval selected in the sidebar (default 5 minutes). The 30-minute and 60-minute targets are created by shifting 6 and 12 rows at 5-minute sampling.

## Important research limitations
This is a deployable prototype, not the completed research pipeline in the synopsis. It uses scikit-learn Gradient Boosting, Random Forest or Extra Trees models. It does **not** implement TCN, GRU, CNN-GRU, XGBoost, SHAP, or Clarke Error Grid evaluation. Feature importance is not SHAP. The sample data is synthetic and is not clinical evidence. Do not use this app for diagnosis, insulin dosing, treatment, or other medical decisions.

For the full project, train and validate the proposed architectures on the approved OhioT1DM dataset with patient-wise/time-ordered splits, physiology checks, SHAP explanations and clinical safety evaluation. OhioT1DM access is subject to its data-use agreement.
