# 🚚 Delivery Delay Predictor

Predict delivery time before it happens and flag deliveries with relatively high delivery-time risk, using machine learning and explainable AI (SHAP). Includes an interactive Streamlit app.

**Live demo : https://delivery-delay-predictor-g8irmmzvke8ypdau6j9865.streamlit.app/

## Overview

Delivery tracking is usually reactive: problems are noticed after an order is already late. This project predicts delivery time from order, agent, traffic, weather and location information, then groups each prediction into a **Low / Medium / High** relative risk tier so that risky deliveries can be investigated early.

**Research question:** Can machine learning accurately predict delivery time and identify deliveries with relatively high delivery-time risk using order, agent, traffic, weather and location information?

## Results

Final model: **Tuned Random Forest**, evaluated on a held-out 20% test set.

| Metric | Value |
|--------|-------|
| MAE    | 16.97 minutes |
| RMSE   | 21.93 minutes |
| R²     | 0.823 |

Models compared: Dummy baseline, Linear Regression, Decision Tree, SVR, MLP Neural Network, XGBoost and Random Forest, with 5-fold cross-validation and randomized hyperparameter search for the top two. Tuned XGBoost performed almost identically; Random Forest had slightly lower error.

**Risk tiers** (thresholds from training-set predictions only):

| Tier | Predicted delivery time |
|------|-------------------------|
| Low | ≤ 119.66 min (50th percentile) |
| Medium | 119.66 – 161.00 min |
| High | > 161.00 min (above 75th percentile) |

## Features of the app

- **Single prediction:** enter order details and get predicted minutes, a ± error range and the risk tier.
- **Explanation:** a SHAP chart shows which inputs added or saved time for that delivery.
- **Batch scoring:** upload a CSV, get predictions and risk tiers for every row, and download the results.
- **Distance input:** type kilometres or enter store and drop coordinates (Haversine formula).

## Project structure

```
delivery-delay-predictor/
├── app.py                  # Streamlit app
├── train_model.py          # Trains the model and saves artifacts/
├── requirements.txt
├── amazon_delivery.csv     # Dataset (not needed to run the app)
└── artifacts/
    ├── model.joblib            # Tuned Random Forest
    ├── preprocessor.joblib     # Fitted preprocessing pipeline
    ├── feature_names.joblib
    └── band_thresholds.joblib  # Risk tier thresholds
```

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Retrain the model

```bash
python train_model.py
```

This reads `amazon_delivery.csv`, applies the cleaning and feature engineering, trains the tuned Random Forest, prints test MAE / RMSE / R², and rewrites the four files in `artifacts/`. Keep all four files from the same run together.

## Method

1. **Data audit and cleaning:** whitespace and label fixes, date/time conversion, removal of 91 internally inconsistent agent records, correction of negative store-coordinate signs.
2. **Feature engineering:** delivery distance (Haversine), pickup wait time (with midnight rollover), order hour, day of week, weekend flag.
3. **Preprocessing:** median imputation and scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features, fitted on training data only.
4. **Modeling:** model comparison, cross-validation and hyperparameter tuning.
5. **Risk classification:** percentile-based relative risk tiers.
6. **Explainability:** SHAP (TreeExplainer) for global and per-prediction explanations.

## Dataset

Amazon Delivery Dataset on Kaggle (publisher: Sujal Suthar), 43,739 records and 16 variables. Its collection process is not independently documented, so it is treated as a public research dataset rather than verified internal Amazon data.

## Limitations

- The dataset has **no promised delivery deadline**, so risk is **relative**: High Risk means a longer predicted duration than most deliveries, not a confirmed late delivery.
- `Pickup_Wait_Minutes` is only known after pickup. Removing it barely changed accuracy (MAE 16.97 to 16.96 min), so it is not essential.
- Traffic and weather drive much of the accuracy. Without them, MAE rises to about 23.7 min (R² 0.647), so real use would need real-time or forecast feeds.
- Some groups are small (for example only 152 Semi-Urban deliveries), so related estimates are less reliable.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Altair, Streamlit, joblib.

## Team

Developed as a final data science project by Chiranjeevi Garlapati, Cuicui Zhang, Hemanth Sai Bellam and Sneha Latha Astum, with faculty mentor Clifford Whitworth, in The Anuradha and Vikas Sinha Department of Data Science.
