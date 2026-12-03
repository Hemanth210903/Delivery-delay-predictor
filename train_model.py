

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "amazon_delivery.csv"
ART = Path("artifacts")
ART.mkdir(exist_ok=True)

NUMERICAL = ["Agent_Age", "Agent_Rating", "Delivery_Distance_km",
             "Pickup_Wait_Minutes", "Order_Hour", "Is_Weekend"]
CATEGORICAL = ["Weather", "Traffic", "Vehicle", "Area", "Category", "Order_DayOfWeek"]
TARGET = "Delivery_Time"


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    a = np.clip(a, 0, 1)
    return 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ------------------------------------------------------------------ cleaning
print(f"Loading {CSV_PATH} ...")
df = pd.read_csv(CSV_PATH)

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
df["Area"] = df["Area"].replace({"Metropolitian": "Metropolitan"})
df = df.replace({"NaN": np.nan, "nan": np.nan, "": np.nan})

df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
df["Order_Time"] = pd.to_datetime(df["Order_Time"], format="%H:%M:%S", errors="coerce")
df["Pickup_Time"] = pd.to_datetime(df["Pickup_Time"], format="%H:%M:%S", errors="coerce")

# Remove internally inconsistent agent records (age < 18 or rating > 5)
df = df.loc[~((df["Agent_Age"] < 18) | (df["Agent_Rating"] > 5))].copy()

# Fix negative store coordinate signs
df["Store_Latitude"] = df["Store_Latitude"].abs()
df["Store_Longitude"] = df["Store_Longitude"].abs()

# ------------------------------------------------------- feature engineering
df["Delivery_Distance_km"] = haversine_km(
    df["Store_Latitude"], df["Store_Longitude"], df["Drop_Latitude"], df["Drop_Longitude"]
)

order_min = df["Order_Time"].dt.hour * 60 + df["Order_Time"].dt.minute
pickup_min = df["Pickup_Time"].dt.hour * 60 + df["Pickup_Time"].dt.minute
wait = pickup_min - order_min
wait.loc[wait < 0] += 24 * 60  # midnight rollover
df["Pickup_Wait_Minutes"] = wait

df["Order_Hour"] = df["Order_Time"].dt.hour
df["Order_DayOfWeek"] = df["Order_Date"].dt.day_name()
df["Is_Weekend"] = (df["Order_Date"].dt.dayofweek >= 5).astype(int)

X = df[NUMERICAL + CATEGORICAL].copy()
y = df[TARGET].copy()
print(f"Modeling rows: {len(X):,}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

# ------------------------------------------------------------- preprocessing
numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())])
categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
preprocessor = ColumnTransformer([("num", numeric_transformer, NUMERICAL),
                                  ("cat", categorical_transformer, CATEGORICAL)])

X_train_t = preprocessor.fit_transform(X_train)
X_test_t = preprocessor.transform(X_test)

# ------------------------------------------- tuned Random Forest (from notebook)
print("Training Random Forest (this can take a few minutes)...")
model = RandomForestRegressor(
    n_estimators=400,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=4,
    max_features=0.7,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
model.fit(X_train_t, y_train)

pred = model.predict(X_test_t)
print(f"Test MAE  : {mean_absolute_error(y_test, pred):.3f} min")
print(f"Test RMSE : {np.sqrt(mean_squared_error(y_test, pred)):.3f} min")
print(f"Test R2   : {r2_score(y_test, pred):.3f}")

# ------------------------------------------- risk thresholds (TRAIN predictions)
train_pred = model.predict(X_train_t)
bands = {
    "p50": float(np.percentile(train_pred, 50)),
    "p75": float(np.percentile(train_pred, 75)),
}
print(f"Risk thresholds: Low <= {bands['p50']:.2f} < Medium <= {bands['p75']:.2f} < High")

# --------------------------------------------------------------------- save
joblib.dump(model, ART / "model.joblib", compress=3)
joblib.dump(preprocessor, ART / "preprocessor.joblib")
joblib.dump(list(preprocessor.get_feature_names_out()), ART / "feature_names.joblib")
joblib.dump(bands, ART / "band_thresholds.joblib")

size_mb = (ART / "model.joblib").stat().st_size / 1e6
print(f"\nSaved 4 files to {ART}/  (model.joblib = {size_mb:.0f} MB)")