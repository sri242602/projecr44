"""
train_and_export.py
--------------------
Regenerates `preprocessor.pkl` and `best_xgboost_model_from_this_cell.pkl`
from the California Housing Prices dataset, exactly mirroring the steps
in `network_house_price_predection.ipynb`:

  1. Download housing.csv (Aurélien Géron's classic California housing
     dataset — same one your notebook used) if it isn't already present.
  2. Feature-engineer: rooms_per_household, bedrooms_per_room,
     population_per_household  (cell 11)
  3. Train/test split, 80/20, random_state=42                 (cell 13)
  4. Build + fit the ColumnTransformer: median-impute + scale numeric
     columns, one-hot encode `ocean_proximity`                (cell 14)
  5. Log1p-transform the target                                (cell 14)
  6. Train an XGBRegressor on the preprocessed features / log target,
     matching cell 27's training call
  7. Save both `preprocessor.pkl` and `best_xgboost_model_from_this_cell.pkl`
     to disk — a matched pair, guaranteed compatible with app.py

Run with:
    python train_and_export.py

Optional flags:
    --csv PATH        use a local housing.csv instead of downloading it
    --out-dir PATH     where to write the .pkl files (default: current dir)
"""

import argparse
import os
import pickle
import urllib.request

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

HOUSING_CSV_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/"
    "datasets/housing/housing.csv"
)


def download_housing_csv(dest_path: str) -> str:
    print(f"Downloading housing.csv from:\n  {HOUSING_CSV_URL}")
    urllib.request.urlretrieve(HOUSING_CSV_URL, dest_path)
    print(f"Saved to {dest_path}")
    return dest_path


def load_data(csv_path: str | None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = "housing.csv"
        if not os.path.exists(csv_path):
            download_housing_csv(csv_path)
        else:
            print(f"Found existing {csv_path}, using it as-is.")
    elif not os.path.exists(csv_path):
        raise FileNotFoundError(f"--csv path does not exist: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["rooms_per_household"] = data["total_rooms"] / data["households"]
    data["bedrooms_per_room"] = data["total_bedrooms"] / data["total_rooms"]
    data["population_per_household"] = data["population"] / data["households"]
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="Path to a local housing.csv")
    parser.add_argument("--out-dir", default=".", help="Output directory for .pkl files")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1-2. Load + feature engineer -------------------------------------------------
    df = load_data(args.csv)
    data = engineer_features(df)

    X = data.drop("median_house_value", axis=1)
    y = data["median_house_value"]

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = ["ocean_proximity"]
    print("Numeric features:", num_features)
    print("Categorical features:", cat_features)

    # 3. Split -----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

    # 4. Preprocessor ------------------------------------------------------------
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ])

    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)
    print("Processed train shape:", X_train_prep.shape)

    # 5. Log-transform target -----------------------------------------------------
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)

    # 6. Train XGBoost (mirrors cell 27) ------------------------------------------
    model = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train_prep, y_train_log)

    # Evaluate ---------------------------------------------------------------------
    y_pred_log = model.predict(X_test_prep)
    y_pred = np.expm1(y_pred_log)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\nHoldout performance -> RMSE: {rmse:,.2f} | MAE: {mae:,.2f} | R2: {r2:.4f}")

    # 7. Save matched pair -----------------------------------------------------------
    model_path = os.path.join(args.out_dir, "best_xgboost_model_from_this_cell.pkl")
    prep_path = os.path.join(args.out_dir, "preprocessor.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(prep_path, "wb") as f:
        pickle.dump(preprocessor, f)

    print(f"\nSaved model        -> {model_path}")
    print(f"Saved preprocessor  -> {prep_path}")
    print("\nThese two files are a matched pair — copy both into your Streamlit")
    print("app's folder (alongside app.py) so predictions are consistent.")


if __name__ == "__main__":
    main()
