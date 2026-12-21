"""
Data generator and ML training pipeline for Bengaluru Used Car Price Prediction.

Generates:
- data/car_specs.json: Real-world vehicle specifications lookup table for 30 models.
- data/blr_used_cars.csv: Synthetic dataset of 12,000 Bengaluru used car listings.
- models/price_model.joblib: Trained RandomForestRegressor pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
NUM_LISTINGS = 12000
MIN_YEAR = 2014
MAX_YEAR = 2025
REFERENCE_YEAR = 2026

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

SPECS_PATH = DATA_DIR / "car_specs.json"
DATASET_PATH = DATA_DIR / "blr_used_cars.csv"
MODEL_PATH = MODELS_DIR / "price_model.joblib"

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "Swift": {
        "brand": "Maruti Suzuki",
        "body_type": "Hatchback",
        "ground_clearance_mm": 163,
        "reliability_score": 5,
        "service_cost": "Low",
        "base_price_inr": 880_000,
        "fuel_weights": {"Petrol": 0.70, "Diesel": 0.15, "CNG": 0.15},
        "auto_prob": 0.28,
        "retention_bonus": 1.04,
        "popularity": 1.4,
    },
    "Baleno": {
        "brand": "Maruti Suzuki",
        "body_type": "Hatchback",
        "ground_clearance_mm": 170,
        "reliability_score": 5,
        "service_cost": "Low",
        "base_price_inr": 960_000,
        "fuel_weights": {"Petrol": 0.72, "Diesel": 0.12, "CNG": 0.16},
        "auto_prob": 0.34,
        "retention_bonus": 1.03,
        "popularity": 1.3,
    },
    "Brezza": {
        "brand": "Maruti Suzuki",
        "body_type": "Compact SUV",
        "ground_clearance_mm": 198,
        "reliability_score": 5,
        "service_cost": "Low",
        "base_price_inr": 1_280_000,
        "fuel_weights": {"Petrol": 0.65, "Diesel": 0.22, "CNG": 0.13},
        "auto_prob": 0.35,
        "retention_bonus": 1.05,
        "popularity": 1.2,
    },
    "WagonR": {
        "brand": "Maruti Suzuki",
        "body_type": "Hatchback",
        "ground_clearance_mm": 165,
        "reliability_score": 5,
        "service_cost": "Low",
        "base_price_inr": 720_000,
        "fuel_weights": {"Petrol": 0.65, "Diesel": 0.00, "CNG": 0.35},
        "auto_prob": 0.25,
        "retention_bonus": 1.03,
        "popularity": 1.3,
    },
    "i20": {
        "brand": "Hyundai",
        "body_type": "Hatchback",
        "ground_clearance_mm": 170,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_020_000,
        "fuel_weights": {"Petrol": 0.75, "Diesel": 0.20, "CNG": 0.05},
        "auto_prob": 0.32,
        "retention_bonus": 1.00,
        "popularity": 1.2,
    },
    "Creta": {
        "brand": "Hyundai",
        "body_type": "SUV",
        "ground_clearance_mm": 190,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_680_000,
        "fuel_weights": {"Petrol": 0.52, "Diesel": 0.48, "CNG": 0.00},
        "auto_prob": 0.42,
        "retention_bonus": 1.06,
        "popularity": 1.4,
    },
    "Venue": {
        "brand": "Hyundai",
        "body_type": "Compact SUV",
        "ground_clearance_mm": 195,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_240_000,
        "fuel_weights": {"Petrol": 0.65, "Diesel": 0.35, "CNG": 0.00},
        "auto_prob": 0.38,
        "retention_bonus": 1.02,
        "popularity": 1.2,
    },
    "Verna": {
        "brand": "Hyundai",
        "body_type": "Sedan",
        "ground_clearance_mm": 170,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_520_000,
        "fuel_weights": {"Petrol": 0.62, "Diesel": 0.38, "CNG": 0.00},
        "auto_prob": 0.38,
        "retention_bonus": 0.98,
        "popularity": 0.9,
    },
    "City": {
        "brand": "Honda",
        "body_type": "Sedan",
        "ground_clearance_mm": 165,
        "reliability_score": 5,
        "service_cost": "Medium",
        "base_price_inr": 1_580_000,
        "fuel_weights": {"Petrol": 0.78, "Diesel": 0.17, "CNG": 0.05},
        "auto_prob": 0.44,
        "retention_bonus": 1.02,
        "popularity": 1.1,
    },
    "Amaze": {
        "brand": "Honda",
        "body_type": "Compact Sedan",
        "ground_clearance_mm": 170,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 960_000,
        "fuel_weights": {"Petrol": 0.74, "Diesel": 0.21, "CNG": 0.05},
        "auto_prob": 0.35,
        "retention_bonus": 1.00,
        "popularity": 1.0,
    },
    "Nexon": {
        "brand": "Tata",
        "body_type": "Compact SUV",
        "ground_clearance_mm": 208,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_260_000,
        "fuel_weights": {"Petrol": 0.58, "Diesel": 0.34, "CNG": 0.08},
        "auto_prob": 0.36,
        "retention_bonus": 1.01,
        "popularity": 1.3,
    },
    "Punch": {
        "brand": "Tata",
        "body_type": "Micro SUV",
        "ground_clearance_mm": 187,
        "reliability_score": 4,
        "service_cost": "Low",
        "base_price_inr": 890_000,
        "fuel_weights": {"Petrol": 0.76, "Diesel": 0.00, "CNG": 0.24},
        "auto_prob": 0.30,
        "retention_bonus": 1.02,
        "popularity": 1.1,
    },
    "Altroz": {
        "brand": "Tata",
        "body_type": "Hatchback",
        "ground_clearance_mm": 165,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 920_000,
        "fuel_weights": {"Petrol": 0.66, "Diesel": 0.19, "CNG": 0.15},
        "auto_prob": 0.24,
        "retention_bonus": 0.99,
        "popularity": 0.9,
    },
    "XUV300": {
        "brand": "Mahindra",
        "body_type": "Compact SUV",
        "ground_clearance_mm": 180,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_240_000,
        "fuel_weights": {"Petrol": 0.55, "Diesel": 0.45, "CNG": 0.00},
        "auto_prob": 0.28,
        "retention_bonus": 0.99,
        "popularity": 0.9,
    },
    "XUV700": {
        "brand": "Mahindra",
        "body_type": "SUV",
        "ground_clearance_mm": 200,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 2_450_000,
        "fuel_weights": {"Petrol": 0.35, "Diesel": 0.65, "CNG": 0.00},
        "auto_prob": 0.55,
        "retention_bonus": 1.06,
        "popularity": 1.1,
    },
    "Thar": {
        "brand": "Mahindra",
        "body_type": "SUV",
        "ground_clearance_mm": 226,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_750_000,
        "fuel_weights": {"Petrol": 0.40, "Diesel": 0.60, "CNG": 0.00},
        "auto_prob": 0.48,
        "retention_bonus": 1.10,
        "popularity": 1.2,
    },
    "Bolero": {
        "brand": "Mahindra",
        "body_type": "SUV",
        "ground_clearance_mm": 180,
        "reliability_score": 4,
        "service_cost": "Low",
        "base_price_inr": 1_220_000,
        "fuel_weights": {"Petrol": 0.05, "Diesel": 0.95, "CNG": 0.00},
        "auto_prob": 0.05,
        "retention_bonus": 1.02,
        "popularity": 0.8,
    },
    "Innova Crysta": {
        "brand": "Toyota",
        "body_type": "MPV",
        "ground_clearance_mm": 178,
        "reliability_score": 5,
        "service_cost": "Medium",
        "base_price_inr": 2_650_000,
        "fuel_weights": {"Petrol": 0.18, "Diesel": 0.82, "CNG": 0.00},
        "auto_prob": 0.40,
        "retention_bonus": 1.12,
        "popularity": 1.1,
    },
    "Fortuner": {
        "brand": "Toyota",
        "body_type": "SUV",
        "ground_clearance_mm": 225,
        "reliability_score": 5,
        "service_cost": "Medium",
        "base_price_inr": 4_200_000,
        "fuel_weights": {"Petrol": 0.15, "Diesel": 0.85, "CNG": 0.00},
        "auto_prob": 0.62,
        "retention_bonus": 1.15,
        "popularity": 1.0,
    },
    "Glanza": {
        "brand": "Toyota",
        "body_type": "Hatchback",
        "ground_clearance_mm": 170,
        "reliability_score": 5,
        "service_cost": "Low",
        "base_price_inr": 950_000,
        "fuel_weights": {"Petrol": 0.80, "Diesel": 0.00, "CNG": 0.20},
        "auto_prob": 0.34,
        "retention_bonus": 1.03,
        "popularity": 0.9,
    },
    "Seltos": {
        "brand": "Kia",
        "body_type": "SUV",
        "ground_clearance_mm": 190,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_690_000,
        "fuel_weights": {"Petrol": 0.56, "Diesel": 0.44, "CNG": 0.00},
        "auto_prob": 0.42,
        "retention_bonus": 1.04,
        "popularity": 1.1,
    },
    "Sonet": {
        "brand": "Kia",
        "body_type": "Compact SUV",
        "ground_clearance_mm": 205,
        "reliability_score": 4,
        "service_cost": "Medium",
        "base_price_inr": 1_220_000,
        "fuel_weights": {"Petrol": 0.60, "Diesel": 0.40, "CNG": 0.00},
        "auto_prob": 0.38,
        "retention_bonus": 1.03,
        "popularity": 1.0,
    },
    "Polo": {
        "brand": "Volkswagen",
        "body_type": "Hatchback",
        "ground_clearance_mm": 165,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 1_040_000,
        "fuel_weights": {"Petrol": 0.72, "Diesel": 0.28, "CNG": 0.00},
        "auto_prob": 0.30,
        "retention_bonus": 0.94,
        "popularity": 0.9,
    },
    "Rapid": {
        "brand": "Skoda",
        "body_type": "Sedan",
        "ground_clearance_mm": 168,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 1_280_000,
        "fuel_weights": {"Petrol": 0.65, "Diesel": 0.35, "CNG": 0.00},
        "auto_prob": 0.32,
        "retention_bonus": 0.91,
        "popularity": 0.7,
    },
    # Luxury / Premium Segment (BMW, Mercedes-Benz, Audi)
    "3 Series": {
        "brand": "BMW",
        "body_type": "Luxury Sedan",
        "ground_clearance_mm": 140,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 5_800_000,
        "fuel_weights": {"Petrol": 0.55, "Diesel": 0.45, "CNG": 0.00},
        "auto_prob": 0.98,
        "retention_bonus": 0.88,
        "popularity": 0.7,
    },
    "X1": {
        "brand": "BMW",
        "body_type": "Luxury SUV",
        "ground_clearance_mm": 183,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 5_200_000,
        "fuel_weights": {"Petrol": 0.45, "Diesel": 0.55, "CNG": 0.00},
        "auto_prob": 0.98,
        "retention_bonus": 0.90,
        "popularity": 0.7,
    },
    "C-Class": {
        "brand": "Mercedes-Benz",
        "body_type": "Luxury Sedan",
        "ground_clearance_mm": 142,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 6_200_000,
        "fuel_weights": {"Petrol": 0.52, "Diesel": 0.48, "CNG": 0.00},
        "auto_prob": 0.99,
        "retention_bonus": 0.87,
        "popularity": 0.7,
    },
    "GLA": {
        "brand": "Mercedes-Benz",
        "body_type": "Luxury SUV",
        "ground_clearance_mm": 183,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 5_400_000,
        "fuel_weights": {"Petrol": 0.48, "Diesel": 0.52, "CNG": 0.00},
        "auto_prob": 0.98,
        "retention_bonus": 0.89,
        "popularity": 0.6,
    },
    "A4": {
        "brand": "Audi",
        "body_type": "Luxury Sedan",
        "ground_clearance_mm": 145,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 5_100_000,
        "fuel_weights": {"Petrol": 0.60, "Diesel": 0.40, "CNG": 0.00},
        "auto_prob": 0.98,
        "retention_bonus": 0.84,
        "popularity": 0.6,
    },
    "Q3": {
        "brand": "Audi",
        "body_type": "Luxury SUV",
        "ground_clearance_mm": 170,
        "reliability_score": 3,
        "service_cost": "High",
        "base_price_inr": 4_950_000,
        "fuel_weights": {"Petrol": 0.50, "Diesel": 0.50, "CNG": 0.00},
        "auto_prob": 0.98,
        "retention_bonus": 0.86,
        "popularity": 0.6,
    },
}

VARIANT_MULTIPLIERS: dict[str, float] = {
    "Base": 0.90,
    "Mid": 1.00,
    "Top End": 1.13,
}
VARIANT_WEIGHTS: list[float] = [0.25, 0.45, 0.30]

YEAR_WEIGHTS: dict[int, float] = {
    2014: 0.04,
    2015: 0.05,
    2016: 0.07,
    2017: 0.09,
    2018: 0.11,
    2019: 0.12,
    2020: 0.11,
    2021: 0.12,
    2022: 0.12,
    2023: 0.09,
    2024: 0.05,
    2025: 0.03,
}


def save_car_specs(catalog: dict[str, dict[str, Any]], output_path: Path) -> None:
    specs = {
        model: {
            "brand": info["brand"],
            "body_type": info["body_type"],
            "ground_clearance_mm": info["ground_clearance_mm"],
            "reliability_score": info["reliability_score"],
            "service_cost": info["service_cost"],
            "base_price_inr": info["base_price_inr"],
        }
        for model, info in catalog.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2)


def compute_selling_price(
    rng: np.random.Generator,
    base_price_inr: float,
    retention_bonus: float,
    age: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_count: int,
    variant: str,
) -> int:
    annual_decay = 0.095 if age <= 4 else 0.082
    depreciation_factor = max((1.0 - annual_decay) ** age, 0.22)
    variant_multiplier = VARIANT_MULTIPLIERS[variant]
    fuel_multiplier = {"Petrol": 1.00, "Diesel": 1.09, "CNG": 0.97}[fuel_type]
    transmission_multiplier = 1.10 if transmission == "Automatic" else 1.00
    owner_multiplier = {1: 1.00, 2: 0.93, 3: 0.85}[owner_count]

    expected_km = max(age * 10_500, 5_000)
    km_diff_ratio = (km_driven - expected_km) / 100_000.0
    km_multiplier = float(np.clip(1.0 - 0.14 * km_diff_ratio, 0.78, 1.06))

    noise = float(np.clip(rng.normal(loc=1.0, scale=0.085), 0.72, 1.32))

    condition_roll = float(rng.random())
    if condition_roll < 0.14:
        condition_factor = float(rng.uniform(0.70, 0.85))
    elif condition_roll < 0.24:
        condition_factor = float(rng.uniform(1.12, 1.24))
    else:
        condition_factor = 1.00

    raw_price = (
        base_price_inr
        * variant_multiplier
        * retention_bonus
        * depreciation_factor
        * fuel_multiplier
        * transmission_multiplier
        * owner_multiplier
        * km_multiplier
        * noise
        * condition_factor
    )
    return int(max(round(raw_price / 1000) * 1000, 150_000))


def generate_listings(
    catalog: dict[str, dict[str, Any]], n_samples: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    models = list(catalog.keys())
    model_probs = np.array([catalog[m]["popularity"] for m in models], dtype=float)
    model_probs /= model_probs.sum()

    years = np.array(list(YEAR_WEIGHTS.keys()), dtype=int)
    year_probs = np.array(list(YEAR_WEIGHTS.values()), dtype=float)
    year_probs /= year_probs.sum()

    chosen_models = rng.choice(models, size=n_samples, p=model_probs)
    chosen_years = rng.choice(years, size=n_samples, p=year_probs)
    variants = list(VARIANT_MULTIPLIERS.keys())

    records: list[dict[str, Any]] = []
    for model, year in zip(chosen_models, chosen_years):
        spec = catalog[model]
        age = REFERENCE_YEAR - int(year)
        variant = str(rng.choice(variants, p=VARIANT_WEIGHTS))

        fuels = list(spec["fuel_weights"].keys())
        f_probs = np.array(list(spec["fuel_weights"].values()), dtype=float)
        f_probs /= f_probs.sum()
        fuel_type = str(rng.choice(fuels, p=f_probs))

        auto_prob = min(spec["auto_prob"] + max(0, (int(year) - 2018)) * 0.015, 0.99)
        transmission = "Automatic" if rng.random() < auto_prob else "Manual"

        if age <= 2:
            owner_probs = [0.92, 0.08, 0.00]
        elif age <= 5:
            owner_probs = [0.76, 0.21, 0.03]
        elif age <= 8:
            owner_probs = [0.55, 0.35, 0.10]
        else:
            owner_probs = [0.35, 0.44, 0.21]
        owner_count = int(rng.choice([1, 2, 3], p=owner_probs))

        annual_km_mean = 12_500 if fuel_type in ("Diesel", "CNG") else 9_800
        annual_km = max(3_000.0, float(rng.normal(loc=annual_km_mean, scale=3_200)))
        km_driven = int(np.clip(round(age * annual_km / 500) * 500, 1_500, 190_000))

        selling_price_inr = compute_selling_price(
            rng=rng,
            base_price_inr=spec["base_price_inr"],
            retention_bonus=spec["retention_bonus"],
            age=age,
            km_driven=km_driven,
            fuel_type=fuel_type,
            transmission=transmission,
            owner_count=owner_count,
            variant=variant,
        )

        records.append(
            {
                "brand": spec["brand"],
                "model": model,
                "variant": variant,
                "year": int(year),
                "km_driven": km_driven,
                "fuel_type": fuel_type,
                "transmission": transmission,
                "owner_count": owner_count,
                "selling_price_inr": selling_price_inr,
            }
        )

    return pd.DataFrame(records)


def _make_preprocessor(
    categorical_cols: list[str], numeric_cols: list[str], scale_numeric: bool = False
) -> ColumnTransformer:
    num_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
            ("num", num_transformer, numeric_cols),
        ]
    )


def _evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: KFold,
) -> dict[str, Any]:
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"r2": "r2", "neg_mae": "neg_mean_absolute_error"},
        n_jobs=-1,
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    return {
        "name": name,
        "pipeline": pipeline,
        "cv_r2_mean": float(cv_results["test_r2"].mean()),
        "cv_r2_std": float(cv_results["test_r2"].std()),
        "cv_mae_mean": float(-cv_results["test_neg_mae"].mean()),
        "test_r2": float(r2_score(y_test, y_pred)),
        "test_mae": float(mean_absolute_error(y_test, y_pred)),
    }


def train_and_evaluate(df: pd.DataFrame, model_path: Path, seed: int) -> None:
    feature_cols = ["brand", "model", "variant", "year", "km_driven", "fuel_type", "transmission", "owner_count"]
    categorical_cols = ["brand", "model", "variant", "fuel_type", "transmission"]
    numeric_cols = ["year", "km_driven", "owner_count"]

    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df["selling_price_inr"], test_size=0.20, random_state=seed
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", _make_preprocessor(categorical_cols, numeric_cols, scale_numeric=False)),
            ("regressor", RandomForestRegressor(n_estimators=200, max_depth=18, min_samples_leaf=5, random_state=seed, n_jobs=-1)),
        ]
    )

    rf_metrics = _evaluate_pipeline("Random Forest", rf_pipeline, X_train, y_train, X_test, y_test, cv)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_metrics["pipeline"], model_path)

    print(f"Dataset generated: {len(df):,} rows across {df['model'].nunique()} models")
    print(f"5-Fold CV R2     : {rf_metrics['cv_r2_mean']:.4f} +/- {rf_metrics['cv_r2_std']:.4f}")
    print(f"Test R2          : {rf_metrics['test_r2']:.4f} | Test MAE: INR {rf_metrics['test_mae']:,.0f}")
    print(f"Saved model to   : {model_path}")


def main() -> None:
    save_car_specs(MODEL_CATALOG, SPECS_PATH)
    df = generate_listings(MODEL_CATALOG, n_samples=NUM_LISTINGS, seed=RANDOM_SEED)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Saved car specs to: {SPECS_PATH}")
    print(f"Saved dataset to  : {DATASET_PATH}")
    train_and_evaluate(df, MODEL_PATH, seed=RANDOM_SEED)


if __name__ == "__main__":
    main()