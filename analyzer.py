"""
Core analysis module for CarSense (Indian Used Car Evaluation).

Loads the trained price prediction pipeline (`models/price_model.joblib`),
vehicle specs (`data/car_specs.json`), and listings (`data/blr_used_cars.csv`) to provide:
1. Fair price prediction and deal verdict (`evaluate_price`)
2. Feature-by-feature price breakdown (`explain_price_factors`)
3. Odometer tampering risk and wear alerts (`analyze_odometer_and_wear`)
4. Road suitability score and inspection checklist (`calculate_blr_suitability`)
5. 3-year running and ownership cost (`calculate_3yr_tco`)
6. Out-of-state road tax calculator (`calculate_rto_penalty`)
7. Same-budget alternative recommendations (`recommend_alternatives`)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from pprint import pprint
from typing import Any

import joblib
import pandas as pd

REFERENCE_YEAR = 2026

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "price_model.joblib"
SPECS_PATH = BASE_DIR / "data" / "car_specs.json"
DATASET_PATH = BASE_DIR / "data" / "blr_used_cars.csv"

VARIANT_MULTIPLIERS: dict[str, float] = {
    "Base": 0.90,
    "Mid": 1.00,
    "Top End": 1.13,
}

# Reference retail fuel rates (INR per litre / kg)
INDIA_FUEL_RATES: dict[str, float] = {
    "Petrol": 103.0,
    "Diesel": 89.0,
    "CNG": 85.0,
}

# Baseline claimed/highway-mixed fuel economy by body type (km/L or km/kg)
BASE_MILEAGE_BY_BODY: dict[str, dict[str, float]] = {
    "Hatchback": {"Petrol": 18.0, "Diesel": 22.0, "CNG": 25.0},
    "Compact Sedan": {"Petrol": 17.5, "Diesel": 21.5, "CNG": 24.5},
    "Sedan": {"Petrol": 16.0, "Diesel": 20.0, "CNG": 23.0},
    "Micro SUV": {"Petrol": 16.5, "Diesel": 20.0, "CNG": 23.5},
    "Compact SUV": {"Petrol": 15.8, "Diesel": 19.5, "CNG": 22.5},
    "SUV": {"Petrol": 13.8, "Diesel": 17.2, "CNG": 19.5},
    "MPV": {"Petrol": 11.5, "Diesel": 14.5, "CNG": 17.0},
}

# State lifetime tax age-depreciation multipliers (defaulting to Karnataka-style schedule)
STATE_TAX_AGE_DEPRECIATION: list[tuple[int, float]] = [
    (2, 0.93),
    (3, 0.87),
    (4, 0.81),
    (5, 0.75),
    (6, 0.69),
    (7, 0.64),
    (8, 0.59),
    (9, 0.54),
    (10, 0.49),
    (11, 0.45),
    (12, 0.41),
    (13, 0.37),
    (14, 0.33),
    (15, 0.29),
]


def _train_fallback_price_model(dataset_path: Path = DATASET_PATH):
    """Train a RandomForest pipeline from the bundled CSV when joblib loading fails."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df = pd.read_csv(dataset_path)
    target_col = "selling_price_inr" if "selling_price_inr" in df.columns else "price_inr"
    cat_cols = [c for c in ["brand", "model", "variant", "fuel_type", "transmission"] if c in df.columns]
    num_cols = [c for c in ["year", "owner_count", "km_driven"] if c in df.columns]

    X = df[cat_cols + num_cols]
    y = df[target_col]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=18,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X, y)
    return model


@lru_cache(maxsize=1)
def load_price_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        # Fallback if the saved .joblib doesn't match Streamlit's Python/library versions
        return _train_fallback_price_model(DATASET_PATH)


@lru_cache(maxsize=1)
def load_car_specs(specs_path: Path = SPECS_PATH) -> dict[str, dict[str, Any]]:
    """Load and cache the vehicle specifications lookup table from JSON."""
    if not specs_path.exists():
        raise FileNotFoundError(f"Car specs lookup not found at {specs_path}")
    with specs_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_listings_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load and cache the listings CSV dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Listings dataset not found at {dataset_path}")
    return pd.read_csv(dataset_path)


def get_model_specs(model: str) -> dict[str, Any]:
    """Return specifications for a given car model, raising a clear error if unknown."""
    specs = load_car_specs()
    if model not in specs:
        available = ", ".join(sorted(specs.keys()))
        raise ValueError(f"Unknown model '{model}'. Available models: {available}")
    return specs[model]


def _build_feature_row(
    brand: str,
    model: str,
    variant: str,
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_count: int,
) -> dict[str, Any]:
    return {
        "brand": brand,
        "model": model,
        "variant": variant,
        "year": int(year),
        "km_driven": int(km_driven),
        "fuel_type": fuel_type,
        "transmission": transmission,
        "owner_count": int(owner_count),
    }


def evaluate_price(
    model: str,
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_count: int,
    asking_price_inr: float,
    variant: str = "Mid",
) -> dict[str, Any]:
    """Predict fair market price and classify the asking price deal verdict."""
    spec = get_model_specs(model)
    pipeline = load_price_model()

    features = pd.DataFrame(
        [
            _build_feature_row(
                brand=spec["brand"],
                model=model,
                variant=variant,
                year=year,
                km_driven=km_driven,
                fuel_type=fuel_type,
                transmission=transmission,
                owner_count=owner_count,
            )
        ]
    )

    predicted_price = float(pipeline.predict(features)[0])
    fair_price_inr = int(round(predicted_price))
    asking_inr = int(round(asking_price_inr))

    price_diff_inr = asking_inr - fair_price_inr
    price_diff_pct = (
        round((price_diff_inr / fair_price_inr) * 100.0, 2)
        if fair_price_inr > 0
        else 0.0
    )

    if price_diff_pct < -6.0:
        deal_status = "Great Deal"
    elif price_diff_pct <= 6.0:
        deal_status = "Fair Price"
    elif price_diff_pct <= 15.0:
        deal_status = "Slightly Overpriced"
    else:
        deal_status = "Overpriced"

    return {
        "fair_price_inr": fair_price_inr,
        "asking_price_inr": asking_inr,
        "price_diff_inr": price_diff_inr,
        "price_diff_pct": price_diff_pct,
        "deal_status": deal_status,
    }


def explain_price_factors(
    model: str,
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_count: int,
    asking_price_inr: float,
    variant: str = "Mid",
) -> dict[str, Any]:
    """
    Break down how the car's attributes shift price relative to a baseline car
    (1st-owner, average-mileage Manual Petrol Mid trim of the same model/year).
    """
    spec = get_model_specs(model)
    pipeline = load_price_model()
    age = max(REFERENCE_YEAR - int(year), 1)
    baseline_km = max(age * 10_500, 5_000)

    # Sequential path from baseline to user configuration so impacts sum exactly
    state = _build_feature_row(
        brand=spec["brand"],
        model=model,
        variant="Mid",
        year=year,
        km_driven=baseline_km,
        fuel_type="Petrol",
        transmission="Manual",
        owner_count=1,
    )
    rows = [dict(state)]

    steps = [
        ("Trim Level", "variant", variant),
        ("Ownership Count", "owner_count", int(owner_count)),
        ("Odometer Reading", "km_driven", int(km_driven)),
        ("Gearbox", "transmission", transmission),
        ("Fuel Type", "fuel_type", fuel_type),
    ]
    for _, col, val in steps:
        state[col] = val
        rows.append(dict(state))

    preds = [int(round(float(p))) for p in pipeline.predict(pd.DataFrame(rows))]
    baseline_price_inr = preds[0]
    fair_price_inr = preds[-1]
    asking_inr = int(round(asking_price_inr))

    factors: list[dict[str, Any]] = []
    for idx, (label, _, _) in enumerate(steps):
        impact = preds[idx + 1] - preds[idx]
        factors.append({"label": label, "impact_inr": impact})

    seller_delta = asking_inr - fair_price_inr
    factors.append({"label": "Seller Markup / Discount", "impact_inr": seller_delta})

    return {
        "baseline_price_inr": baseline_price_inr,
        "baseline_km": baseline_km,
        "fair_price_inr": fair_price_inr,
        "asking_price_inr": asking_inr,
        "factors": factors,
    }


def _classify_rollback_risk(
    age: int, km_driven: int, fuel_type: str
) -> tuple[str, float, int]:
    """Return (risk_level, avg_km_per_year, expected_km_per_year)."""
    avg_km_per_year = round(km_driven / age, 1)
    expected_km_per_year = 12_500 if fuel_type in ("Diesel", "CNG") else 9_800
    expected_total_km = age * expected_km_per_year

    if age >= 4 and avg_km_per_year < 3800:
        risk = "High"
    elif age >= 3 and (
        avg_km_per_year < 5500 or km_driven < 0.45 * expected_total_km
    ):
        risk = "Moderate"
    else:
        risk = "Low"
    return risk, avg_km_per_year, expected_km_per_year


def analyze_odometer_and_wear(
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
) -> dict[str, Any]:
    """Assess odometer rollback risk and flag upcoming mileage/age-based maintenance."""
    age = max(REFERENCE_YEAR - int(year), 1)
    rollback_risk, avg_km_per_year, expected_km_per_year = _classify_rollback_risk(
        age=age, km_driven=km_driven, fuel_type=fuel_type
    )

    if rollback_risk == "High":
        rollback_note = (
            f"Unusually low usage ({avg_km_per_year:,.0f} km/yr over {age} years vs "
            f"~{expected_km_per_year:,} km/yr typical for {fuel_type}). "
            "Check authorized service center history and scan ECU odometer logs."
        )
    elif rollback_risk == "Moderate":
        rollback_note = (
            f"Below-typical mileage ({avg_km_per_year:,.0f} km/yr vs "
            f"~{expected_km_per_year:,} km/yr expected for {fuel_type}). "
            "Verify service bills and tire manufacturing date codes."
        )
    else:
        if avg_km_per_year > expected_km_per_year * 1.5:
            rollback_note = (
                f"Heavy annual usage ({avg_km_per_year:,.0f} km/yr), consistent with "
                "long daily commutes; low tampering risk."
            )
        else:
            rollback_note = (
                f"Annual usage ({avg_km_per_year:,.0f} km/yr) matches normal "
                f"Indian {fuel_type} driving patterns."
            )

    maintenance_alerts: list[str] = []
    if km_driven > 60_000:
        maintenance_alerts.append(
            "60,000+ km: Check timing/drive belt, brake pads, rotors, and tire tread."
        )
    if km_driven > 85_000:
        if transmission == "Manual":
            maintenance_alerts.append(
                "85,000+ km (Manual): Clutch plate, pressure plate, and suspension overhaul likely due soon."
            )
        else:
            maintenance_alerts.append(
                "85,000+ km (Automatic): Suspension overhaul and transmission fluid service likely due soon."
            )
    if age > 10:
        maintenance_alerts.append(
            "10+ years old: Check rubber coolant hoses, battery health, and AC compressor output."
        )

    return {
        "age_years": age,
        "km_driven": int(km_driven),
        "avg_km_per_year": avg_km_per_year,
        "expected_km_per_year": expected_km_per_year,
        "odometer_rollback_risk": rollback_risk,
        "rollback_note": rollback_note,
        "maintenance_alerts": maintenance_alerts,
    }


def _build_inspection_checklist(
    model: str,
    spec: dict[str, Any],
    transmission: str,
    age: int,
    km_driven: int,
    owner_count: int,
    rollback_risk: str,
) -> list[str]:
    """Generate a tailored 4-point Pre-Purchase Inspection Checklist based on car flaws."""
    checklist: list[str] = []
    gc = spec["ground_clearance_mm"]
    service_cost = spec["service_cost"]
    reliability = spec["reliability_score"]

    if gc <= 165:
        checklist.append(
            f"Underbody scrape check ({gc} mm GC): Put the {model} on a lift and inspect "
            "the oil sump, front bumper lip, and floor pan for speed-breaker damage."
        )
    elif gc <= 174:
        checklist.append(
            f"Lower sill & suspension check ({gc} mm GC): Look at lower control arms and "
            "exhaust hangers for speed-breaker scrapes."
        )

    if transmission == "Manual":
        checklist.append(
            "Clutch & gearbox test: Check for a high bite point, heavy clutch pedal, "
            "or shuddering in 1st/2nd gear in slow traffic."
        )
    else:
        checklist.append(
            "Automatic gearbox test: Check for smooth shifts, clean creep mode on slopes, "
            "and documented transmission fluid changes."
        )

    if rollback_risk in ("High", "Moderate"):
        checklist.append(
            f"Odometer audit ({rollback_risk} risk): Pull authorized service records and "
            "run an OBD-II ECU scan to confirm genuine mileage."
        )
    if km_driven > 60_000 or age > 10:
        checklist.append(
            f"Wear & tear check ({km_driven:,} km / {age} yrs): Inspect brake pads, "
            "struts, drive belt, coolant hoses, and AC cooling at idle."
        )
    if service_cost == "High" or reliability <= 3:
        checklist.append(
            f"Electronics & spares scan ({service_cost} service cost): Run an OBD-II "
            "diagnostic scan for sensor or electrical faults before negotiating."
        )
    if owner_count >= 2:
        checklist.append(
            f"Ownership & RTO check ({owner_count} owners): Verify RC transfer history, "
            "insurance claims, state road tax status, and pending e-challans."
        )

    fallbacks = [
        "Flood & rust check: Lift boot mat and check spare-wheel well and seat rails for water damage or corrosion.",
        "RC & legal check: Match chassis/engine numbers against the RC and clear any pending e-challans.",
        "Rough-road test drive: Drive over broken tarmac to listen for suspension knocks, steering play, or cabin rattles.",
        "Cold-start check: Inspect oil cap for milky residue, check coolant color, and watch exhaust smoke on cold start.",
    ]
    for item in fallbacks:
        if len(checklist) >= 4:
            break
        if item not in checklist:
            checklist.append(item)

    return checklist[:4]


def _score_blr_components(
    spec: dict[str, Any], transmission: str
) -> tuple[int, int, int, float]:
    """Compute (clearance_score, traffic_score, reliability_service_score, road_score)."""
    gc = int(spec["ground_clearance_mm"])
    reliability = float(spec["reliability_score"])
    service_cost = spec["service_cost"]

    if gc >= 190:
        clearance_score = min(100, 95 + int((gc - 190) / 4))
    elif gc >= 175:
        clearance_score = 80
    elif gc >= 166:
        clearance_score = 65
    else:
        clearance_score = 45

    traffic_score = 95 if transmission == "Automatic" else 55

    service_cost_adj = {"Low": 15, "Medium": 5, "High": -15}[service_cost]
    reliability_service_score = int(
        max(0, min(100, round((reliability / 5.0) * 85 + service_cost_adj)))
    )

    blr_score = round(
        0.40 * clearance_score
        + 0.35 * traffic_score
        + 0.25 * reliability_service_score,
        1,
    )
    return clearance_score, traffic_score, reliability_service_score, blr_score


def calculate_blr_suitability(
    model: str,
    transmission: str,
    year: int = REFERENCE_YEAR - 3,
    km_driven: int = 35_000,
    fuel_type: str = "Petrol",
    owner_count: int = 1,
    rollback_risk: str | None = None,
) -> dict[str, Any]:
    """
    Compute Road Suitability Score (0-100) and a 4-point inspection checklist.

    Weights:
- Ground Clearance Score: 40%
- Traffic Fatigue Score: 35%
- Reliability & Service Network Score: 25%
    """
    spec = get_model_specs(model)
    clearance_score, traffic_score, reliability_service_score, blr_score = (
        _score_blr_components(spec, transmission)
    )

    if blr_score >= 80:
        verdict = "Road Warrior"
    elif blr_score >= 60:
        verdict = "City Capable"
    else:
        verdict = "Scrape & Clutch Warning"

    if rollback_risk is None:
        odometer_info = analyze_odometer_and_wear(
            year=year,
            km_driven=km_driven,
            fuel_type=fuel_type,
            transmission=transmission,
        )
        rollback_risk = odometer_info["odometer_rollback_risk"]

    age = max(REFERENCE_YEAR - int(year), 1)
    inspection_checklist = _build_inspection_checklist(
        model=model,
        spec=spec,
        transmission=transmission,
        age=age,
        km_driven=km_driven,
        owner_count=owner_count,
        rollback_risk=rollback_risk,
    )

    return {
        "clearance_score": clearance_score,
        "traffic_score": traffic_score,
        "reliability_service_score": reliability_service_score,
        "blr_score": blr_score,
        "verdict": verdict,
        "inspection_checklist": inspection_checklist,
    }


def calculate_3yr_tco(
    model: str,
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    fair_price_inr: int,
    daily_commute_km: int = 20,
    variant: str = "Mid",
    owner_count: int = 1,
) -> dict[str, Any]:
    """
    Estimate 3-year out-of-pocket ownership cost:
- Fuel cost with a 20% city-traffic mileage penalty
- Expected 3-year maintenance based on service_cost and upcoming km/age wear
- Projected 3-year resale depreciation
    """
    spec = get_model_specs(model)
    body_type = spec["body_type"]
    service_cost = spec["service_cost"]
    age = max(REFERENCE_YEAR - int(year), 1)

    base_mileage = BASE_MILEAGE_BY_BODY.get(
        body_type, {"Petrol": 16.0, "Diesel": 20.0, "CNG": 22.0}
    )[fuel_type]
    tx_factor = 0.92 if transmission == "Automatic" else 1.00
    # 20% mileage drop for bumper-to-bumper city traffic
    effective_mileage = round(base_mileage * tx_factor * 0.80, 1)

    km_3yr = int(daily_commute_km) * 365 * 3
    fuel_rate = INDIA_FUEL_RATES[fuel_type]
    fuel_cost_3yr = int(round((km_3yr / effective_mileage) * fuel_rate))

    annual_routine = {"Low": 10_000, "Medium": 15_000, "High": 24_000}[service_cost]
    buffer_mult = {"Low": 0.85, "Medium": 1.00, "High": 1.25}[service_cost]
    future_km = km_driven + km_3yr
    milestone_buffer = 0.0
    if km_driven <= 60_000 < future_km or km_driven > 60_000:
        milestone_buffer += 18_000
    if km_driven <= 85_000 < future_km or km_driven > 85_000:
        milestone_buffer += 22_000 if transmission == "Manual" else 20_000
    if age + 3 > 10:
        milestone_buffer += 12_000
    maintenance_cost_3yr = int(
        round(annual_routine * 3 + milestone_buffer * buffer_mult)
    )

    # Project 3-year resale drop using model when shifted year stays within 2014-2025
    pipeline = load_price_model()
    shifted_year = int(year) - 3
    if shifted_year >= 2014:
        future_row = pd.DataFrame(
            [
                _build_feature_row(
                    brand=spec["brand"],
                    model=model,
                    variant=variant,
                    year=shifted_year,
                    km_driven=min(future_km, 190_000),
                    fuel_type=fuel_type,
                    transmission=transmission,
                    owner_count=owner_count,
                )
            ]
        )
        projected_resale = int(round(float(pipeline.predict(future_row)[0])))
        resale_depreciation_3yr = max(
            int(round(fair_price_inr - projected_resale)),
            int(round(fair_price_inr * 0.14)),
        )
    else:
        # Older cars depreciate at a slower ~6.5%/yr rate near the price floor
        resale_depreciation_3yr = int(round(fair_price_inr * (1.0 - (1.0 - 0.065) ** 3)))

    total_3yr_cost_inr = (
        fuel_cost_3yr + maintenance_cost_3yr + resale_depreciation_3yr
    )

    return {
        "daily_commute_km": int(daily_commute_km),
        "km_3yr": km_3yr,
        "fuel_rate_inr": fuel_rate,
        "effective_mileage": effective_mileage,
        "fuel_cost_3yr": fuel_cost_3yr,
        "maintenance_cost_3yr": maintenance_cost_3yr,
        "resale_depreciation_3yr": resale_depreciation_3yr,
        "total_3yr_cost_inr": total_3yr_cost_inr,
        "monthly_equivalent_inr": int(round(total_3yr_cost_inr / 36)),
    }


def calculate_rto_penalty(
    model: str,
    year: int,
    asking_price_inr: float,
    registration_plate: str = "Same State",
    variant: str = "Mid",
) -> dict[str, Any]:
    """
    Calculate estimated out-of-state lifetime road tax + cess + RTO/HSRP fees
    when re-registering a car in a new state.
    """
    asking_inr = int(round(asking_price_inr))
    is_out_of_state = not registration_plate.lower().startswith(("same", "local"))
    if not is_out_of_state:
        return {
            "is_non_ka": False,
            "registration_plate": registration_plate,
            "original_cost_inr": 0,
            "slab_rate_pct": 0,
            "age_depreciation_pct": 0,
            "base_tax_inr": 0,
            "cess_inr": 0,
            "rto_fees_inr": 0,
            "ka_road_tax_inr": 0,
            "total_upfront_cost_inr": asking_inr,
        }

    spec = get_model_specs(model)
    base_price = float(spec.get("base_price_inr", 1_000_000))
    original_cost_inr = int(round(base_price * VARIANT_MULTIPLIERS.get(variant, 1.0)))

    if original_cost_inr <= 500_000:
        slab_rate = 0.13
    elif original_cost_inr <= 1_000_000:
        slab_rate = 0.14
    elif original_cost_inr <= 2_000_000:
        slab_rate = 0.17
    else:
        slab_rate = 0.18

    age = max(REFERENCE_YEAR - int(year), 1)
    age_dep = 0.25
    for max_age, factor in STATE_TAX_AGE_DEPRECIATION:
        if age <= max_age:
            age_dep = factor
            break

    base_tax = original_cost_inr * slab_rate * age_dep
    cess = base_tax * 0.11
    rto_fees = 2_700
    ka_road_tax_inr = int(round(base_tax + cess + rto_fees))

    return {
        "is_non_ka": True,
        "registration_plate": registration_plate,
        "original_cost_inr": original_cost_inr,
        "slab_rate_pct": int(round(slab_rate * 100)),
        "age_depreciation_pct": int(round(age_dep * 100)),
        "base_tax_inr": int(round(base_tax)),
        "cess_inr": int(round(cess)),
        "rto_fees_inr": rto_fees,
        "ka_road_tax_inr": ka_road_tax_inr,
        "total_upfront_cost_inr": asking_inr + ka_road_tax_inr,
    }


def recommend_alternatives(
    model: str,
    asking_price_inr: float,
    current_blr_score: float,
    budget_window_inr: int = 75_000,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """
    Scan `data/blr_used_cars.csv` for top distinct model/year/variant options within
    +/- INR 75,000 of asking_price_inr that beat current_blr_score with high reliability
    and Low odometer rollback risk.
    """
    df = load_listings_dataset()
    specs = load_car_specs()

    low_budget = asking_price_inr - budget_window_inr
    high_budget = asking_price_inr + budget_window_inr
    candidates = df[
        (df["model"] != model)
        & (df["selling_price_inr"] >= low_budget)
        & (df["selling_price_inr"] <= high_budget)
    ].copy()

    if candidates.empty:
        return []

    records: list[dict[str, Any]] = []
    for row in candidates.itertuples(index=False):
        spec = specs.get(row.model)
        if spec is None or spec["reliability_score"] < 4:
            continue

        age = max(REFERENCE_YEAR - int(row.year), 1)
        risk, _, _ = _classify_rollback_risk(
            age=age, km_driven=int(row.km_driven), fuel_type=row.fuel_type
        )
        if risk != "Low":
            continue

        _, _, _, blr_score = _score_blr_components(spec, row.transmission)
        if blr_score <= current_blr_score:
            continue

        records.append(
            {
                "brand": row.brand,
                "model": row.model,
                "variant": getattr(row, "variant", "Mid"),
                "year": int(row.year),
                "transmission": row.transmission,
                "fuel_type": row.fuel_type,
                "km_driven": int(row.km_driven),
                "ground_clearance_mm": int(spec["ground_clearance_mm"]),
                "reliability_score": spec["reliability_score"],
                "blr_score": blr_score,
                "price_inr": int(row.selling_price_inr),
                "price_gap": abs(int(row.selling_price_inr) - int(round(asking_price_inr))),
            }
        )

    if not records:
        return []

    alt_df = pd.DataFrame(records).sort_values(
        by=["blr_score", "reliability_score", "price_gap"],
        ascending=[False, False, True],
    )
    alt_df = alt_df.drop_duplicates(subset=["model", "year", "variant"], keep="first")
    top_alts = alt_df.head(top_n).drop(columns=["price_gap"])
    return top_alts.to_dict(orient="records")


def analyze_car(
    model: str,
    year: int,
    km_driven: int,
    fuel_type: str,
    transmission: str,
    owner_count: int,
    asking_price_inr: float,
    variant: str = "Mid",
    daily_commute_km: int = 20,
    registration_plate: str = "Same State",
) -> dict[str, Any]:
    """Run full price, odometer/wear, road suitability, TCO, RTO, and alternative analysis."""
    spec = get_model_specs(model)
    price_eval = evaluate_price(
        model=model,
        year=year,
        km_driven=km_driven,
        fuel_type=fuel_type,
        transmission=transmission,
        owner_count=owner_count,
        asking_price_inr=asking_price_inr,
        variant=variant,
    )
    price_breakdown = explain_price_factors(
        model=model,
        year=year,
        km_driven=km_driven,
        fuel_type=fuel_type,
        transmission=transmission,
        owner_count=owner_count,
        asking_price_inr=asking_price_inr,
        variant=variant,
    )
    odometer_wear = analyze_odometer_and_wear(
        year=year,
        km_driven=km_driven,
        fuel_type=fuel_type,
        transmission=transmission,
    )
    blr_suitability = calculate_blr_suitability(
        model=model,
        transmission=transmission,
        year=year,
        km_driven=km_driven,
        fuel_type=fuel_type,
        owner_count=owner_count,
        rollback_risk=odometer_wear["odometer_rollback_risk"],
    )
    tco_3yr = calculate_3yr_tco(
        model=model,
        year=year,
        km_driven=km_driven,
        fuel_type=fuel_type,
        transmission=transmission,
        fair_price_inr=price_eval["fair_price_inr"],
        daily_commute_km=daily_commute_km,
        variant=variant,
        owner_count=owner_count,
    )
    rto_penalty = calculate_rto_penalty(
        model=model,
        year=year,
        asking_price_inr=asking_price_inr,
        registration_plate=registration_plate,
        variant=variant,
    )
    alternatives = recommend_alternatives(
        model=model,
        asking_price_inr=asking_price_inr,
        current_blr_score=blr_suitability["blr_score"],
    )

    return {
        "car_input": {
            "brand": spec["brand"],
            "model": model,
            "variant": variant,
            "year": int(year),
            "km_driven": int(km_driven),
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner_count": int(owner_count),
            "asking_price_inr": int(round(asking_price_inr)),
            "daily_commute_km": int(daily_commute_km),
            "registration_plate": registration_plate,
        },
        "specs": spec,
        "price_evaluation": price_eval,
        "price_breakdown": price_breakdown,
        "odometer_and_wear": odometer_wear,
        "blr_suitability": blr_suitability,
        "tco_3yr": tco_3yr,
        "rto_penalty": rto_penalty,
        "alternatives": alternatives,
    }


if __name__ == "__main__":
    sample_cars = [
        {
            "label": "Sample 1: 2019 Honda City Mid Manual (Out-of-state plate, low km)",
            "params": {
                "model": "City",
                "variant": "Mid",
                "year": 2019,
                "km_driven": 22_000,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "owner_count": 2,
                "asking_price_inr": 920_000,
                "daily_commute_km": 25,
                "registration_plate": "Out-of-State",
            },
        },
        {
            "label": "Sample 2: 2021 Tata Nexon Top End Automatic (Same-state plate)",
            "params": {
                "model": "Nexon",
                "variant": "Top End",
                "year": 2021,
                "km_driven": 64_500,
                "fuel_type": "Petrol",
                "transmission": "Automatic",
                "owner_count": 1,
                "asking_price_inr": 980_000,
                "daily_commute_km": 20,
                "registration_plate": "Same State",
            },
        },
    ]

    for sample in sample_cars:
        print("=" * 80)
        print(sample["label"])
        print("=" * 80)
        result = analyze_car(**sample["params"])
        pprint(result, sort_dicts=False, width=100)
        print()
