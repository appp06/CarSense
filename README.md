# CarSense: Used Car Valuation, Odometer Anomaly & Bengaluru Road-Readiness Engine

I built CarSense to answer the practical questions that come up when buying a used car in Bengaluru and Karnataka. Most resale calculators throw out a sticker price and skip whether the car scrapes on an apartment ramp, wears out your left leg on Outer Ring Road, brings a surprise road-tax bill, or carries a rolled-back odometer.

Live demo: https://app06cars.streamlit.app/

## Why I built it

Shopping used in Bengaluru turns a "good deal" on paper into an expensive mistake in a few ways:

1. Speed breakers and monsoon waterlogging: low-slung sedans and hatchbacks (165 mm ground clearance or less) scrape oil sumps and exhausts on steep ramps and unmarked humps.
2. Traffic clutch fatigue: stop-and-go commutes along Silk Board, Bellandur, and ORR make manuals tiring and wear clutch plates early.
3. Odometer rollbacks and deferred wear: low readings can hide timing or drive belt, brake, clutch, or 10-year rubber and AC work.
4. Out-of-state tax shock: a cheaper DL, MH, or TN car can trigger Karnataka lifetime road tax after 30 days and re-registration within 12 months, wiping out the discount.

## How it works

### 1. Fair market valuation and model comparison
`build_model.py` generates 8,000 synthetic used-car listings (`data/blr_used_cars.csv`) across 2014–2025 models with variant tiers (`Base` 0.90x, `Mid` 1.00x, `Top End` 1.13x), depreciation curves, fuel, transmission, and owner adjustments, 8.5% market price noise, and unrecorded condition variance.

I benchmarked a baseline linear regression pipeline against a random forest regressor (`n_estimators=200`, `max_depth=18`, `min_samples_leaf=5`) using 5-fold cross-validation on the 80% training set (6,400 rows) and checked both on the held-out 20% test split (1,600 rows):

| Metric | Baseline Linear Regression | Random Forest |
| --- | ---: | ---: |
| 5-Fold CV R2 (mean +/- std) | `0.8677 +/- 0.0102` | `0.8959 +/- 0.0095` |
| 5-Fold CV MAE | `INR 101,366` | `INR 91,865` |
| Test R2 (80/20 Split) | `0.8521` | `0.8938` |
| Test MAE | `INR 106,454` | `INR 93,238` |
| Test MAE (`< Rs 6L`) | `INR 91,385` | `INR 61,869` |
| Test MAE (`Rs 6L - Rs 12L`) | `INR 91,197` | `INR 97,982` |
| Test MAE (`> Rs 12L`) | `INR 221,838` | `INR 173,281` |

The price breakdown waterfall (`explain_price_factors`) starts from `baseline_price_inr` (a 1st-owner, average-mileage Manual Petrol `Mid` car of the same model and year) and lists impacts for trim level, ownership count, odometer reading, gearbox, fuel type, and seller markup or discount.

### 2. Odometer rollback and maintenance alerts
`analyze_odometer_and_wear` compares annualised mileage (`km_driven / max(2026 - year, 1)`) against fuel-type baselines (12,500 km/yr for Diesel/CNG, 9,800 km/yr for Petrol):
- High risk: 4+ years old and averaging under 3,800 km/yr.
- Moderate risk: 3+ years old and averaging under 5,500 km/yr or below 45% of expected mileage.
- Wear milestones: flags over 60,000 km (belts, brakes, tires), over 85,000 km (clutch and suspension overhaul), and over 10 years (rubber hoses, battery, AC compressor).

### 3. Road suitability (0–100) and alternatives
`calculate_blr_suitability` scores each car using `data/car_specs.json`:
- Ground clearance (40%): 190 mm+ scores 95–100; 175–189 mm scores 80; 166–174 mm scores 65; 165 mm or less scores 45.
- Traffic comfort (35%): Automatic scores 95; Manual scores 55.
- Reliability and service network (25%): blends the 1–5 reliability rating with Low (+15), Medium (+5), or High (-15) service-cost adjustments.
- Same-budget alternatives (`recommend_alternatives`): searches `data/blr_used_cars.csv` within `+/- Rs 75,000` of the asking price for up to 3 distinct options with a higher road score, reliability 4/5 or above, and Low rollback risk, filtered through powertrain validity checks.

### 4. Monthly cash cost, 3-year TCO, and Karnataka road tax
- 3-year TCO (`calculate_3yr_tco`): estimates 3-year fuel spend (with a 20% heavy-traffic mileage hit), routine and milestone maintenance, and resale depreciation from your daily commute (5–60 km/day).
- App cash-cost view: separates monthly cash outlay (`EMI + fuel + maintenance`, with adjustable loan sliders) from depreciation so the car price isn't double-counted.
- Karnataka road tax (`calculate_rto_penalty`): scoped to Bengaluru and Karnataka (`Same State` vs `Out-of-State`). For `Out-of-State` plates, it estimates Karnataka's slab tax (13% up to Rs 5L, 14% Rs 5L–Rs 10L, 17% Rs 10L–Rs 20L, 18% above Rs 20L) scaled by age depreciation (93% down to 25%), plus 11% cess and Rs 2,700 RTO/HSRP fees.

### 5. App workflows (`app.py`)
- Check a car: top-of-page form with model-aware fuel and gearbox options, minimum asking price validation (Rs 1,00,000), verdict banner (including warnings for prices under 75% of estimate or over 2x), pre-payment inspection checklist, monthly cash cost, `See the maths` breakdown, and filtered alternatives.
- Compare two: syncs Car A from your last check, assigns valid default powertrains per model, and flags suspiciously cheap or overpriced listings.
- Find a car: filters simulated profiles by budget, seats, fuel, gearbox, and primary use.

## Honest limitations

- Synthetic training data: prices come from simulated listings rather than live portal or dealer sales, and sub-variants (turbo vs. NA, ADAS, sunroof packs) are grouped into `Base`, `Mid`, and `Top End`.
- Single-state scope: built for Karnataka and Bengaluru only; multi-state valuation is out of scope.
- Condition isn't in the CSV: accident history, flood damage, repaints, and tire or battery age aren't in the dataset, which contributes to the ~Rs 93k test MAE.
- Approximate taxes and TCO: fuel and slab-tax calculations rely on configured assumptions and catalog base-price approximations.
- Static pool and thumbnails: alternatives come from the bundled CSV, and Wikipedia thumbnails are representative rather than year-exact.

## System architecture

```mermaid
flowchart LR
    A["build_model.py\nSynthetic Data + LR/RF Benchmark"] --> B["models/price_model.joblib\nTrained RandomForest Pipeline"]
    A --> C["data/car_specs.json\nModel Specs Lookup"]
    A --> D["data/blr_used_cars.csv\n8,000 Synthetic Listings"]
    B --> E["analyzer.py\nValuation, TCO, RTO & Road Scoring"]
    C --> E
    D --> E
    E --> F["app.py\nStreamlit + Plotly Dashboard"]
    D --> F
```