# BLR AutoCheck: Used Car Valuation, Odometer Anomaly & Bengaluru Road-Readiness Engine

I built **BLR AutoCheck** to answer the practical questions that come up when buying a used car in Bengaluru. Standard resale calculators only estimate sticker price and ignore whether the car will scrape speed breakers, wear out your left leg on Outer Ring Road, hit you with a surprise Karnataka road tax bill, or carry a rolled-back odometer.

---

## Problem Statement

When buying a used car in Bengaluru, sticker price alone hides four common traps:

1. **Speed Breakers & Monsoon Flooding:** Low-slung sedans and hatchbacks (`<= 165 mm` ground clearance) regularly scrape oil sumps and exhausts on steep apartment ramps and unmarked humps.
2. **Traffic Clutch Fatigue:** Bumper-to-bumper commutes along Silk Board, Bellandur, and ORR make manual gearboxes exhausting and wear out clutch plates prematurely.
3. **Odometer Tampering & Imminent Wear:** Rolled-back odometers hide upcoming timing belt, brake pad, clutch, and 10-year rubber/AC repairs.
4. **Out-of-State (`Non-KA`) Road Tax Shock:** A cheaper `DL`, `MH`, or `TN` registered car requires paying Karnataka lifetime road tax after 30 days and re-registering within 12 months—often wiping out the apparent discount.

---

## How It Works

### 1. Fair Market Valuation & Model Comparison
`build_model.py` generates `8,000` synthetic Bengaluru used-car listings (`data/blr_used_cars.csv`) across `20` popular models (`2014–2025`) with variant tiers (`Base` 0.90x, `Mid` 1.00x, `Top End` 1.13x), depreciation curves, fuel/transmission/owner adjustments, `8.5%` market price noise, and unrecorded condition variance.

I benchmarked a **Baseline Linear Regression** pipeline against a **Random Forest Regressor** (`n_estimators=200`, `max_depth=18`, `min_samples_leaf=5`) using 5-fold cross-validation on the `80%` training set (`6,400` rows) and evaluated both on the held-out `20%` test split (`1,600` rows):

| Metric | Baseline Linear Regression | Random Forest |
| --- | ---: | ---: |
| 5-Fold CV R2 (mean +/- std) | `0.8677 +/- 0.0102` | `0.8959 +/- 0.0095` |
| 5-Fold CV MAE | `INR 101,366` | `INR 91,865` |
| Test R2 (80/20 Split) | `0.8521` | `0.8938` |
| Test MAE | `INR 106,454` | `INR 93,238` |
| Test MAE (`< Rs 6L`) | `INR 91,385` | `INR 61,869` |
| Test MAE (`Rs 6L - Rs 12L`) | `INR 91,197` | `INR 97,982` |
| Test MAE (`> Rs 12L`) | `INR 221,838` | `INR 173,281` |

- **Price Breakdown Waterfall (`explain_price_factors`):** Compares your selected listing step-by-step against a baseline 1st-owner, average-mileage Manual Petrol `Mid` trim of the same model and year to show exact rupee impacts for `Trim Level`, `Ownership Count`, `Odometer Reading`, `Gearbox`, `Fuel Type`, and `Seller Markup / Discount`.

### 2. Odometer Rollback & Maintenance Alerts
`analyze_odometer_and_wear` checks annual mileage (`km_driven / max(2026 - year, 1)`) against fuel-type baselines (`12,500 km/yr` for Diesel/CNG, `9,800 km/yr` for Petrol):
- **High Risk:** 4+ years old and averaging under `3,800 km/yr`.
- **Moderate Risk:** 3+ years old and averaging under `5,500 km/yr` or below `45%` of expected mileage.
- **Wear Milestones:** Flags `> 60,000 km` (timing/drive belt, brake pads, tires), `> 85,000 km` (clutch plate and suspension overhaul), and `> 10 years` (rubber hoses, battery, AC compressor).

### 3. Bengaluru Road Suitability (`0–100`) & Alternatives
`calculate_blr_suitability` scores each car using specs in `data/car_specs.json`:
- **Ground Clearance (40%):** `190 mm+` gets `95–100`; `175–189 mm` gets `80`; `166–174 mm` gets `65`; `<= 165 mm` gets `45`.
- **Traffic Comfort (35%):** `Automatic` gets `95`; `Manual` gets `55`.
- **Reliability & Service Network (25%):** Combines the model's `1–5` reliability score with `Low` (`+15`), `Medium` (`+5`), or `High` (`-15`) service-cost adjustments.
- **Same-Budget Alternatives (`recommend_alternatives`):** Scans `data/blr_used_cars.csv` within `±₹75,000` of the seller's asking price for the top 3 distinct model/year/trim options with a higher BLR score, reliability `>= 4/5`, and `Low` rollback risk.

### 4. 3-Year Ownership Cost & Non-KA Tax Calculator
- **3-Year TCO (`calculate_3yr_tco`):** Estimates 3-year out-of-pocket fuel (Petrol `₹103/L`, Diesel `₹89/L`, CNG `₹85/kg` with a 20% Bengaluru traffic mileage reduction), routine + milestone maintenance, and 3-year resale depreciation from your daily commute (`5–60 km/day`).
- **Karnataka Road Tax (`calculate_rto_penalty`):** For `Non-KA` plates, computes Karnataka's lifetime tax slab (`13%` up to ₹5L, `14%` ₹5L–₹10L, `17%` ₹10L–₹20L, `18%` above ₹20L) multiplied by Karnataka's age-depreciation table (`93%` down to `25%`), plus `11%` cess and `₹2,700` RTO/HSRP fees.

---

## Limitations

- **Synthetic Training Data:** The pricing model is trained on simulated Bengaluru listings rather than live dealer/portal transactions; hyper-local sub-variant differences (e.g., turbo-petrol vs. naturally aspirated engines, ADAS packs, or sunroof trims) are simplified into `Base`, `Mid`, and `Top End` tiers.
- **Unobserved Vehicle Condition:** Listing metadata does not capture accident history, flood damage, repainted panels, or tire/battery age. Those unrecorded factors account for a large share of the ~`INR 93k` test MAE, so the valuation should be paired with a physical inspection.
- **Estimated TCO & Road Tax Inputs:** Fuel costs assume fixed Bengaluru pump prices and body-type mileage averages, and the Karnataka `Non-KA` tax calculator approximates original invoice value from catalog base prices rather than the car's original purchase invoice.
- **Static Alternatives Pool:** Same-budget recommendations come from the bundled `8,000`-row dataset rather than real-time classifieds inventory.

---

## System Architecture

```mermaid
flowchart LR
    A["build_model.py\nSynthetic BLR Data + LR/RF Benchmark"] --> B["models/price_model.joblib\nTrained RandomForest Pipeline"]
    A --> C["data/car_specs.json\n20-Model Specs Lookup"]
    A --> D["data/blr_used_cars.csv\n8,000 BLR Listings"]
    B --> E["analyzer.py\nValuation, TCO, RTO & BLR Scoring"]
    C --> E
    D --> E
    E --> F["app.py\nStreamlit + Plotly Dashboard"]
    D --> F
```

---

## Project Structure

```text
blrautocheck/
├── app.py                   # 3-tab Streamlit + Plotly dashboard
├── analyzer.py              # Valuation, TCO, RTO tax, odometer & BLR scoring logic
├── build_model.py           # Synthetic dataset generator & LR vs RF training benchmark
├── requirements.txt         # Python dependencies
├── ASSUMPTIONS.md           # Quantitative dataset and domain heuristic assumptions
├── DECISIONS.md             # Modeling and architecture trade-offs
├── data/
│   ├── blr_used_cars.csv    # 8,000 synthetic Bengaluru used car listings
│   └── car_specs.json       # Real-world specs & base prices for 20 models
└── models/
    └── price_model.joblib   # Trained RandomForestRegressor pipeline
```

---

## Local Setup

```bash
pip install -r requirements.txt
python build_model.py        # optional: pre-trained artifacts are already committed
streamlit run app.py
```
