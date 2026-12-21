# CarSense: Used Car Valuation, Odometer Anomaly & Multi-State Road-Readiness Engine

I built **CarSense** to answer the practical questions that actually come up when buying a used car in India—starting with Bengaluru, where I've spent plenty of time dealing with traffic and speed breakers. Most resale calculators only throw out a sticker price and ignore whether the car will scrape on an apartment ramp, wear out your left leg on Outer Ring Road, hit you with a surprise road tax bill, or carry a rolled-back odometer.

---

## Why I Built It

When you're shopping used in India (and especially Bengaluru), a "good deal" on paper can turn expensive fast:

1. **Speed breakers & monsoon waterlogging:** Low-slung sedans and hatchbacks (`<= 165 mm` ground clearance) regularly scrape oil sumps and exhausts on steep ramps and unmarked humps.
2. **Traffic clutch fatigue:** Stop-and-go commutes along Silk Board, Bellandur, and ORR make manuals exhausting and chew through clutch plates early.
3. **Odometer rollbacks & deferred wear:** A low reading can hide upcoming timing/drive belt, brake, clutch, or 10-year rubber and AC work.
4. **Out-of-state (`Non-KA`) tax shock:** A cheaper `DL`, `MH`, or `TN` car can require paying Karnataka lifetime road tax after 30 days and re-registering within 12 months—often wiping out the discount.

---

## How It Works

### 1. Fair Market Valuation & Model Comparison
`build_model.py` generates `8,000` synthetic used-car listings (`data/blr_used_cars.csv`) across popular models (`2014–2025`) with variant tiers (`Base` 0.90x, `Mid` 1.00x, `Top End` 1.13x), depreciation curves, fuel/transmission/owner adjustments, `8.5%` market price noise, and unrecorded condition variance.

I benchmarked a **Baseline Linear Regression** pipeline against a **Random Forest Regressor** (`n_estimators=200`, `max_depth=18`, `min_samples_leaf=5`) using 5-fold cross-validation on the `80%` training set (`6,400` rows) and checked both on the held-out `20%` test split (`1,600` rows):

| Metric | Baseline Linear Regression | Random Forest |
| --- | ---: | ---: |
| 5-Fold CV R2 (mean +/- std) | `0.8677 +/- 0.0102` | `0.8959 +/- 0.0095` |
| 5-Fold CV MAE | `INR 101,366` | `INR 91,865` |
| Test R2 (80/20 Split) | `0.8521` | `0.8938` |
| Test MAE | `INR 106,454` | `INR 93,238` |
| Test MAE (`< Rs 6L`) | `INR 91,385` | `INR 61,869` |
| Test MAE (`Rs 6L - Rs 12L`) | `INR 91,197` | `INR 97,982` |
| Test MAE (`> Rs 12L`) | `INR 221,838` | `INR 173,281` |

- **Price breakdown waterfall (`explain_price_factors`):** Steps from a baseline 1st-owner, average-mileage Manual Petrol `Mid` car of the same model and year to show exact rupee impacts for `Trim Level`, `Ownership Count`, `Odometer Reading`, `Gearbox`, `Fuel Type`, and `Seller Markup / Discount`.

### 2. Odometer Rollback & Maintenance Alerts
`analyze_odometer_and_wear` compares annualised mileage (`km_driven / max(2026 - year, 1)`) against fuel-type baselines (`12,500 km/yr` for Diesel/CNG, `9,800 km/yr` for Petrol):
- **High risk:** 4+ years old and averaging under `3,800 km/yr`.
- **Moderate risk:** 3+ years old and averaging under `5,500 km/yr` or below `45%` of expected mileage.
- **Wear milestones:** Flags `> 60,000 km` (belts, brakes, tires), `> 85,000 km` (clutch and suspension overhaul), and `> 10 years` (rubber hoses, battery, AC compressor).

### 3. Road Suitability (`0–100`) & Alternatives
`calculate_blr_suitability` scores each car using `data/car_specs.json`:
- **Ground clearance (40%):** `190 mm+` scores `95–100`; `175–189 mm` scores `80`; `166–174 mm` scores `65`; `<= 165 mm` scores `45`.
- **Traffic comfort (35%):** `Automatic` scores `95`; `Manual` scores `55`.
- **Reliability & service network (25%):** Blends the model's `1–5` reliability rating with `Low` (`+15`), `Medium` (`+5`), or `High` (`-15`) service-cost adjustments.
- **Same-budget alternatives (`recommend_alternatives`):** Looks inside `data/blr_used_cars.csv` within `±₹75,000` of the asking price for up to 3 distinct options with a higher road score, reliability `>= 4/5`, and `Low` rollback risk.

### 4. 3-Year Ownership Cost & Non-KA Tax Calculator
- **3-year TCO (`calculate_3yr_tco`):** Estimates 3-year fuel spend (accounting for a 20% heavy-traffic mileage hit), routine and milestone maintenance, and 3-year resale depreciation from your daily commute (`5–60 km/day`).
- **Karnataka road tax (`calculate_rto_penalty`):** For `Non-KA` plates, calculates Karnataka's slab tax (`13%` up to ₹5L, `14%` ₹5L–₹10L, `17%` ₹10L–₹20L, `18%` above ₹20L) scaled by age depreciation (`93%` down to `25%`), plus `11%` cess and `₹2,700` RTO/HSRP fees.

---

## Honest Limitations

- **Synthetic training data:** Prices are learned from simulated listings rather than live portal/dealer transactions, and sub-variants (turbo vs. NA, ADAS, sunroof packs) are grouped into `Base`, `Mid`, and `Top End`.
- **Condition isn't in the CSV:** Accident history, flood damage, repaints, and tire/battery age aren't observed in listing fields—which is a big reason test MAE sits around `~INR 93k`. Treat the output as a negotiation anchor, not a substitute for a mechanic.
- **Approximate taxes & TCO:** Fuel and state-rule checks rely on configured assumptions, and the `Non-KA` tax estimate approximates original invoice value from catalog base prices.
- **Static pool:** Same-budget alternatives come from the bundled dataset rather than live classifieds.

---

## System Architecture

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
