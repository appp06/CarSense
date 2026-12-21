# Assumptions

This document records the quantitative assumptions behind the synthetic Bengaluru dataset (`build_model.py`) and the domain heuristics (`analyzer.py`).

---

## 1. Synthetic Dataset Generation (`build_model.py`)

Because public used-car portals rate-limit scrapers and rarely publish clean trim or owner histories consistently, `build_model.py` generates `8,000` synthetic Bengaluru listings (`seed = 42`) across `20` popular models (`2014–2025`):

- **Model & Year Distribution:** Models are sampled by relative market popularity; years follow an empirical listing distribution peaking between `2017` and `2022` (`9%–12%` per year) with smaller tails in `2014` (`4%`) and `2025` (`3%`).
- **Variant Tiers:** Listings are sampled as `Base` (`25%`, `0.90x`), `Mid` (`45%`, `1.00x`), or `Top End` (`30%`, `1.13x`).
- **Depreciation Curve:** Uses `REFERENCE_YEAR = 2026`. Annual decay is `9.5%` for `age <= 4` and `8.2%` for `age > 4`, floored at `22%` of the model's base on-road price. Each model also carries a resale retention factor (e.g., `1.12x` for Toyota Innova Crysta, `0.91x` for Skoda Rapid).
- **Listing Adjustments:**
  - Fuel multiplier: `Petrol = 1.00x`, `Diesel = 1.09x`, `CNG = 0.97x`.
  - Transmission multiplier: `Automatic = 1.10x`, `Manual = 1.00x`.
  - Ownership penalty: `1st = 1.00x`, `2nd = 0.93x`, `3rd = 0.85x`.
  - Odometer adjustment: Relative to `max(age * 10,500, 5,000)` km, clipped to `[0.78, 1.06]`.
- **Market Noise & Unrecorded Condition Variance:**
  - Base market noise: `N(1.0, 0.085)` clipped to `[0.72, 1.32]`.
  - Unrecorded condition shocks: `14%` of cars receive a `0.70x–0.85x` discount (representing unrecorded wear, accident repair, or urgent distress sales), and `10%` receive a `1.12x–1.24x` premium (representing showroom condition or active extended warranty).
  - Final prices are rounded to `INR 1,000` with a `INR 150,000` floor.

---

## 2. Odometer Anomaly & Wear Rules (`analyzer.py`)

- **Expected Annual Usage:** `12,500 km/yr` for `Diesel` and `CNG` vehicles; `9,800 km/yr` for `Petrol`.
- **Rollback Risk Thresholds:**
  - `High`: `age >= 4` and `avg_km_per_year < 3,800`.
  - `Moderate`: `age >= 3` and (`avg_km_per_year < 5,500` or `km_driven < 0.45 * expected_total_km`).
  - `Low`: All other listings.
- **Maintenance Milestones:** Flags checks at `> 60,000 km` (belts, pads, tires), `> 85,000 km` (clutch/suspension overhaul), and `age > 10` years (hoses, battery, AC compressor).

---

## 3. Bengaluru Road Suitability Score (`0–100`)

Composite score weights:
- **Ground Clearance (`40%`):** `>= 190 mm` -> `95–100`; `175–189 mm` -> `80`; `166–174 mm` -> `65`; `<= 165 mm` -> `45`.
- **Traffic Comfort (`35%`):** `Automatic` -> `95`; `Manual` -> `55`.
- **Reliability & BLR Service Network (`25%`):** `(reliability_score / 5.0) * 85 + service_adj`, where `Low = +15`, `Medium = +5`, `High = -15`, clamped to `[0, 100]`.

---

## 4. 3-Year TCO & Karnataka Non-KA Tax

- **Fuel Rates:** `Petrol = ₹103/L`, `Diesel = ₹89/L`, `CNG = ₹85/kg`.
- **City Mileage Penalty:** Baseline body-type fuel economy is reduced by `8%` for `Automatic` gearboxes and then reduced by `20%` for stop-and-go Bengaluru traffic.
- **3-Year Distance:** `daily_commute_km * 365 * 3`.
- **Karnataka Non-KA Lifetime Tax:** Calculated on `base_price_inr * variant_multiplier` using Karnataka tax slabs (`13%` <= ₹5L, `14%` ₹5L–₹10L, `17%` ₹10L–₹20L, `18%` > ₹20L), scaled by Karnataka's age-depreciation schedule (`93%` for <= 2 yrs down to `25%` for 15+ yrs), plus `11%` cess and `₹2,700` RTO/HSRP fees.
