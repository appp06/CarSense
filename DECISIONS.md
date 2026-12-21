# Engineering Decisions

This document explains the key modeling, architecture, and product trade-offs made in BLR AutoCheck.

---

## 1. Model Selection: Baseline Linear Regression vs. Random Forest

Both pipelines use the exact same 8 features (`brand`, `model`, `variant`, `year`, `km_driven`, `fuel_type`, `transmission`, `owner_count`) with `OneHotEncoder(handle_unknown="ignore")` for categorical columns and `5-fold` cross-validation on the `80%` training set (`6,400` rows) before testing on the held-out `20%` split (`1,600` rows):

| Metric | Baseline Linear Regression | Random Forest (`max_depth=18, min_samples_leaf=5`) |
| --- | ---: | ---: |
| 5-Fold CV R2 (mean +/- std) | `0.8677 +/- 0.0102` | `0.8959 +/- 0.0095` |
| 5-Fold CV MAE (INR) | `INR 101,366` | `INR 91,865` |
| Test R2 (80/20 Split) | `0.8521` | `0.8938` |
| Test MAE (INR) | `INR 106,454` | `INR 93,238` |
| Test MAE: `< Rs 6L` | `INR 91,385` | `INR 61,869` |
| Test MAE: `Rs 6L - Rs 12L` | `INR 91,197` | `INR 97,982` |
| Test MAE: `> Rs 12L` | `INR 221,838` | `INR 173,281` |

### Why Random Forest Was Chosen
1. **Non-Linear Depreciation & Multiplicative Features:** Resale prices decay exponentially with age and scale multiplicatively with trim, transmission, and model retention. A global linear model applies a single additive rupee offset for `Automatic` or `Top End` regardless of whether the car is a `₹6L` WagonR or a `₹26L` Innova Crysta, which causes `INR 221,838` MAE above `₹12L` and `INR 91,385` MAE below `₹6L`.
2. **Honest Mid-Tier Trade-off:** Inside the dense `₹6L–₹12L` bracket, `LinearRegression` actually achieves slightly lower MAE (`INR 91,197` vs. `INR 97,982`) because price curves are locally close to linear there while tree leaves introduce step quantization. Overall, Random Forest cuts test MAE by `INR 13,216` (`12.4%`) and raises Test R² from `0.8521` to `0.8938`.
3. **Regularization Against Market Noise:** With `8.5%` market noise and unrecorded condition shocks in the data, leaf constraints (`max_depth=18`, `min_samples_leaf=5`) prevent the forest from memorizing noisy outliers while preserving generalization (`CV R2 = 0.8959` vs `Test R2 = 0.8938`).

---

## 2. Sequential Path Attribution for Price Breakdown

`explain_price_factors` computes how `Trim Level`, `Ownership Count`, `Odometer Reading`, `Gearbox`, and `Fuel Type` move the price relative to a baseline `1st-owner, average-mileage, Manual, Petrol, Mid` car of the same model and year.

Instead of mutating one feature independently (which does not sum to the predicted fair price for a non-linear Random Forest), we evaluate a single batched `pipeline.predict` call across sequential cumulative steps from baseline to the user's car. This guarantees exact rupee reconciliation (`Baseline + Feature Impacts + Seller Markup = Seller Asking Price`) without adding heavy SHAP dependencies. The trade-off is that step ordering can slightly shift marginal attribution between correlated features (such as `km_driven` and `fuel_type`).

---

## 3. Pre-Built Artifacts Checked Into Git

`models/price_model.joblib`, `data/car_specs.json`, and `data/blr_used_cars.csv` are intentionally tracked (not ignored in `.gitignore`). That keeps Streamlit Community Cloud deploys fast and deterministic without requiring a training step on startup, while still allowing anyone to regenerate all artifacts locally via `python build_model.py`.

---

## 4. Synthetic Data Over Live Scraping

Using a documented synthetic generator avoids brittle portal scraping, ensures balanced coverage across all 20 models and 12 model years (`2014–2025`), and lets us explicitly model real-world unrecorded condition noise so evaluation metrics reflect realistic uncertainty rather than an artificial `0.98+` R².
