"""
CarSense | Used Car & Road-Readiness Analyzer (Bengaluru)
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import analyze_car, load_car_specs

st.set_page_config(
    page_title="CarSense — Should you buy this used car?",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "blr_used_cars.csv"

LUXURY_BRANDS = {"BMW", "Mercedes-Benz", "Audi"}

SEATS_MAP: dict[str, int] = {
    "Innova Crysta": 7,
    "Fortuner": 7,
    "XUV700": 7,
    "Bolero": 7,
    "X5": 7,
}

BRAND_LOGOS: dict[str, str] = {
    "Maruti Suzuki": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/Suzuki_logo_2.svg/120px-Suzuki_logo_2.svg.png",
    "Hyundai": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/44/Hyundai_Motor_Company_logo.svg/120px-Hyundai_Motor_Company_logo.svg.png",
    "Honda": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/38/Honda.svg/120px-Honda.svg.png",
    "Tata": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8e/Tata_logo.svg/120px-Tata_logo.svg.png",
    "Mahindra": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/89/Mahindra_Rise_New_Logo.svg/120px-Mahindra_Rise_New_Logo.svg.png",
    "Toyota": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/Toyota.svg/120px-Toyota.svg.png",
    "Kia": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/Kia-logo.svg/120px-Kia-logo.svg.png",
    "Volkswagen": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6d/Volkswagen_logo_2019.svg/120px-Volkswagen_logo_2019.svg.png",
    "Skoda": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/59/Skoda_2022_logo.svg/120px-Skoda_2022_logo.svg.png",
    "BMW": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/44/BMW.svg/120px-BMW.svg.png",
    "Mercedes-Benz": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/90/Mercedes-Logo.svg/120px-Mercedes-Logo.svg.png",
    "Audi": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/92/Audi-Logo_2016.svg/120px-Audi-Logo_2016.svg.png",
}

# Realistic per-model options (includes Honda City Diesel; Glanza & Punch as Petrol/CNG)
MODEL_POWERTRAINS: dict[str, dict[str, list[str]]] = {
    "Thar": {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]},
    "Bolero": {"fuels": ["Diesel"], "gearboxes": ["Manual"]},
    "Fortuner": {"fuels": ["Diesel", "Petrol"], "gearboxes": ["Automatic", "Manual"]},
    "Innova Crysta": {"fuels": ["Diesel", "Petrol"], "gearboxes": ["Manual", "Automatic"]},
    "WagonR": {"fuels": ["Petrol", "CNG"], "gearboxes": ["Manual", "Automatic"]},
    "Swift": {"fuels": ["Petrol", "CNG"], "gearboxes": ["Manual", "Automatic"]},
    "Baleno": {"fuels": ["Petrol"], "gearboxes": ["Manual", "Automatic"]},
    "Glanza": {"fuels": ["Petrol", "CNG"], "gearboxes": ["Manual", "Automatic"]},
    "Punch": {"fuels": ["Petrol", "CNG"], "gearboxes": ["Manual", "Automatic"]},
    "Brezza": {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]},
    "City": {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]},
    "Amaze": {"fuels": ["Petrol", "Diesel", "CNG"], "gearboxes": ["Manual", "Automatic"]},
    "Nexon": {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]},
    "i20": {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]},
}
DEFAULT_POWERTRAIN = {"fuels": ["Petrol", "Diesel"], "gearboxes": ["Manual", "Automatic"]}

WIKI_TITLE_OVERRIDES = {
    "Maruti Suzuki Swift": "Suzuki Swift",
    "Maruti Suzuki Baleno": "Suzuki Baleno (2015)",
    "Maruti Suzuki Brezza": "Suzuki Vitara Brezza",
    "Maruti Suzuki WagonR": "Suzuki Wagon R",
    "Toyota Innova Crysta": "Toyota Innova",
    "Toyota Glanza": "Suzuki Baleno (2015)",
    "Skoda Rapid": "Škoda Rapid (India)",
    "Honda City": "Honda City (sixth generation)",
    "Tata Nexon": "Tata Nexon",
    "Mahindra Thar": "Mahindra Thar",
}


def format_inr(amount: float | int) -> str:
    sign = "-" if amount < 0 else ""
    num = int(round(abs(amount)))
    s = str(num)
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last_three, rest = s[-3:], s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}₹{','.join(reversed(groups))},{last_three}"


def format_lakhs(amount: float | int) -> str:
    return f"₹{amount / 100_000:.2f}L"


@st.cache_data
def get_specs() -> dict[str, dict[str, Any]]:
    return load_car_specs()


@st.cache_data
def get_market_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    specs = get_specs()
    df["body_type"] = df["model"].map(lambda m: specs.get(m, {}).get("body_type", "Other"))
    df["ground_clearance_mm"] = df["model"].map(lambda m: specs.get(m, {}).get("ground_clearance_mm", 0))
    return df


def sorted_model_keys(specs: dict[str, dict[str, Any]], include_luxury: bool = True) -> list[str]:
    keys = list(specs.keys())
    if not include_luxury:
        keys = [m for m in keys if specs[m]["brand"] not in LUXURY_BRANDS]
    return sorted(keys, key=lambda m: (specs[m]["brand"].lower(), m.lower()))


def calc_monthly_emi(principal: float, annual_rate_pct: float, years: int) -> float:
    if principal <= 0 or years <= 0:
        return 0.0
    n = years * 12
    r = (annual_rate_pct / 100.0) / 12.0
    if r == 0:
        return principal / n
    return principal * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_car_image_url(brand: str, model: str, year: int | None = None) -> str | None:
    headers = {"User-Agent": "CarSense/1.0"}
    key = f"{brand} {model}"
    for title in [WIKI_TITLE_OVERRIDES.get(key, key), key, model]:
        slug = urllib.parse.quote(title.replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=4) as resp:
                thumb = json.loads(resp.read().decode("utf-8")).get("thumbnail", {}).get("source")
                if thumb:
                    return thumb
        except Exception:
            continue
    return None


def is_valid_powertrain(model: str, fuel: str, gearbox: str) -> bool:
    if fuel == "CNG" and gearbox == "Automatic":
        return False
    if model == "City" and fuel == "Diesel" and gearbox == "Automatic":
        return False
    pt = MODEL_POWERTRAINS.get(model, DEFAULT_POWERTRAIN)
    return fuel in pt["fuels"] and gearbox in pt["gearboxes"]


def default_powertrain_for_model(model: str) -> tuple[str, str]:
    pt = MODEL_POWERTRAINS.get(model, DEFAULT_POWERTRAIN)
    for fuel in pt["fuels"]:
        for gearbox in pt["gearboxes"]:
            if is_valid_powertrain(model, fuel, gearbox):
                return fuel, gearbox
    return "Petrol", "Manual"


def recommend_cars(
    market_df: pd.DataFrame,
    specs: dict[str, dict[str, Any]],
    budget_max: int,
    seats_choice: str,
    need: str,
    fuel_pref: str,
    tx_pref: str,
    include_luxury: bool,
    top_n: int = 5,
) -> pd.DataFrame:
    df = market_df.copy()
    df["seats"] = df["model"].map(lambda m: SEATS_MAP.get(m, 5))
    df["service_cost"] = df["model"].map(lambda m: specs.get(m, {}).get("service_cost", "Medium"))
    df["reliability"] = df["model"].map(lambda m: specs.get(m, {}).get("reliability_score", 3))
    df["is_luxury"] = df["brand"].isin(LUXURY_BRANDS)

    if not include_luxury:
        df = df[~df["is_luxury"]]
    if seats_choice == "5-seater":
        df = df[df["seats"] == 5]
    elif seats_choice == "7-seater":
        df = df[df["seats"] == 7]
    if fuel_pref != "Any":
        df = df[df["fuel_type"] == fuel_pref]
    if tx_pref != "Any":
        df = df[df["transmission"] == tx_pref]

    df = df[df.apply(lambda r: is_valid_powertrain(r["model"], r["fuel_type"], r["transmission"]), axis=1)]
    df = df[(df["selling_price_inr"] <= budget_max) & (df["selling_price_inr"] >= budget_max * 0.35)]
    if df.empty:
        return df

    def score_row(r: pd.Series) -> float:
        gc_norm = min(r["ground_clearance_mm"] / 220.0, 1.0)
        rel_norm = r["reliability"] / 5.0
        auto_bonus = 1.0 if r["transmission"] == "Automatic" else 0.3
        low_maint = {"Low": 1.0, "Medium": 0.65, "High": 0.25}.get(r["service_cost"], 0.5)
        age_norm = max(0.0, min(1.0, (r["year"] - 2014) / 11.0))
        km_norm = max(0.0, min(1.0, 1.0 - (r["km_driven"] / 150000.0)))

        if need == "City traffic & mileage":
            return 0.35 * auto_bonus + 0.30 * low_maint + 0.20 * rel_norm + 0.15 * age_norm
        if need == "Bad roads / high ground clearance":
            return 0.50 * gc_norm + 0.20 * rel_norm + 0.15 * age_norm + 0.15 * km_norm
        if need == "Low maintenance":
            return 0.45 * low_maint + 0.35 * rel_norm + 0.20 * km_norm
        if need == "Highway & comfort":
            body_bonus = 1.0 if r["body_type"] in ("Sedan", "SUV", "MPV", "Luxury Sedan", "Luxury SUV") else 0.4
            return 0.40 * body_bonus + 0.25 * age_norm + 0.20 * km_norm + 0.15 * rel_norm
        lux_bonus = 1.0 if r["is_luxury"] else 0.3
        return 0.45 * lux_bonus + 0.25 * age_norm + 0.15 * km_norm + 0.15 * auto_bonus

    df["match_score"] = df.apply(score_row, axis=1)
    return (
        df.sort_values(["match_score", "year", "km_driven"], ascending=[False, False, True])
        .drop_duplicates(subset=["model"])
        .head(top_n)
    )


def build_tco_bar(tco: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    for name, amount, color in [
        ("Fuel (3 yr)", tco["fuel_cost_3yr"], "#60A5FA"),
        ("Maintenance (3 yr)", tco["maintenance_cost_3yr"], "#FBBF24"),
    ]:
        fig.add_trace(
            go.Bar(
                y=["Cash running cost"],
                x=[amount],
                name=name,
                orientation="h",
                marker_color=color,
                text=format_inr(amount),
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#111827", size=11, weight="bold"),
                width=0.45,
            )
        )
    fig.update_layout(
        template="plotly_dark",
        barmode="stack",
        xaxis=dict(tickprefix="₹", separatethousands=True),
        yaxis=dict(visible=False),
        height=120,
        margin=dict(l=4, r=4, t=8, b=34),
        legend=dict(orientation="h", yanchor="top", y=-0.4, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plain_label(label: str) -> str:
    replacements = {
        "Odometer Reading": "Mileage adjustment",
        "Odometer": "Mileage vs. age",
        "GC": "Ground clearance",
        "Trim": "Variant",
        "Rollback risk": "Meter tampering risk",
        "Road Warrior": "May scrape on big speed breakers",
    }
    for k, v in replacements.items():
        if k in label:
            return label.replace(k, v)
    return label


def plain_blr_verdict(verdict: str) -> str:
    mapping = {
        "Scrape & Clutch Warning": "Low car: may scrape on big speed breakers. Manual: tiring in traffic.",
        "Road Warrior": "High clearance for potholes and speed breakers.",
        "City Capable": "Easy in Bengaluru traffic; watch deep craters.",
    }
    return mapping.get(verdict, verdict)


def sync_compare_from_listing(listing: dict[str, Any]) -> None:
    st.session_state.cmp_ma = listing["model"]
    st.session_state.cmp_ya = int(listing["year"])
    st.session_state.cmp_kma = int(listing["km_driven"])
    st.session_state.cmp_pa = max(100000, int(listing["asking_price_inr"]))


def init_state(specs: dict[str, dict[str, Any]]) -> None:
    if "checked_listing" not in st.session_state:
        st.session_state.checked_listing = None
    if "price_error" not in st.session_state:
        st.session_state.price_error = None
    if "include_luxury_form" not in st.session_state:
        st.session_state.include_luxury_form = False
    if "form_model" not in st.session_state:
        models = sorted_model_keys(specs, include_luxury=False)
        st.session_state.form_model = "City" if "City" in models else models[0]
    if "form_year" not in st.session_state:
        st.session_state.form_year = 2019
    if "form_variant" not in st.session_state:
        st.session_state.form_variant = "Mid"
    if "form_km" not in st.session_state:
        st.session_state.form_km = 42000
    if "form_price" not in st.session_state:
        st.session_state.form_price = 870000
    if "form_owners" not in st.session_state:
        st.session_state.form_owners = 1
    if "form_plate" not in st.session_state:
        st.session_state.form_plate = "Same State"


def apply_pending_example() -> None:
    if st.session_state.pop("_load_example", False):
        example = {
            "model": "City",
            "variant": "Mid",
            "year": 2019,
            "km_driven": 42000,
            "fuel_type": "Petrol",
            "transmission": "Manual",
            "owner_count": 1,
            "asking_price_inr": 870000,
            "daily_commute_km": 20,
            "registration_plate": "Same State",
        }
        st.session_state.include_luxury_form = False
        st.session_state.form_model = example["model"]
        st.session_state.form_year = example["year"]
        st.session_state.form_variant = example["variant"]
        st.session_state.form_km = example["km_driven"]
        st.session_state.form_price = example["asking_price_inr"]
        st.session_state.form_owners = example["owner_count"]
        st.session_state.form_plate = example["registration_plate"]
        st.session_state.price_error = None
        st.session_state.checked_listing = example
        sync_compare_from_listing(example)


def render_result(listing: dict[str, Any]) -> None:
    analysis = analyze_car(**listing)
    price_eval = analysis["price_evaluation"]
    breakdown = analysis["price_breakdown"]
    odo = analysis["odometer_and_wear"]
    blr = analysis["blr_suitability"]
    car_spec = analysis["specs"]
    tco = analysis["tco_3yr"]
    rto = analysis["rto_penalty"]

    fair_price = price_eval["fair_price_inr"]
    ask_price = price_eval["asking_price_inr"]
    rollback_risk = odo["odometer_rollback_risk"]
    ratio = ask_price / max(1, fair_price)

    if rollback_risk == "High":
        headline = "Pause and verify mileage before paying."
        tone = "error"
    elif ratio < 0.75:
        headline = "Suspiciously cheap. Check for a scam, damage or a typo."
        tone = "warning"
    elif ratio > 2.0:
        headline = "Way above estimate — double-check the price or walk away."
        tone = "error"
    elif price_eval["deal_status"] in ("Great Deal", "Fair Price"):
        headline = "Price looks reasonable. Inspect before paying."
        tone = "success"
    else:
        headline = "Asking above estimate. Negotiate or walk away."
        tone = "warning"

    top_left, top_right = st.columns([1, 2.4])
    with top_left:
        img_url = fetch_car_image_url(car_spec["brand"], listing["model"], listing["year"])
        if img_url:
            st.image(img_url, caption="Representative image", use_container_width=True)
    with top_right:
        msg = (
            f"**{headline}** Seller asks {format_lakhs(ask_price)}; "
            f"simulated estimate is {format_lakhs(fair_price)}."
        )
        if tone == "success":
            st.success(msg)
        elif tone == "warning":
            st.warning(msg)
        else:
            st.error(msg)

        logo_url = BRAND_LOGOS.get(car_spec["brand"])
        title_html = (
            f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0 8px 0;'>"
            + (f"<img src='{logo_url}' style='height:26px;width:auto;background:#fff;padding:3px 6px;border-radius:6px;' />" if logo_url else "")
            + f"<span style='font-size:1.15rem;font-weight:700;'>{listing['year']} {car_spec['brand']} {listing['model']} ({listing['variant']})</span>"
            + "</div>"
        )
        st.markdown(title_html, unsafe_allow_html=True)
        st.markdown(
            f"{listing['km_driven']:,} km · {listing['fuel_type']} · {listing['transmission']} · "
            f"Ground clearance: {car_spec['ground_clearance_mm']} mm\n\n"
            f"- **Meter tampering risk:** {rollback_risk} ({odo['avg_km_per_year']:,.0f} km/yr)\n"
            f"- **Bengaluru road fit:** {plain_blr_verdict(blr['verdict'])}"
        )

    if rto["is_non_ka"]:
        st.warning(
            f"Out-of-state plate: estimated Karnataka re-registration tax is "
            f"**{format_inr(rto['ka_road_tax_inr'])}** (upfront total ~{format_inr(rto['total_upfront_cost_inr'])})."
        )

    with st.container(border=True):
        st.subheader("Before you pay — inspection checklist")
        checked = sum(
            1
            for i, item in enumerate(blr["inspection_checklist"], 1)
            if st.checkbox(item, key=f"chk_{listing['model']}_{listing['year']}_{i}")
        )
        st.progress(checked / max(1, len(blr["inspection_checklist"])), text=f"{checked}/{len(blr['inspection_checklist'])} checked")

    with st.container(border=True):
        st.subheader("Monthly cash cost")
        upfront = rto["total_upfront_cost_inr"] if rto["is_non_ka"] else ask_price
        with st.expander("Adjust loan assumptions"):
            down_pct = st.slider("Down payment (%)", 10, 100, 20, 5)
            rate = st.slider("Interest rate (%)", 7.5, 14.0, 9.5, 0.25)
            years = st.selectbox("Loan tenure (years)", [3, 4, 5, 6, 7], index=2)

        down_inr = upfront * (down_pct / 100.0)
        emi = calc_monthly_emi(upfront - down_inr, rate, years)
        monthly_running = (tco["fuel_cost_3yr"] + tco["maintenance_cost_3yr"]) / 36.0
        total_monthly = emi + monthly_running

        m1, m2, m3 = st.columns(3)
        m1.metric("EMI + fuel + maintenance", f"{format_inr(total_monthly)}/mo")
        m2.metric("Estimated EMI", f"{format_inr(emi)}/mo")
        m3.metric("Fuel + service avg", f"{format_inr(monthly_running)}/mo")
        st.caption("Insurance not included. Depreciation is excluded so you aren't double-counting the car price.")

    with st.expander("See the maths"):
        base_val = breakdown.get("baseline_price_inr", breakdown.get("base_price_inr", fair_price))
        st.write(f"- Starting estimate: {format_inr(base_val)}")
        for row in breakdown["factors"][:-1]:
            if row["impact_inr"] != 0:
                st.write(f"- {plain_label(row['label'])}: {format_inr(row['impact_inr'])}")
        st.write(f"- **Final estimate:** {format_inr(fair_price)}")
        st.plotly_chart(build_tco_bar(tco), use_container_width=True)

    alts = [
        a for a in analysis.get("alternatives", [])
        if is_valid_powertrain(a["model"], a["fuel_type"], a["transmission"])
    ]
    if alts:
        with st.container(border=True):
            st.subheader("Other models to search for")
            alt_df = pd.DataFrame(alts)
            alt_df["Model"] = alt_df["brand"] + " " + alt_df["model"]
            alt_df["Est. Price"] = alt_df["price_inr"].map(format_inr)
            alt_df["Spec"] = alt_df["year"].astype(str) + " · " + alt_df["fuel_type"] + " · " + alt_df["transmission"]
            st.dataframe(alt_df[["Model", "Spec", "Est. Price"]], use_container_width=True, hide_index=True)


def main() -> None:
    specs = get_specs()
    market_df = get_market_data()
    apply_pending_example()
    init_state(specs)

    st.title("Should you buy this used car?")
    st.caption("Built for Bengaluru buyers · Estimate from simulated data, not real listings.")

    tab_eval, tab_compare, tab_find = st.tabs(["Check a car", "Compare two", "Find a car"])

    with tab_eval:
        include_lux = st.toggle("Include luxury brands (BMW, Audi, Mercedes)", key="include_luxury_form")
        models = sorted_model_keys(specs, include_luxury=include_lux)
        if st.session_state.form_model not in models:
            st.session_state.form_model = models[0]

        c_top1, c_top2, c_top3 = st.columns([2, 1, 1])
        with c_top1:
            model = st.selectbox(
                "Car model",
                models,
                key="form_model",
                format_func=lambda m: f"{specs[m]['brand']} {m}",
            )
        with c_top2:
            year = st.selectbox("Year (2014–2025)", list(range(2025, 2013, -1)), key="form_year")
        with c_top3:
            variant = st.selectbox("Variant", ["Base", "Mid", "Top End"], key="form_variant")

        pt = MODEL_POWERTRAINS.get(model, DEFAULT_POWERTRAIN)

        with st.form("check_car_form"):
            c4, c5, c6, c7 = st.columns(4)
            with c4:
                km_driven = st.number_input("Odometer (km)", min_value=1000, max_value=250000, step=1000, key="form_km")
            with c5:
                asking_price = st.number_input("Asking price (₹, min ₹1,00,000)", min_value=0, max_value=50000000, step=10000, key="form_price")
            with c6:
                fuel_type = st.selectbox("Fuel", pt["fuels"], key=f"fuel_{model}")
            with c7:
                transmission = st.selectbox("Gearbox", pt["gearboxes"], key=f"tx_{model}")

            c8, c9, c10 = st.columns(3)
            with c8:
                owner_count = st.selectbox("Owners", [1, 2, 3], format_func=lambda o: f"{o} owner", key="form_owners")
            with c9:
                plate_choice = st.selectbox("Registration", ["Same State", "Out-of-State"], key="form_plate")
            with c10:
                daily_commute_km = st.slider("Daily commute (km)", 5, 60, 20)

            b1, b2 = st.columns([1, 1])
            submitted = b1.form_submit_button("Check this car", type="primary", use_container_width=True)
            example_clicked = b2.form_submit_button("Try an example", use_container_width=True)

        if example_clicked:
            st.session_state._load_example = True
            st.rerun()

        if submitted:
            if int(asking_price) < 100000:
                st.session_state.price_error = "Please enter an asking price of at least ₹1,00,000."
            elif not is_valid_powertrain(model, fuel_type, transmission):
                st.session_state.price_error = f"{specs[model]['brand']} {model} isn't offered in {fuel_type} {transmission}."
            else:
                st.session_state.price_error = None
                listing_new = {
                    "model": model,
                    "variant": variant,
                    "year": int(year),
                    "km_driven": int(km_driven),
                    "fuel_type": fuel_type,
                    "transmission": transmission,
                    "owner_count": int(owner_count),
                    "asking_price_inr": int(asking_price),
                    "daily_commute_km": int(daily_commute_km),
                    "registration_plate": "Same State" if plate_choice == "Same State" else "Out-of-State",
                }
                st.session_state.checked_listing = listing_new
                sync_compare_from_listing(listing_new)

        st.divider()
        if st.session_state.price_error:
            st.error(st.session_state.price_error)
        elif st.session_state.checked_listing:
            render_result(st.session_state.checked_listing)
        else:
            st.info("Pick a car above and click **Check this car**, or click **Try an example**.")

    with tab_compare:
        st.subheader("Compare two cars")
        base_a = st.session_state.checked_listing or {
            "model": "City",
            "variant": "Mid",
            "year": 2019,
            "km_driven": 42000,
            "fuel_type": "Petrol",
            "transmission": "Manual",
            "owner_count": 1,
            "asking_price_inr": 870000,
            "daily_commute_km": 20,
            "registration_plate": "Same State",
        }
        all_models = sorted_model_keys(specs, include_luxury=True)
        if "cmp_ma" not in st.session_state:
            st.session_state.cmp_ma = base_a["model"] if base_a["model"] in all_models else all_models[0]
        if "cmp_ya" not in st.session_state:
            st.session_state.cmp_ya = int(base_a["year"])
        if "cmp_kma" not in st.session_state:
            st.session_state.cmp_kma = int(base_a["km_driven"])
        if "cmp_pa" not in st.session_state:
            st.session_state.cmp_pa = max(100000, int(base_a["asking_price_inr"]))

        ca, cb = st.columns(2)
        with ca:
            st.markdown("**Car A (synced with your check)**")
            ma = st.selectbox("Model A", all_models, key="cmp_ma")
            fuel_a, tx_a = (
                (base_a["fuel_type"], base_a["transmission"])
                if ma == base_a["model"] and is_valid_powertrain(ma, base_a["fuel_type"], base_a["transmission"])
                else default_powertrain_for_model(ma)
            )
            st.caption(f"Assumed spec: {fuel_a} · {tx_a}")
            ya = st.number_input("Year A", min_value=2014, max_value=2025, step=1, key="cmp_ya")
            kma = st.number_input("KM A", min_value=1000, max_value=250000, step=1000, key="cmp_kma")
            pa = st.number_input("Price A (₹)", min_value=100000, max_value=50000000, step=10000, key="cmp_pa")
            img_a = fetch_car_image_url(specs[ma]["brand"], ma, int(ya))
            if img_a:
                st.image(img_a, use_container_width=True, caption="Representative image")
        with cb:
            st.markdown("**Car B**")
            default_b = all_models.index("Nexon") if "Nexon" in all_models else 0
            mb = st.selectbox("Model B", all_models, index=default_b, key="cmp_mb")
            fuel_b, tx_b = default_powertrain_for_model(mb)
            st.caption(f"Assumed spec: {fuel_b} · {tx_b}")
            yb = st.number_input("Year B", min_value=2014, max_value=2025, value=2021, step=1, key="cmp_yb")
            kmb = st.number_input("KM B", min_value=1000, max_value=250000, value=42000, step=1000, key="cmp_kmb")
            pb = st.number_input("Price B (₹)", min_value=100000, max_value=50000000, value=960000, step=10000, key="cmp_pb")
            img_b = fetch_car_image_url(specs[mb]["brand"], mb, int(yb))
            if img_b:
                st.image(img_b, use_container_width=True, caption="Representative image")

        resa = analyze_car(
            model=ma,
            variant=base_a["variant"],
            year=int(ya),
            km_driven=int(kma),
            fuel_type=fuel_a,
            transmission=tx_a,
            owner_count=base_a["owner_count"],
            asking_price_inr=int(pa),
            daily_commute_km=20,
            registration_plate="Same State",
        )
        resb = analyze_car(
            model=mb,
            variant="Mid",
            year=int(yb),
            km_driven=int(kmb),
            fuel_type=fuel_b,
            transmission=tx_b,
            owner_count=1,
            asking_price_inr=int(pb),
            daily_commute_km=20,
            registration_plate="Same State",
        )

        fair_a = resa["price_evaluation"]["fair_price_inr"]
        fair_b = resb["price_evaluation"]["fair_price_inr"]
        diff_a = resa["price_evaluation"]["price_diff_pct"]
        diff_b = resb["price_evaluation"]["price_diff_pct"]
        suspiciously_cheap = (int(pa) < 0.75 * fair_a) or (int(pb) < 0.75 * fair_b)
        both_overpriced = diff_a > 15 and diff_b > 15
        cheaper = f"{specs[ma]['brand']} {ma}" if diff_a <= diff_b else f"{specs[mb]['brand']} {mb}"
        higher_gc = f"{specs[ma]['brand']} {ma}" if resa["specs"]["ground_clearance_mm"] >= resb["specs"]["ground_clearance_mm"] else f"{specs[mb]['brand']} {mb}"

        if suspiciously_cheap:
            st.warning("**Takeaway:** Verify this price first — at least one car is more than 25% below its estimate (check for scams, damage, or a typo).")
        elif both_overpriced:
            st.warning(f"**Takeaway:** Both cars are priced above estimate; {cheaper} is less overpriced, and {higher_gc} has more ground clearance.")
        else:
            st.info(f"**Takeaway:** {cheaper} is priced better against its estimate; {higher_gc} has more ground clearance for rough roads.")

        st.dataframe(
            pd.DataFrame([
                {"Metric": "Asking price", "Car A": format_inr(pa), "Car B": format_inr(pb)},
                {"Metric": "Estimated fair price", "Car A": format_inr(fair_a), "Car B": format_inr(fair_b)},
                {"Metric": "Ground clearance", "Car A": f"{resa['specs']['ground_clearance_mm']} mm", "Car B": f"{resb['specs']['ground_clearance_mm']} mm"},
                {"Metric": "Meter tampering risk", "Car A": resa["odometer_and_wear"]["odometer_rollback_risk"], "Car B": resb["odometer_and_wear"]["odometer_rollback_risk"]},
            ]),
            use_container_width=True,
            hide_index=True,
        )

    with tab_find:
        st.subheader("Find a car for my budget (simulated reference)")
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            budget_lakhs = st.slider("Max budget (₹ Lakhs)", 3, 100, 12, 1)
            seats_choice = st.selectbox("Seats", ["Any", "5-seater", "7-seater"])
        with fc2:
            need = st.selectbox("Primary need", ["City traffic & mileage", "Bad roads / high ground clearance", "Low maintenance", "Highway & comfort", "Luxury / fun to drive"])
        with fc3:
            fuel_pref = st.selectbox("Fuel", ["Any", "Petrol", "Diesel", "CNG"])
            tx_pref = st.selectbox("Gearbox", ["Any", "Automatic", "Manual"])

        recs = recommend_cars(market_df, specs, budget_lakhs * 100_000, seats_choice, need, fuel_pref, tx_pref, include_luxury=True)
        if recs.empty:
            st.info("No matching simulated profiles in that range. Try raising the budget.")
        else:
            out = recs.copy()
            out["Model"] = out["brand"] + " " + out["model"] + " (" + out["variant"] + ")"
            out["Est. Price"] = out["selling_price_inr"].map(format_inr)
            out["Spec"] = out["year"].astype(str) + " · " + out["seats"].astype(str) + " seats · " + out["fuel_type"] + " · " + out["transmission"]
            st.dataframe(out[["Model", "Spec", "Est. Price"]], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()