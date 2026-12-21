"""
CarSense | Used Car & Road-Readiness Analyzer
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyzer import analyze_car, load_car_specs

st.set_page_config(
    page_title="CarSense",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "blr_used_cars.csv"

with st.sidebar:
    dark_mode = st.toggle("Dark mode", value=True)

if dark_mode:
    THEME = {
        "bg": "#111317",
        "sidebar": "#15181E",
        "card": "#171A20",
        "border": "rgba(255,255,255,0.08)",
        "border_sub": "rgba(255,255,255,0.06)",
        "text": "#E5E7EB",
        "heading": "#F3F4F6",
        "muted": "#9CA3AF",
        "track": "rgba(255,255,255,0.09)",
        "placeholder": "#1A1E25",
        "input_bg": "#1E222B",
        "btn_bg": "#232833",
        "btn_hover": "#2C3240",
        "warn_bg": "rgba(217, 119, 6, 0.16)",
        "warn_border": "rgba(245, 158, 11, 0.35)",
        "grid": "rgba(255,255,255,0.06)",
        "plotly_template": "plotly_dark",
    }
else:
    THEME = {
        "bg": "#F6F7F9",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "border": "rgba(15,23,42,0.12)",
        "border_sub": "rgba(15,23,42,0.08)",
        "text": "#1F2937",
        "heading": "#111827",
        "muted": "#4B5563",
        "track": "rgba(15,23,42,0.10)",
        "placeholder": "#EEF2F6",
        "input_bg": "#F3F4F6",
        "btn_bg": "#FFFFFF",
        "btn_hover": "#F9FAFB",
        "warn_bg": "#FEF3C7",
        "warn_border": "#F59E0B",
        "grid": "rgba(15,23,42,0.08)",
        "plotly_template": "plotly_white",
    }

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {THEME['bg']};
        color: {THEME['text']};
    }}
    [data-testid="stHeader"] {{
        background-color: {THEME['bg']};
    }}
    [data-testid="stSidebar"] {{
        background-color: {THEME['sidebar']};
        border-right: 1px solid {THEME['border']};
    }}
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] span {{
        color: {THEME['text']} !important;
    }}
    [data-testid="stSidebar"] h3 {{
        color: {THEME['heading']} !important;
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {THEME['card']};
        border: 1px solid {THEME['border']} !important;
        border-radius: 8px !important;
    }}
    /* Tabs contrast */
    button[data-baseweb="tab"] {{
        color: {THEME['muted']} !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {THEME['heading']} !important;
    }}
    /* Popover & button contrast */
    div[data-testid="stPopover"] > button,
    .stButton > button {{
        background-color: {THEME['btn_bg']} !important;
        color: {THEME['heading']} !important;
        border: 1px solid {THEME['border']} !important;
    }}
    div[data-testid="stPopover"] > button:hover,
    .stButton > button:hover {{
        background-color: {THEME['btn_hover']} !important;
    }}
    /* Selectboxes, number inputs & expander */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input[type="number"] {{
        background-color: {THEME['input_bg']} !important;
        color: {THEME['heading']} !important;
        border-color: {THEME['border']} !important;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] details {{
        background-color: {THEME['card']} !important;
        color: {THEME['heading']} !important;
        border-color: {THEME['border']} !important;
    }}
    /* Alerts / banners contrast */
    div[data-testid="stAlert"] {{
        color: {THEME['heading']} !important;
        border: 1px solid {THEME['border']} !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] strong {{
        color: {THEME['heading']} !important;
    }}
    .hero-wrap {{ padding: 0.35rem 0; }}
    .hero-title {{ font-size: 1.45rem; font-weight: 650; margin: 0; color: {THEME['heading']}; display: flex; align-items: center; gap: 0.55rem; }}
    .hero-sub {{ font-size: 0.92rem; color: {THEME['muted']}; margin: 0.2rem 0 0.9rem 0; }}
    .stat-label {{ font-size: 0.8rem; color: {THEME['muted']}; margin-bottom: 0.15rem; }}
    .stat-val {{ font-size: 1.25rem; font-weight: 650; color: {THEME['heading']}; font-variant-numeric: tabular-nums; }}
    .stat-note {{ font-size: 0.8rem; color: {THEME['muted']}; margin-top: 0.12rem; font-variant-numeric: tabular-nums; }}
    .tone-green {{ color: #059669; }}
    .tone-amber {{ color: #D97706; }}
    .tone-red {{ color: #DC2626; }}
    .tone-blue {{ color: #2563EB; }}
    .bar-wrap {{ margin-bottom: 0.85rem; }}
    .bar-head {{ display: flex; justify-content: space-between; font-size: 0.88rem; margin-bottom: 0.28rem; color: {THEME['text']}; }}
    .bar-track {{ width: 100%; height: 7px; background: {THEME['track']}; border-radius: 4px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 4px; }}
    .adj-row {{ display: flex; justify-content: space-between; padding: 0.42rem 0; border-bottom: 1px solid {THEME['border_sub']}; font-size: 0.9rem; font-variant-numeric: tabular-nums; color: {THEME['text']}; }}
    .adj-row:last-child {{ border-bottom: none; }}
    .car-placeholder {{
        background-color: {THEME['placeholder']};
        border: 1px solid {THEME['border']};
        border-radius: 8px;
        height: 150px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        color: {THEME['muted']};
        font-size: 0.84rem;
    }}
    .brand-logo {{
        height: 24px;
        width: 24px;
        object-fit: contain;
        border-radius: 3px;
        background: rgba(255,255,255,0.92);
        padding: 2px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


STATE_CONFIG: dict[str, dict[str, Any]] = {
    "KA (Karnataka - Bengaluru)": {"short": "KA", "fuel_petrol": 102.9, "fuel_diesel": 89.0, "note": "Heavy stop-and-go traffic & high speed-breakers. High road tax on non-KA re-registration.", "coastal": False, "ncr_rule": False},
    "MH (Maharashtra - Mumbai / Pune)": {"short": "MH", "fuel_petrol": 104.2, "fuel_diesel": 92.1, "note": "Monsoon waterlogging & coastal humidity. Inspect underbody rust, floor carpets, and brake discs.", "coastal": True, "ncr_rule": False},
    "DL / NCR (Delhi / Gurgaon / Noida)": {"short": "DL", "fuel_petrol": 94.7, "fuel_diesel": 87.6, "note": "Strict NGT rule: 10-year Diesel / 15-year Petrol end-of-life ban.", "coastal": False, "ncr_rule": True},
    "TN (Tamil Nadu - Chennai)": {"short": "TN", "fuel_petrol": 100.8, "fuel_diesel": 92.4, "note": "Coastal humidity & flood history risk. Check spare-wheel well, seat rails, and electricals.", "coastal": True, "ncr_rule": False},
    "TS (Telangana - Hyderabad)": {"short": "TS", "fuel_petrol": 107.4, "fuel_diesel": 95.6, "note": "Higher fuel prices; inspect AC compressor efficiency for peak summer traffic.", "coastal": False, "ncr_rule": False},
    "KL (Kerala - Kochi)": {"short": "KL", "fuel_petrol": 105.7, "fuel_diesel": 94.5, "note": "Heavy monsoon & coastal wear. Check rubber bushings, wipers, and underbody anti-rust coating.", "coastal": True, "ncr_rule": False},
}

BRAND_LOGOS: dict[str, str] = {
    "Audi": "https://upload.wikimedia.org/wikipedia/commons/9/92/Audi-Logo_2016.svg",
    "BMW": "https://upload.wikimedia.org/wikipedia/commons/4/44/BMW.svg",
    "Honda": "https://upload.wikimedia.org/wikipedia/commons/7/7b/Honda_Logo.svg",
    "Hyundai": "https://upload.wikimedia.org/wikipedia/commons/4/44/Hyundai_Motor_Company_logo.svg",
    "Kia": "https://upload.wikimedia.org/wikipedia/commons/1/13/Kia-logo.svg",
    "Mahindra": "https://upload.wikimedia.org/wikipedia/commons/8/89/Mahindra_Rise_New_Logo.svg",
    "Maruti Suzuki": "https://upload.wikimedia.org/wikipedia/commons/1/1e/Maruti_Suzuki_Logo.svg",
    "Mercedes-Benz": "https://upload.wikimedia.org/wikipedia/commons/9/90/Mercedes-Logo.svg",
    "Skoda": "https://upload.wikimedia.org/wikipedia/commons/c/cf/%C5%A0koda_Auto_logo_%282022%29.svg",
    "Tata": "https://upload.wikimedia.org/wikipedia/commons/8/8e/Tata_logo.svg",
    "Toyota": "https://upload.wikimedia.org/wikipedia/commons/e/e7/Toyota.svg",
    "Volkswagen": "https://upload.wikimedia.org/wikipedia/commons/6/6d/Volkswagen_logo_2019.svg",
    "Volvo": "https://upload.wikimedia.org/wikipedia/commons/5/54/Volvo_Iron_Mark.svg",
}

LUXURY_BRANDS = {"BMW", "Mercedes-Benz", "Audi", "Volvo"}

SEATS_MAP: dict[str, int] = {
    "Innova Crysta": 7,
    "Fortuner": 7,
    "XUV700": 7,
    "Bolero": 7,
    "X5": 7,
}

LUXURY_SPECS: dict[str, dict[str, Any]] = {
    "3 Series": {"hp": 258, "luxury_score": 86, "power_label": "Driver-focused (2.0L Turbo)", "indian_road_fit": "Moderate — 140 mm GC + stiff run-flats scrape big speed-breakers.", "wears": ["Run-flat tires & alloy bends from potholes (₹75k–₹1.1L/set)", "Plastic coolant pipes & oil filter housing gasket leaks (5+ yrs)", "Front control arm bushings & suspension knock", "ZF 8-speed fluid service overdue after 60k km"]},
    "5 Series": {"hp": 252, "luxury_score": 91, "power_label": "Effortless highway cruiser", "indian_road_fit": "Moderate — 144 mm GC; long wheelbase needs careful ramp angles.", "wears": ["Rear air suspension bags leaking on older units", "Valve cover gasket & oil pan seepage", "Run-flat tire bubbles & alloy straightening", "iDrive electronics / screen glitches"]},
    "X1": {"hp": 190, "luxury_score": 78, "power_label": "Punchy daily SUV", "indian_road_fit": "Good — 183 mm GC handles most Indian speed-breakers comfortably.", "wears": ["Engine mounts wear prematurely (diesel vibration)", "Run-flat tire sidewall bubbles", "Brake pads & rotors wear quickly in city traffic (₹50k–₹80k)", "Sunroof drain clogging & trim rattles"]},
    "X5": {"hp": 335, "luxury_score": 94, "power_label": "Strong inline-6 AWD", "indian_road_fit": "Very Good — 214 mm GC tackles bad roads with ease.", "wears": ["Air suspension compressor & bellows (₹1L+ per corner)", "Expensive 20-inch tire sets & brake kits", "Coolant hoses & oil filter housing gaskets", "Transfer case & differential fluid neglect"]},
    "C-Class": {"hp": 204, "luxury_score": 92, "power_label": "Smooth cruiser", "indian_road_fit": "Low-Moderate — 142 mm GC demands angled approach on humps.", "wears": ["Ambient lighting / infotainment screen glitches", "Suspension struts / dampers on higher-mileage units", "Rear differential / engine oil seepage past 60k km", "AC vents & cabin switchgear peeling in Indian heat"]},
    "E-Class": {"hp": 197, "luxury_score": 96, "power_label": "Chauffeur-grade comfort", "indian_road_fit": "Moderate — 146 mm GC with very long wheelbase.", "wears": ["Air suspension leaks & sensor faults", "High brake rotor & pad replacement costs", "NOx / emission sensors on older diesels", "Electrical glitches & auxiliary battery swaps"]},
    "GLA": {"hp": 190, "luxury_score": 82, "power_label": "Balanced compact luxury", "indian_road_fit": "Good — 183 mm GC makes it practical for potholes & monsoons.", "wears": ["DCT gearbox jerks in heavy traffic", "Brake wear sensors & rotor replacement costs", "Battery & auxiliary battery replacements (₹25k–₹40k)", "Low-profile tire damage on rough highways"]},
    "GLC": {"hp": 204, "luxury_score": 90, "power_label": "Refined luxury SUV", "indian_road_fit": "Good — 181 mm GC with comfortable damping.", "wears": ["Front axle / lower control arm wear", "Infotainment & camera sensor faults", "High tire replacement cost on 19-inch wheels", "Routine service bills ₹55k–₹85k/yr at ASC"]},
    "A4": {"hp": 204, "luxury_score": 85, "power_label": "Refined executive sedan", "indian_road_fit": "Moderate — 145 mm GC; soft suspension helps comfort.", "wears": ["Water pump & thermostat housing leaks", "Dual-clutch (S-Tronic) mechatronic wear in traffic", "Upper control arm bushings & squeaks", "Sunroof shade sag & parking sensor faults"]},
    "A6": {"hp": 245, "luxury_score": 91, "power_label": "Quiet executive sedan", "indian_road_fit": "Moderate — 146 mm GC; wide body in tight parking.", "wears": ["Water pump & PCV oil separator failures", "Air suspension calibration & leaks", "S-Tronic gearbox service delays", "Complex touchscreen & HVAC module repairs"]},
    "Q3": {"hp": 190, "luxury_score": 81, "power_label": "Capable AWD crossover", "indian_road_fit": "Good — 170 mm GC with solid highway poise.", "wears": ["Haldex AWD coupling fluid service often skipped", "Water pump seepage & timing chain checks", "AC blower motor noise & evaporator leaks", "S-Tronic hesitation in crawling traffic"]},
    "XC40": {"hp": 190, "luxury_score": 87, "power_label": "Safe, understated turbo", "indian_road_fit": "Very Good — 211 mm GC clears rough Indian roads easily.", "wears": ["Parts wait times longer than German rivals", "Brake pad wear & expensive OEM rotors", "48V mild-hybrid battery & software checks", "Sunroof seal upkeep during heavy monsoons"]},
}

WIKI_TITLE_OVERRIDES = {
    "Maruti Suzuki Swift": "Suzuki Swift",
    "Maruti Suzuki Baleno": "Suzuki Baleno (2015)",
    "Maruti Suzuki Brezza": "Suzuki Vitara Brezza",
    "Maruti Suzuki WagonR": "Suzuki Wagon R",
    "Toyota Innova Crysta": "Toyota Innova",
    "Toyota Glanza": "Suzuki Baleno (2015)",
    "Skoda Rapid": "Škoda Rapid (India)",
    "Hyundai Creta": "Hyundai Creta",
    "Hyundai Venue": "Hyundai Venue",
    "Hyundai Verna": "Hyundai Accent",
    "Hyundai i20": "Hyundai i20",
    "Kia Seltos": "Kia Seltos",
    "Kia Sonet": "Kia Sonet",
    "Honda City": "Honda City",
    "Honda Amaze": "Honda Amaze",
    "Tata Nexon": "Tata Nexon",
    "Tata Punch": "Tata Punch",
    "Tata Altroz": "Tata Altroz",
    "Mahindra XUV300": "Mahindra XUV300",
    "Mahindra XUV700": "Mahindra XUV700",
    "Mahindra Thar": "Mahindra Thar",
    "Mahindra Bolero": "Mahindra Bolero",
    "Toyota Fortuner": "Toyota Fortuner",
    "Volkswagen Polo": "Volkswagen Polo",
    "BMW 3 Series": "BMW 3 Series",
    "BMW 5 Series": "BMW 5 Series",
    "BMW X1": "BMW X1",
    "BMW X5": "BMW X5",
    "Mercedes-Benz C-Class": "Mercedes-Benz C-Class",
    "Mercedes-Benz E-Class": "Mercedes-Benz E-Class",
    "Mercedes-Benz GLA": "Mercedes-Benz GLA",
    "Mercedes-Benz GLC": "Mercedes-Benz GLC",
    "Audi A4": "Audi A4",
    "Audi A6": "Audi A6",
    "Audi Q3": "Audi Q3",
    "Volvo XC40": "Volvo XC40",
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


def get_specs() -> dict[str, dict[str, Any]]:
    return load_car_specs()


@st.cache_data
def get_market_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    specs = get_specs()
    df["body_type"] = df["model"].map(lambda m: specs.get(m, {}).get("body_type", "Other"))
    df["ground_clearance_mm"] = df["model"].map(lambda m: specs.get(m, {}).get("ground_clearance_mm", 0))
    return df


def sorted_model_keys(specs: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(specs.keys(), key=lambda m: (specs[m]["brand"].lower(), m.lower()))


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
        if need == "Bad roads / high GC":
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


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_car_image_url(brand: str, model: str, year: int | None = None) -> str | None:
    """Reliable dual-fallback fetcher: Wikipedia summary -> Wikimedia Commons."""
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

    q = f"{year} {brand} {model}" if year else key
    url = (
        f"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrnamespace=6&gsrsearch={urllib.parse.quote(q)}&gsrlimit=5"
        f"&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json"
    )
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=4) as resp:
            pages = json.loads(resp.read().decode("utf-8")).get("query", {}).get("pages", {})
            for page in sorted(pages.values(), key=lambda p: p.get("index", 99)):
                info = page.get("imageinfo", [{}])[0]
                if info.get("mime") in ("image/jpeg", "image/png", "image/webp"):
                    return info.get("thumburl") or info.get("url")
    except Exception:
        pass
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_gallery_images(brand: str, model: str, year: int | None = None, limit: int = 4) -> list[str]:
    headers = {"User-Agent": "CarSense/1.0"}
    q = f"{year} {brand} {model}" if year else f"{brand} {model}"
    url = (
        f"https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrnamespace=6&gsrsearch={urllib.parse.quote(q)}&gsrlimit={limit + 4}"
        f"&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json"
    )
    results: list[str] = []
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            pages = json.loads(resp.read().decode("utf-8")).get("query", {}).get("pages", {})
            for page in sorted(pages.values(), key=lambda p: p.get("index", 99)):
                info = page.get("imageinfo", [{}])[0]
                if info.get("mime") in ("image/jpeg", "image/png", "image/webp"):
                    thumb = info.get("thumburl") or info.get("url")
                    if thumb and thumb not in results:
                        results.append(thumb)
                if len(results) >= limit:
                    break
    except Exception:
        pass
    return results


def calc_monthly_emi(principal: float, annual_rate_pct: float, years: int) -> float:
    if principal <= 0 or years <= 0:
        return 0.0
    n = years * 12
    r = (annual_rate_pct / 100.0) / 12.0
    if r == 0:
        return principal / n
    return principal * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)


def deal_color(status: str) -> str:
    return {"Great Deal": "tone-green", "Fair Price": "tone-blue", "Slightly Overpriced": "tone-amber", "Overpriced": "tone-red"}.get(status, "tone-blue")


def risk_color(risk: str) -> str:
    return {"Low": "tone-green", "Moderate": "tone-amber", "High": "tone-red"}.get(risk, "tone-blue")


def progress_bar_html(label: str, score: float) -> str:
    color = "#10B981" if score >= 75 else "#D97706" if score >= 50 else "#EF4444"
    return (
        f"<div class='bar-wrap'>"
        f"<div class='bar-head'><span>{label}</span><span style='font-variant-numeric:tabular-nums;color:{THEME['muted']};'>{score:.0f}/100</span></div>"
        f"<div class='bar-track'><div class='bar-fill' style='width:{max(0, min(100, score))}%;background:{color};'></div></div>"
        f"</div>"
    )


def build_price_bar(asking_price: int, fair_price: int) -> go.Figure:
    fair_low, fair_high = fair_price * 0.94, fair_price * 1.06
    max_x = max(asking_price, fair_high) * 1.18
    ask_color = "#10B981" if asking_price < fair_low else "#3B82F6" if asking_price <= fair_high else "#D97706" if asking_price <= fair_price * 1.15 else "#EF4444"
    fig = go.Figure()
    fig.add_vrect(
        x0=fair_low,
        x1=fair_high,
        fillcolor="rgba(59, 130, 246, 0.10)",
        line_width=0,
        annotation_text="Fair range (±6%)",
        annotation_position="top left",
        annotation_font=dict(color=THEME["muted"], size=11),
    )
    fig.add_trace(
        go.Bar(
            y=["Fair value", "Asking price"],
            x=[fair_price, asking_price],
            orientation="h",
            marker_color=["#6B7280", ask_color],
            text=[format_inr(fair_price), format_inr(asking_price)],
            textposition="outside",
            textfont=dict(color=THEME["text"], size=12),
            hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>",
            width=0.46,
        )
    )
    fig.update_layout(
        template=THEME["plotly_template"],
        xaxis=dict(range=[0, max_x], tickprefix="₹", separatethousands=True, gridcolor=THEME["grid"], tickfont=dict(color=THEME["muted"])),
        yaxis=dict(tickfont=dict(color=THEME["text"], size=12)),
        height=175,
        margin=dict(l=10, r=25, t=24, b=18),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_tco_bar(tco: dict[str, Any]) -> go.Figure:
    segments = [
        ("Fuel", tco["fuel_cost_3yr"], "#60A5FA"),
        ("Maintenance", tco["maintenance_cost_3yr"], "#FBBF24"),
        ("Depreciation", tco["resale_depreciation_3yr"], "#A78BFA"),
    ]
    fig = go.Figure()
    for name, amount, color in segments:
        fig.add_trace(
            go.Bar(
                y=["3-Year Cost"],
                x=[amount],
                name=name,
                orientation="h",
                marker_color=color,
                text=format_inr(amount),
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#111827", size=11, weight="bold"),
                hovertemplate=f"{name}: ₹%{{x:,.0f}}<extra></extra>",
                width=0.5,
            )
        )
    fig.update_layout(
        template=THEME["plotly_template"],
        barmode="stack",
        xaxis=dict(tickprefix="₹", separatethousands=True, gridcolor=THEME["grid"], tickfont=dict(color=THEME["muted"])),
        yaxis=dict(visible=False),
        height=130,
        margin=dict(l=4, r=4, t=10, b=36),
        legend=dict(orientation="h", yanchor="top", y=-0.38, x=0, font=dict(color=THEME["text"], size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def sidebar_inputs(specs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ordered_models = sorted_model_keys(specs)
    with st.sidebar:
        st.markdown("### Listing details")
        state_name = st.selectbox("Buyer state / city", list(STATE_CONFIG.keys()), index=0)
        state_short = STATE_CONFIG[state_name]["short"]

        include_luxury = st.toggle("Include luxury cars", value=False)
        if include_luxury:
            display_models = ordered_models
        else:
            display_models = [m for m in ordered_models if specs[m]["brand"] not in LUXURY_BRANDS]

        default_idx = display_models.index("City") if "City" in display_models else 0
        model = st.selectbox("Car model", display_models, index=default_idx, format_func=lambda m: f"{specs[m]['brand']} {m}")
        is_lux_car = specs[model]["brand"] in LUXURY_BRANDS

        c1, c2 = st.columns(2)
        with c1:
            variant = st.selectbox("Trim", ["Base", "Mid", "Top End"], index=1)
        with c2:
            year = st.selectbox("Year", list(range(2025, 2005, -1)), index=6)

        km_driven = st.slider("Kilometers driven", 1000, 180000, 42000, 1000)
        default_price = int(round(specs[model].get("base_price_inr", 1000000) * 0.55 / 10000) * 10000)
        asking_price_inr = st.number_input("Asking price (₹)", 100000, 12000000, max(150000, default_price), 10000)

        c3, c4 = st.columns(2)
        with c3:
            fuel_type = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])
        with c4:
            transmission = st.selectbox("Gearbox", ["Manual", "Automatic"], index=1 if is_lux_car else 0)

        owner_count = st.selectbox("Owners", [1, 2, 3], format_func=lambda o: f"{o}{'st' if o == 1 else 'nd' if o == 2 else 'rd'} Owner")
        selected_plate = st.selectbox("Registration plate", [f"{state_short} (Same state)", "Out-of-state plate"])
        registration_plate = "Same State" if selected_plate.startswith(state_short) else "Out-of-State"
        daily_commute_km = st.slider("Daily commute (km)", 5, 60, 20, 1)

        st.markdown("---")
        st.markdown("### Loan estimate")
        down_payment_pct = st.slider("Down payment (%)", 10, 100, 20, 5)
        interest_rate = st.slider("Interest rate (%)", 7.5, 14.0, 9.5, 0.25)
        loan_years = st.selectbox("Tenure (years)", [3, 4, 5, 6, 7], index=2)

    return {
        "car_params": {
            "model": model,
            "variant": variant,
            "year": max(2014, int(year)),
            "km_driven": int(km_driven),
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner_count": int(owner_count),
            "asking_price_inr": int(asking_price_inr),
            "daily_commute_km": int(daily_commute_km),
            "registration_plate": registration_plate,
        },
        "display_year": int(year),
        "state_name": state_name,
        "is_lux_car": is_lux_car,
        "include_luxury": include_luxury,
        "down_payment_pct": down_payment_pct,
        "interest_rate": interest_rate,
        "loan_years": loan_years,
    }


def render_car_photo_box(brand: str, model: str, year: int, body_type: str, gc_mm: int, height: int = 150) -> None:
    img_url = fetch_car_image_url(brand, model, year)
    if img_url:
        st.markdown(
            f"<div style='border-radius:8px;overflow:hidden;border:1px solid {THEME['border']};background:{THEME['card']};height:{height}px;display:flex;align-items:center;justify-content:center;'>"
            f"<img src='{img_url}' style='width:100%;height:100%;object-fit:cover;' />"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f"<div class='car-placeholder' style='height:{height}px;'><div><b>{brand} {model}</b></div><div>{body_type} · {gc_mm} mm GC</div></div>", unsafe_allow_html=True)


def main() -> None:
    specs = get_specs()
    market_df = get_market_data()
    ordered_models = sorted_model_keys(specs)

    st.markdown("## CarSense")
    inputs = sidebar_inputs(specs)
    car_params = inputs["car_params"]
    display_year = inputs["display_year"]
    state_info = STATE_CONFIG[inputs["state_name"]]
    is_lux_car = inputs["is_lux_car"]

    tab1, tab2, tab3 = st.tabs(["Evaluator", "Head-to-Head", "Market data"])

    with tab1:
        with st.popover("Find a car for my budget", use_container_width=True):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                budget_lakhs = st.slider("Max budget (₹ Lakhs)", 3, 100, 12, 1, key="rec_budget")
                seats_choice = st.selectbox("Seats", ["Any", "5-seater", "7-seater"], key="rec_seats")
            with fc2:
                need = st.selectbox(
                    "Primary need",
                    [
                        "City traffic & mileage",
                        "Bad roads / high GC",
                        "Low maintenance",
                        "Highway & comfort",
                        "Luxury / fun to drive",
                    ],
                    key="rec_need",
                )
            with fc3:
                fuel_pref = st.selectbox("Fuel", ["Any", "Petrol", "Diesel", "CNG"], key="rec_fuel")
                tx_pref = st.selectbox("Gearbox", ["Any", "Automatic", "Manual"], key="rec_tx")

            recs = recommend_cars(
                market_df=market_df,
                specs=specs,
                budget_max=budget_lakhs * 100_000,
                seats_choice=seats_choice,
                need=need,
                fuel_pref=fuel_pref,
                tx_pref=tx_pref,
                include_luxury=inputs["include_luxury"],
                top_n=5,
            )
            if recs.empty:
                st.info("No matching listings found for that budget and filter combo. Try raising the budget or setting Fuel/Gearbox to Any.")
            else:
                out = recs.copy()
                out["Car"] = out["brand"] + " " + out["model"] + " (" + out["variant"] + ")"
                out["Price"] = out["selling_price_inr"].map(format_inr)
                out["Odometer"] = out["km_driven"].map(lambda x: f"{x:,} km")
                out["GC"] = out["ground_clearance_mm"].map(lambda x: f"{x} mm")
                out["Match"] = out["match_score"].map(lambda x: f"{x * 100:.0f}%")
                st.dataframe(
                    out[["Car", "year", "seats", "fuel_type", "transmission", "Odometer", "GC", "Price", "Match"]]
                    .rename(columns={"year": "Year", "seats": "Seats", "fuel_type": "Fuel", "transmission": "Gearbox"}),
                    use_container_width=True,
                    hide_index=True,
                )

        analysis = analyze_car(**car_params)
        price_eval = analysis["price_evaluation"]
        breakdown = analysis["price_breakdown"]
        odo = analysis["odometer_and_wear"]
        blr = analysis["blr_suitability"]
        car_spec = analysis["specs"]
        tco = analysis["tco_3yr"]
        rto = analysis["rto_penalty"]
        alternatives = analysis["alternatives"]

        upfront_total = rto["total_upfront_cost_inr"] if rto["is_non_ka"] else price_eval["asking_price_inr"]
        down_payment_inr = upfront_total * (inputs["down_payment_pct"] / 100.0)
        monthly_emi = calc_monthly_emi(upfront_total - down_payment_inr, inputs["interest_rate"], inputs["loan_years"])
        monthly_running = tco["monthly_equivalent_inr"]
        total_monthly_hit = monthly_emi + monthly_running

        logo_url = BRAND_LOGOS.get(car_spec["brand"], "")
        logo_html = f"<img src='{logo_url}' class='brand-logo' />" if logo_url else ""

        img_col, hero_col = st.columns([0.95, 2.35])
        with img_col:
            render_car_photo_box(car_spec["brand"], car_params["model"], display_year, car_spec["body_type"], car_spec["ground_clearance_mm"])
        with hero_col:
            diff_pct = price_eval["price_diff_pct"]
            diff_inr = price_eval["price_diff_inr"]
            verdict_cls = deal_color(price_eval["deal_status"])
            st.markdown(
                f"<div class='hero-wrap'>"
                f"<p class='hero-title'>{logo_html} {display_year} {car_spec['brand']} {car_params['model']} {car_params['variant']}</p>"
                f"<p class='hero-sub'>{car_params['km_driven']:,} km · {car_params['fuel_type']} · {car_params['transmission']} · {car_params['owner_count']} owner · {state_info['short']}</p>"
                f"<div style='display:flex;gap:2.4rem;flex-wrap:wrap;'>"
                f"<div><div class='stat-label'>Verdict</div><div class='stat-val {verdict_cls}'>{price_eval['deal_status']}</div><div class='stat-note'>{format_inr(diff_inr)} ({diff_pct:+.1f}%) vs fair</div></div>"
                f"<div><div class='stat-label'>Fair value</div><div class='stat-val'>{format_inr(price_eval['fair_price_inr'])}</div><div class='stat-note'>Asking {format_inr(price_eval['asking_price_inr'])}</div></div>"
                f"<div><div class='stat-label'>Road score</div><div class='stat-val'>{blr['blr_score']:.0f}/100</div><div class='stat-note'>{blr['verdict']}</div></div>"
                f"<div><div class='stat-label'>Monthly total</div><div class='stat-val'>{format_inr(total_monthly_hit)}/mo</div><div class='stat-note'>EMI + running</div></div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )

        with st.expander(f"Photos of {car_spec['brand']} {car_params['model']}"):
            gallery_urls = fetch_gallery_images(car_spec["brand"], car_params["model"], display_year, limit=4)
            if gallery_urls:
                gcols = st.columns(len(gallery_urls))
                for col, url in zip(gcols, gallery_urls):
                    with col:
                        st.markdown(f"<div style='border-radius:6px;overflow:hidden;height:125px;'><img src='{url}' style='width:100%;height:100%;object-fit:cover;' /></div>", unsafe_allow_html=True)
            else:
                st.caption("No extra gallery images found.")

        if rto["is_non_ka"]:
            st.warning(f"Out-of-state plate ({state_info['short']}): estimated re-registration tax is **{format_inr(rto['ka_road_tax_inr'])}**. Upfront total: **{format_inr(upfront_total)}**.")
        car_age = 2026 - display_year
        if state_info["ncr_rule"] and ((car_params["fuel_type"] == "Diesel" and car_age >= 8) or (car_params["fuel_type"] == "Petrol" and car_age >= 13)):
            st.error(f"NCR rule: this {car_age}-year-old {car_params['fuel_type']} car is near or past the NGT ban limit.")
        elif state_info["coastal"]:
            st.info(f"{inputs['state_name']}: {state_info['note']}")

        if is_lux_car:
            lux_info = LUXURY_SPECS.get(car_params["model"])
            with st.container(border=True):
                st.markdown("**Common wears & expensive repairs**")
                if lux_info:
                    lc1, lc2 = st.columns([1.3, 1.0])
                    with lc1:
                        for w in lux_info["wears"]:
                            st.markdown(f"- {w}")
                    with lc2:
                        st.markdown(f"**Powertrain:** {lux_info['hp']} HP · {lux_info['power_label']}")
                        st.markdown(f"**Road fit:** {lux_info['indian_road_fit']}")
                lux_models = [m for m in LUXURY_SPECS.keys() if m in specs]
                if len(lux_models) >= 2:
                    with st.popover("Compare luxury cars", use_container_width=True):
                        pc1, pc2 = st.columns(2)
                        with pc1:
                            la = st.selectbox("Car A", lux_models, index=0, format_func=lambda m: f"{specs[m]['brand']} {m}", key="pop_la")
                        with pc2:
                            lb = st.selectbox("Car B", lux_models, index=1, format_func=lambda m: f"{specs[m]['brand']} {m}", key="pop_lb")
                        sa, sb = LUXURY_SPECS[la], LUXURY_SPECS[lb]
                        na, nb = f"{specs[la]['brand']} {la}", f"{specs[lb]['brand']} {lb}"
                        st.dataframe(pd.DataFrame([
                            {"Metric": "Horsepower", na: f"{sa['hp']} HP", nb: f"{sb['hp']} HP"},
                            {"Metric": "Luxury score", na: f"{sa['luxury_score']}/100", nb: f"{sb['luxury_score']}/100"},
                            {"Metric": "Reliability", na: f"{specs[la]['reliability_score']}/5", nb: f"{specs[lb]['reliability_score']}/5"},
                            {"Metric": "Ground clearance", na: f"{specs[la]['ground_clearance_mm']} mm", nb: f"{specs[lb]['ground_clearance_mm']} mm"},
                            {"Metric": "Road fit", na: sa["indian_road_fit"], nb: sb["indian_road_fit"]},
                        ]), use_container_width=True, hide_index=True)

        c_left, c_right = st.columns([1.25, 0.95])
        with c_left:
            with st.container(border=True):
                st.markdown("**Asking vs. fair value**")
                st.plotly_chart(build_price_bar(price_eval["asking_price_inr"], price_eval["fair_price_inr"]), use_container_width=True)
        with c_right:
            with st.container(border=True):
                st.markdown(
                    f"**Road readiness ({state_info['short']})**<br><br>"
                    f"{progress_bar_html('Ground clearance', blr['clearance_score'])}"
                    f"{progress_bar_html('Traffic comfort', blr['traffic_score'])}"
                    f"{progress_bar_html('Reliability & service', blr['reliability_service_score'])}"
                    f"<div class='stat-note' style='margin-top:0.5rem;'>Rollback risk: <span class='{risk_color(odo['odometer_rollback_risk'])}'>{odo['odometer_rollback_risk']}</span> ({odo['avg_km_per_year']:,.0f} km/yr)</div>",
                    unsafe_allow_html=True,
                )

        adj_left, adj_right = st.columns([1.15, 1.05])
        with adj_left:
            rows_html = f"<div class='adj-row'><span>Baseline ({car_params['year']}, {breakdown['baseline_km']:,} km)</span><span>{format_inr(breakdown['baseline_price_inr'])}</span></div>"
            for item in breakdown["factors"][:-1]:
                val = item["impact_inr"]
                if val == 0:
                    continue
                cls = "tone-green" if val > 0 else "tone-red"
                rows_html += f"<div class='adj-row'><span>{item['label']}</span><span class='{cls}'>{'+' if val > 0 else ''}{format_inr(val)}</span></div>"
            rows_html += f"<div class='adj-row' style='font-weight:600;'><span>Fair value</span><span>{format_inr(breakdown['fair_price_inr'])}</span></div>"
            s_val = breakdown["factors"][-1]["impact_inr"]
            s_cls = "tone-green" if s_val <= 0 else "tone-red"
            s_lbl = "Discount vs fair" if s_val <= 0 else "Markup vs fair"
            rows_html += f"<div class='adj-row'><span>{s_lbl}</span><span class='{s_cls}'>{'+' if s_val > 0 else ''}{format_inr(s_val)}</span></div>"
            rows_html += f"<div class='adj-row' style='font-weight:600;color:{THEME['heading']};'><span>Asking price</span><span>{format_inr(breakdown['asking_price_inr'])}</span></div>"
            with st.container(border=True):
                st.markdown(f"**Price breakdown**{rows_html}", unsafe_allow_html=True)

        with adj_right:
            with st.container(border=True):
                st.markdown(
                    f"**Monthly budget**"
                    f"<div class='adj-row'><span>Loan EMI ({inputs['loan_years']} yrs @ {inputs['interest_rate']}%)</span><span>{format_inr(monthly_emi)}/mo</span></div>"
                    f"<div class='adj-row'><span>3-yr avg running</span><span>{format_inr(monthly_running)}/mo</span></div>"
                    f"<div class='adj-row'><span>Down payment ({inputs['down_payment_pct']}%)</span><span>{format_inr(down_payment_inr)}</span></div>"
                    f"<div class='adj-row' style='font-weight:600;color:{THEME['heading']};'><span>Total monthly</span><span>{format_inr(total_monthly_hit)}/mo</span></div>",
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            st.markdown("**3-year ownership cost**")
            st.plotly_chart(build_tco_bar(tco), use_container_width=True)
            st.caption(f"Total 3-year cost: {format_inr(tco['total_3yr_cost_inr'])} (~{format_inr(tco['monthly_equivalent_inr'])}/mo) for {tco['daily_commute_km']} km/day.")

        d_left, d_right = st.columns(2)
        with d_left:
            with st.container(border=True):
                st.markdown("**Odometer & wear**")
                if odo["odometer_rollback_risk"] == "High":
                    st.error(odo["rollback_note"])
                elif odo["odometer_rollback_risk"] == "Moderate":
                    st.warning(odo["rollback_note"])
                else:
                    st.success(odo["rollback_note"])
                for alert in odo["maintenance_alerts"]:
                    st.warning(alert)
        with d_right:
            with st.container(border=True):
                st.markdown("**Inspection checklist**")
                checked = sum(1 for i, item in enumerate(blr["inspection_checklist"], 1) if st.checkbox(item, key=f"chk_{car_params['model']}_{display_year}_{i}"))
                st.progress(checked / 4, text=f"{checked}/4 checked")

        if alternatives:
            with st.container(border=True):
                st.markdown("**Similar budget alternatives**")
                alt_df = pd.DataFrame(alternatives)
                alt_df["Car"] = alt_df["brand"] + " " + alt_df["model"] + " (" + alt_df["variant"] + ")"
                alt_df["Price"] = alt_df["price_inr"].map(format_inr)
                alt_df["Odometer"] = alt_df["km_driven"].map(lambda x: f"{x:,} km")
                alt_df["Clearance"] = alt_df["ground_clearance_mm"].map(lambda x: f"{x} mm")
                alt_df["Score"] = alt_df["blr_score"].map(lambda x: f"{x:.1f}/100")
                st.dataframe(alt_df[["Car", "year", "fuel_type", "transmission", "Odometer", "Clearance", "Score", "Price"]].rename(columns={"year": "Year", "fuel_type": "Fuel", "transmission": "Gearbox"}), use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Compare two listings")
        col_a, col_b = st.columns(2)
        def mini_form(prefix: str, def_model: str, def_year: int, def_km: int, def_tx: str, def_price: int) -> dict[str, Any]:
            idx = ordered_models.index(def_model) if def_model in ordered_models else 0
            m = st.selectbox("Model", ordered_models, index=idx, format_func=lambda x: f"{specs[x]['brand']} {x}", key=f"{prefix}_m")
            c1, c2 = st.columns(2)
            with c1:
                v = st.selectbox("Trim", ["Base", "Mid", "Top End"], index=1, key=f"{prefix}_v")
                f = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG"], key=f"{prefix}_f")
                o = st.selectbox("Owners", [1, 2, 3], key=f"{prefix}_o")
            with c2:
                y = st.selectbox("Year", list(range(2025, 2005, -1)), index=2025 - def_year, key=f"{prefix}_y")
                t = st.selectbox("Gearbox", ["Manual", "Automatic"], index=0 if def_tx == "Manual" else 1, key=f"{prefix}_t")
                km = st.number_input("Odometer (km)", 1000, 250000, def_km, 1000, key=f"{prefix}_km")
            p = st.number_input("Asking price (₹)", 100000, 12000000, def_price, 10000, key=f"{prefix}_p")
            return {"model": m, "variant": v, "year": max(2014, int(y)), "display_year": int(y), "km_driven": int(km), "fuel_type": f, "transmission": t, "owner_count": int(o), "asking_price_inr": int(p)}

        with col_a:
            with st.container(border=True):
                params_a = mini_form("cmp_a", "City", 2019, 48000, "Manual", 870000)
                render_car_photo_box(specs[params_a["model"]]["brand"], params_a["model"], params_a["display_year"], specs[params_a["model"]]["body_type"], specs[params_a["model"]]["ground_clearance_mm"], height=160)
        with col_b:
            with st.container(border=True):
                params_b = mini_form("cmp_b", "Nexon", 2021, 42000, "Automatic", 960000)
                render_car_photo_box(specs[params_b["model"]]["brand"], params_b["model"], params_b["display_year"], specs[params_b["model"]]["body_type"], specs[params_b["model"]]["ground_clearance_mm"], height=160)

        res_a = analyze_car(**{k: v for k, v in params_a.items() if k != "display_year"})
        res_b = analyze_car(**{k: v for k, v in params_b.items() if k != "display_year"})
        na = f"{specs[params_a['model']]['brand']} {params_a['model']} ({params_a['display_year']})"
        nb = f"{specs[params_b['model']]['brand']} {params_b['model']} ({params_b['display_year']})"
        st.dataframe(pd.DataFrame([
            {"Metric": "Asking price", na: format_inr(res_a["price_evaluation"]["asking_price_inr"]), nb: format_inr(res_b["price_evaluation"]["asking_price_inr"])},
            {"Metric": "Fair price", na: format_inr(res_a["price_evaluation"]["fair_price_inr"]), nb: format_inr(res_b["price_evaluation"]["fair_price_inr"])},
            {"Metric": "Verdict", na: res_a["price_evaluation"]["deal_status"], nb: res_b["price_evaluation"]["deal_status"]},
            {"Metric": "Ground clearance", na: f"{res_a['specs']['ground_clearance_mm']} mm", nb: f"{res_b['specs']['ground_clearance_mm']} mm"},
            {"Metric": "Rollback risk", na: res_a["odometer_and_wear"]["odometer_rollback_risk"], nb: res_b["odometer_and_wear"]["odometer_rollback_risk"]},
            {"Metric": "Road score", na: f"{res_a['blr_suitability']['blr_score']:.1f}/100", nb: f"{res_b['blr_suitability']['blr_score']:.1f}/100"},
        ]), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Market data")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Listings", f"{len(market_df):,}")
        m2.metric("Median price", format_inr(market_df["selling_price_inr"].median()))
        m3.metric("Automatic share", f"{(market_df['transmission'] == 'Automatic').mean() * 100:.1f}%")
        m4.metric("Median odometer", f"{int(market_df['km_driven'].median()):,} km")

        f1, f2 = st.columns(2)
        with f1:
            selected_fuels = st.multiselect("Fuel", sorted(market_df["fuel_type"].unique()), default=sorted(market_df["fuel_type"].unique()))
        with f2:
            selected_bodies = st.multiselect("Body type", sorted(market_df["body_type"].unique()), default=sorted(market_df["body_type"].unique()))
        filtered = market_df[market_df["fuel_type"].isin(selected_fuels) & market_df["body_type"].isin(selected_bodies)]
        if not filtered.empty:
            dep_df = filtered.groupby(["year", "body_type"], as_index=False)["selling_price_inr"].mean().sort_values("year")
            dep_fig = px.line(
                dep_df,
                x="year",
                y="selling_price_inr",
                color="body_type",
                markers=True,
                title="Average resale price by model year",
                labels={"year": "Model year", "selling_price_inr": "Average price (INR)", "body_type": "Body type"},
            )
            dep_fig.update_yaxes(tickprefix="₹", separatethousands=True)
            dep_fig.update_layout(
                template=THEME["plotly_template"],
                height=390,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(dep_fig, use_container_width=True)


if __name__ == "__main__":
    main()
