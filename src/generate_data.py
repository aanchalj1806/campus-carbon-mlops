"""
generate_data.py - Synthetic daily data generator for campus-carbon-mlops.

Simulates daily energy use and CO2 emissions for an Indian engineering
college in Indore (~3000 students). The data is synthetic, but the CO2
calculation uses real-world emission factors (see constants below).

Run:  python src/generate_data.py
Output:
    data/campus_data.csv   - 2 years of daily data
    data/data_overview.html - interactive plotly chart of the data
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Emission factors (change these to update how CO2 is calculated)
# ---------------------------------------------------------------------------
GRID_EF_KG_PER_KWH = 0.71    # kg CO2 per kWh of Indian grid electricity (CEA baseline)
DIESEL_EF_KG_PER_LITRE = 2.68  # kg CO2 per litre of diesel burned in the generator
BUS_EF_KG_PER_TRIP = 12.0     # kg CO2 per campus bus trip (~15 km diesel bus round trip)

# ---------------------------------------------------------------------------
# Campus settings
# ---------------------------------------------------------------------------
SEED = 42                     # fixed seed for reproducibility
MAX_OCCUPANCY = 3000          # approximate number of students on campus
TOTAL_AC_UNITS = 120          # AC units installed across campus
AC_KWH_PER_UNIT_PER_DAY = 30  # electricity one AC unit uses on a day it runs

# Project paths (relative to the repo root, wherever it is cloned)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

COLUMNS = [
    "date", "electricity_kwh", "diesel_litres", "num_ac_units", "bus_trips",
    "occupancy", "is_holiday", "is_exam_week", "temperature_c", "co2_kg",
]


def compute_co2(electricity_kwh, diesel_litres, bus_trips):
    """Return CO2 in kg from the three emission sources."""
    return (
        electricity_kwh * GRID_EF_KG_PER_KWH
        + diesel_litres * DIESEL_EF_KG_PER_LITRE
        + bus_trips * BUS_EF_KG_PER_TRIP
    )


def _indore_temperature(dates, rng):
    """
    Daily daytime temperature for Indore, built from typical monthly values:
    hot April-June (peaks ~42C in May), monsoon-cooled July-September,
    coolest December-January (~12C on cold days). Gaussian noise added.
    """
    # Typical daytime temperature (C) for the middle of each month, Jan..Dec
    monthly_temp = [15, 19, 26, 33, 37, 33, 28, 27, 27, 26, 21, 16]
    mid_month_day = [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]
    # Smoothly interpolate between months (wrapping Dec -> Jan)
    xp = [mid_month_day[-1] - 365] + mid_month_day + [mid_month_day[0] + 365]
    fp = [monthly_temp[-1]] + monthly_temp + [monthly_temp[0]]
    seasonal = np.interp(dates.day_of_year.to_numpy(), xp, fp)
    temp = seasonal + rng.normal(0, 2.0, len(dates))
    return np.clip(temp, 8, 44).round(1)


def _holiday_flags(dates):
    """
    Mark holidays: Sundays, a few national/festival days, summer vacation
    (mid-May to June) and winter break (last week of December).
    """
    month, day = dates.month, dates.day
    fixed_holidays = {(1, 26), (8, 15), (10, 2), (11, 1), (11, 2), (3, 8), (12, 25)}
    is_fixed = np.array([(m, d) in fixed_holidays for m, d in zip(month, day)])
    summer_break = ((month == 5) & (day >= 15)) | (month == 6)
    winter_break = (month == 12) & (day >= 24)
    is_sunday = dates.day_of_week == 6
    return (is_fixed | summer_break | winter_break | is_sunday).astype(int)


def _exam_week_flags(dates):
    """Mark exam weeks: mid-semester (early Oct, early Mar) and end-semester (early Dec, late Apr)."""
    month, day = dates.month, dates.day
    exams = (
        ((month == 10) & (day <= 7))
        | ((month == 3) & (day <= 7))
        | ((month == 12) & (day >= 1) & (day <= 14))
        | ((month == 4) & (day >= 20))
    )
    return exams.astype(int)


def generate_campus_data(start_date="2023-01-01", days=730, scale_factor=1.0, seed=SEED):
    """
    Generate synthetic daily campus data.

    Args:
        start_date:   first date in the series (string or datetime)
        days:         number of days to generate
        scale_factor: multiplier on occupancy and electricity, used to simulate
                      drift (e.g. 1.3 = campus grew by 30%)
        seed:         random seed for reproducibility

    Returns:
        pandas DataFrame with the columns listed in COLUMNS.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")
    n = len(dates)

    temperature = _indore_temperature(dates, rng)
    is_holiday = _holiday_flags(dates)
    is_exam_week = _exam_week_flags(dates) * (1 - is_holiday)  # no exams on holidays
    is_saturday = (dates.day_of_week == 5).astype(int)

    # --- Occupancy: full on weekdays, lower on Saturdays, very low on holidays
    base_occ = np.full(n, 0.85 * MAX_OCCUPANCY)
    base_occ = np.where(is_saturday == 1, 0.45 * MAX_OCCUPANCY, base_occ)
    base_occ = np.where(is_holiday == 1, 0.12 * MAX_OCCUPANCY, base_occ)
    base_occ = base_occ * (1 + 0.08 * is_exam_week)        # exams bring more students
    occupancy = base_occ + rng.normal(0, 80, n)
    occupancy = np.clip(occupancy * scale_factor, 50, MAX_OCCUPANCY * scale_factor * 1.05)
    occupancy = occupancy.round().astype(int)
    occ_ratio = occupancy / (MAX_OCCUPANCY * scale_factor)  # 0..~1, share of campus in use

    # --- AC units: switched on above ~24C, scaled by how busy the campus is
    heat = np.clip((temperature - 24) / 16, 0, 1)            # 0 at 24C, 1 at 40C
    num_ac_units = TOTAL_AC_UNITS * heat * (0.3 + 0.7 * occ_ratio) + rng.normal(0, 4, n)
    num_ac_units = np.clip(num_ac_units, 0, TOTAL_AC_UNITS).round().astype(int)

    # --- Electricity (kWh): base load + people-driven load + AC load + exam lab/library load
    base_load = 2900                                        # street lights, servers, hostels, pumps
    people_load = 2600 * occ_ratio                          # labs, classrooms, lighting, fans
    ac_load = num_ac_units * AC_KWH_PER_UNIT_PER_DAY        # AC electricity
    exam_load = 300 * is_exam_week                          # library and labs open longer
    electricity = (base_load + people_load + ac_load + exam_load) * scale_factor
    electricity = electricity + rng.normal(0, 200, n)
    electricity = np.clip(electricity, 2500, None).round(1)

    # --- Diesel (L): generator runs during power cuts, which are more frequent in summer
    cut_prob = 0.12 + 0.30 * heat                           # 12% in winter, up to ~42% in peak summer
    power_cut = rng.random(n) < cut_prob
    diesel = np.where(power_cut, rng.uniform(15, 45, n) + 15 * heat, rng.uniform(0, 5, n))
    diesel = np.clip(diesel + rng.normal(0, 2, n), 0, 60).round(1)

    # --- Bus trips: depend on occupancy (fewer on holidays)
    bus_trips = 20 + 40 * occ_ratio / 1.05 + rng.normal(0, 3, n)
    bus_trips = np.clip(bus_trips, 20, 60).round().astype(int)

    co2_kg = compute_co2(electricity, diesel, bus_trips).round(1)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "electricity_kwh": electricity,
        "diesel_litres": diesel,
        "num_ac_units": num_ac_units,
        "bus_trips": bus_trips,
        "occupancy": occupancy,
        "is_holiday": is_holiday,
        "is_exam_week": is_exam_week,
        "temperature_c": temperature,
        "co2_kg": co2_kg,
    })
    return df[COLUMNS]


def generate_random_days(days=60, scale_factor=1.0, year_start="2025-01-01", seed=SEED + 1):
    """
    Return `days` random days sampled from one freshly simulated year.

    Sampling across the whole year keeps the seasons balanced, so any drift
    we detect comes from `scale_factor`, not from winter vs summer.
    """
    year = generate_campus_data(start_date=year_start, days=365, scale_factor=scale_factor, seed=seed)
    batch = year.sample(n=days, random_state=seed)
    return batch.sort_values("date").reset_index(drop=True)


def generate_normal_batch(days=60, seed=SEED + 2):
    """A new batch from the same conditions as the training data (should show no drift)."""
    return generate_random_days(days=days, scale_factor=1.0, seed=seed)


def generate_new_hostel_batch(days=60, seed=SEED + 1):
    """
    Simulate drift: a new hostel is added, so occupancy and electricity
    rise by ~30%. Returns 60 days of data from 2025 (after the 2-year dataset).
    """
    return generate_random_days(days=days, scale_factor=1.3, seed=seed)


def save_overview_plot(df, path):
    """Save an interactive HTML chart of the main series (opens in any browser)."""
    dates = pd.to_datetime(df["date"])
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        subplot_titles=("CO2 (kg/day)", "Electricity (kWh/day)", "Temperature (C)", "Occupancy"),
    )
    fig.add_trace(go.Scatter(x=dates, y=df["co2_kg"], name="CO2"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=df["electricity_kwh"], name="Electricity"), row=2, col=1)
    fig.add_trace(go.Scatter(x=dates, y=df["temperature_c"], name="Temperature"), row=3, col=1)
    fig.add_trace(go.Scatter(x=dates, y=df["occupancy"], name="Occupancy"), row=4, col=1)
    fig.update_layout(height=900, title="Campus data overview (synthetic)", showlegend=False)
    fig.write_html(path)


def main():
    """Generate the 2-year dataset, print summary stats, and save CSV + plot."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_campus_data(start_date="2023-01-01", days=730, scale_factor=1.0)
    csv_path = DATA_DIR / "campus_data.csv"
    df.to_csv(csv_path, index=False)

    pd.set_option("display.width", 140)
    print(f"Saved {len(df)} rows to {csv_path.relative_to(ROOT_DIR)}")
    print(f"Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}\n")
    print("Summary statistics:")
    print(df.drop(columns="date").describe().round(1).T[["mean", "std", "min", "max"]])

    yearly_tonnes = df.groupby(df["date"].str[:4])["co2_kg"].sum() / 1000
    print("\nTotal CO2 per year (tonnes):")
    print(yearly_tonnes.round(1).to_string())

    hostel = generate_new_hostel_batch()
    print("\nNew-hostel drift batch (60 days) vs original averages:")
    for col in ["electricity_kwh", "occupancy", "co2_kg"]:
        print(f"  {col:16s} original={df[col].mean():8.1f}  hostel={hostel[col].mean():8.1f}")

    plot_path = DATA_DIR / "data_overview.html"
    save_overview_plot(df, plot_path)
    print(f"\nSaved plot to {plot_path.relative_to(ROOT_DIR)} (open it in a browser)")


if __name__ == "__main__":
    main()
