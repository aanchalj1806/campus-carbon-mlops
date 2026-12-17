"""
dashboard.py - Streamlit dashboard for campus-carbon-mlops.

Tabs:
  1. Trends            - monthly CO2, breakdown by source, key metrics, anomaly chart
  2. Predict           - form that calls the FastAPI /predict endpoint
  3. Reduce Emissions  - what-if sliders for AC, diesel and bus trips
  4. Monitoring        - simulate a new hostel: drift check + retrain + promotion

Run (with the API running on port 8000):
    streamlit run app/dashboard.py
"""

import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.anomaly import detect_anomalies  # noqa: E402
from src.generate_data import (  # noqa: E402
    AC_KWH_PER_UNIT_PER_DAY, BUS_EF_KG_PER_TRIP, DIESEL_EF_KG_PER_LITRE, GRID_EF_KG_PER_KWH,
)
from src.train import DATA_PATH  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:8000")
KG_CO2_PER_TREE_PER_YEAR = 21  # a mature tree absorbs roughly 21 kg CO2 per year

st.set_page_config(page_title="Campus Carbon MLOps", page_icon="🌱", layout="wide")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_data():
    """Read the campus data and add CO2 per source (in kg)."""
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["co2_electricity"] = df["electricity_kwh"] * GRID_EF_KG_PER_KWH
    df["co2_diesel"] = df["diesel_litres"] * DIESEL_EF_KG_PER_LITRE
    df["co2_transport"] = df["bus_trips"] * BUS_EF_KG_PER_TRIP
    return df


def api_health():
    """Return the API /health response, or None if the API is not reachable."""
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except requests.RequestException:
        return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.title("🌱 Campus Carbon MLOps")
st.caption("Daily CO2 prediction, drift monitoring and automatic retraining for a ~3000-student campus "
           "(simulated data, real emission factors).")

if not DATA_PATH.exists():
    st.error("data/campus_data.csv not found. Run `python src/generate_data.py` and `python src/train.py`.")
    st.stop()

df = load_data()
health = api_health()

with st.sidebar:
    st.header("System status")
    if health is None:
        st.error(f"API offline ({API_URL})")
    elif health["status"] == "ok":
        st.success(f"API online · model v{health['model_version']} ({health['model_type']})")
    else:
        st.warning("API online but no model loaded. Run `python src/train.py`.")
    st.metric("Days of data", len(df))
    st.caption(f"{df['date'].min():%d %b %Y} → {df['date'].max():%d %b %Y}")
    st.divider()
    st.markdown("**Emission factors**")
    st.caption(f"Grid electricity: {GRID_EF_KG_PER_KWH} kg/kWh  \nDiesel: {DIESEL_EF_KG_PER_LITRE} kg/L  \n"
               f"Bus trip: {BUS_EF_KG_PER_TRIP} kg/trip")

tab_trends, tab_predict, tab_reduce, tab_monitor = st.tabs(
    ["📈 Trends", "🔮 Predict", "♻️ Reduce Emissions", "🛰️ Monitoring"])

# ---------------------------------------------------------------------------
# Tab 1: Trends
# ---------------------------------------------------------------------------
with tab_trends:
    recent = df.tail(365)  # the latest 365 days of data
    c1, c2, c3 = st.columns(3)
    c1.metric("Total CO2, latest 365 days", f"{recent['co2_kg'].sum() / 1000:,.0f} t")
    c2.metric("Average per day", f"{df['co2_kg'].mean():,.0f} kg")
    c3.metric("Average per student per year", f"{df['co2_kg'].mean() * 365 / 3000:,.0f} kg")

    # Average per day x days in month, so months with missing days are still comparable
    monthly = df.set_index("date")[["co2_electricity", "co2_diesel", "co2_transport"]] \
        .resample("MS").mean().dropna()
    monthly = monthly.mul(monthly.index.days_in_month, axis=0).div(1000).reset_index()
    monthly.columns = ["month", "Electricity", "Diesel", "Transport"]

    left, right = st.columns([2, 1])
    with left:
        fig = px.bar(monthly, x="month", y=["Electricity", "Diesel", "Transport"],
                     title="Monthly CO2 by source (tonnes)", labels={"value": "tonnes", "month": ""},
                     color_discrete_sequence=["#2E86AB", "#E4572E", "#F3A712"])
        fig.update_layout(legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with right:
        totals = monthly[["Electricity", "Diesel", "Transport"]].sum()
        pie = px.pie(values=totals.values, names=totals.index, title="Share by source", hole=0.45,
                     color_discrete_sequence=["#2E86AB", "#E4572E", "#F3A712"])
        st.plotly_chart(pie, width="stretch")

    # Daily electricity with Isolation Forest anomalies as red dots
    flagged = detect_anomalies(df)
    anomalies = flagged[flagged["is_anomaly"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=flagged["date"], y=flagged["electricity_kwh"], mode="lines",
                             name="Electricity (kWh)", line=dict(color="#2E86AB", width=1)))
    fig.add_trace(go.Scatter(x=anomalies["date"], y=anomalies["electricity_kwh"], mode="markers",
                             name="Anomaly", marker=dict(color="red", size=9),
                             customdata=anomalies[["expected_kwh", "excess_kwh"]],
                             hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} kWh<br>expected %{customdata[0]:,.0f}"
                                           "<br>excess %{customdata[1]:,.0f}<extra></extra>"))
    fig.update_layout(title=f"Daily electricity with anomalies ({len(anomalies)} days flagged by Isolation Forest)",
                      yaxis_title="kWh")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Tab 2: Predict
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Predict CO2 for a day")
    with st.form("predict"):
        c1, c2, c3 = st.columns(3)
        day = c1.date_input("Date", value=date(2025, 4, 15))
        temperature = c1.slider("Temperature (°C)", 5.0, 45.0, 36.0, 0.5)
        occupancy = c1.number_input("Occupancy", 0, 10000, 2600, step=50)
        electricity = c2.number_input("Electricity (kWh)", 0.0, 20000.0, 6500.0, step=100.0)
        diesel = c2.number_input("Diesel (litres)", 0.0, 200.0, 25.0, step=1.0)
        ac_units = c2.number_input("AC units running", 0, 500, 60)
        bus_trips = c3.number_input("Bus trips", 0, 200, 50)
        is_holiday = c3.checkbox("Holiday")
        is_exam = c3.checkbox("Exam week")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        payload = {"date": day.isoformat(), "electricity_kwh": electricity, "diesel_litres": diesel,
                   "num_ac_units": int(ac_units), "bus_trips": int(bus_trips), "occupancy": int(occupancy),
                   "is_holiday": int(is_holiday), "is_exam_week": int(is_exam), "temperature_c": temperature}
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if r.status_code == 200:
                out = r.json()
                st.success(f"Predicted emissions: **{out['co2_kg']:,.0f} kg CO2** "
                           f"(≈ {out['co2_kg'] / 1000:.2f} tonnes) · model v{out['model_version']} "
                           f"({out['model_type']})")
            else:
                st.error(f"API error {r.status_code}: {r.json().get('detail')}")
        except requests.RequestException:
            st.error(f"Could not reach the API at {API_URL}. Start it with `uvicorn app.api:app --port 8000`.")

# ---------------------------------------------------------------------------
# Tab 3: Reduce Emissions
# ---------------------------------------------------------------------------
with tab_reduce:
    st.subheader("What if we…")
    last_year = df.tail(365)  # the latest 365 days of data
    annual_ac_kwh = last_year["num_ac_units"].sum() * AC_KWH_PER_UNIT_PER_DAY
    annual_diesel = last_year["diesel_litres"].sum()
    annual_trips = last_year["bus_trips"].sum()
    annual_total_t = last_year["co2_kg"].sum() / 1000

    c1, c2, c3 = st.columns(3)
    ac_pct = c1.slider("Reduce AC usage by (%)", 0, 50, 20,
                       help="e.g. set thermostats to 26°C, switch off ACs in empty rooms")
    diesel_pct = c2.slider("Reduce diesel by (%)", 0, 100, 30,
                           help="e.g. solar + battery backup instead of the generator")
    bus_pct = c3.slider("Shift bus trips to zero-emission options (%)", 0, 100, 25,
                        help="e.g. cycling, walking or shared e-rickshaws charged from campus solar")

    save_ac = annual_ac_kwh * ac_pct / 100 * GRID_EF_KG_PER_KWH / 1000
    save_diesel = annual_diesel * diesel_pct / 100 * DIESEL_EF_KG_PER_LITRE / 1000
    save_bus = annual_trips * bus_pct / 100 * BUS_EF_KG_PER_TRIP / 1000
    total_save = save_ac + save_diesel + save_bus

    m1, m2, m3 = st.columns(3)
    m1.metric("Annual CO2 saved", f"{total_save:,.1f} t", f"-{total_save / annual_total_t:.1%} of total")
    m2.metric("Equivalent trees planted", f"{total_save * 1000 / KG_CO2_PER_TREE_PER_YEAR:,.0f} 🌳")
    m3.metric("Current annual emissions", f"{annual_total_t:,.0f} t")

    bars = px.bar(x=["AC", "Diesel", "Bus trips"], y=[save_ac, save_diesel, save_bus],
                  labels={"x": "", "y": "tonnes CO2 / year"}, title="Savings by measure",
                  color_discrete_sequence=["#3BB273"])
    st.plotly_chart(bars, width="stretch")
    st.caption(f"Based on the last 365 days of data. One tree ≈ {KG_CO2_PER_TREE_PER_YEAR} kg CO2/year.")

# ---------------------------------------------------------------------------
# Tab 4: Monitoring
# ---------------------------------------------------------------------------
with tab_monitor:
    st.subheader("Drift monitoring and automatic retraining")
    st.write("A new hostel adds ~30% more students and electricity. The pipeline checks the new data for "
             "drift, retrains if needed, and promotes the new model only if it is more accurate.")

    b1, b2 = st.columns(2)
    run_hostel = b1.button("🏢 Simulate new hostel added", type="primary", width="stretch")
    run_normal = b2.button("📅 Check a normal batch", width="stretch")

    if run_hostel or run_normal:
        from src.retrain import run_retraining  # imported here so the other tabs load fast
        with st.spinner("Checking drift and retraining... (about 30 seconds)"):
            st.session_state["summary"] = run_retraining(simulate_hostel=run_hostel, verbose=False)
        try:
            requests.post(f"{API_URL}/reload-model", timeout=30)
        except requests.RequestException:
            pass
        st.rerun()  # refresh sidebar status and charts with the new data

    summary = st.session_state.get("summary")
    if summary:
        drift = summary["drift"]
        st.markdown(f"**Last run:** {summary['source']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Drift detected", "YES" if drift["drift_detected"] else "No")
        c2.metric("Drifted columns", f"{drift['drifted_count']}/{drift['total_columns']}",
                  f"{drift['drift_share']:.0%} (threshold 30%)", delta_color="off")
        if summary["retrained"]:
            c3.metric("Old vs new RMSE", f"{summary['new_rmse']:.4f}",
                      f"{summary['new_rmse'] - summary['old_rmse']:+.4f} vs champion "
                      f"({summary['old_rmse']:.4f})", delta_color="inverse")
        else:
            c3.metric("Retrained", "No")
        c4.metric("Active model", f"v{summary['active_version']}",
                  "promoted" if summary["promoted"] else "unchanged", delta_color="off")

        if summary["retrained"]:
            st.info(f"New best model: {summary['new_model_type']} · "
                    + ("**promoted to champion**" if summary["promoted"]
                       else f"champion v{summary['old_version']} kept (still better)"))
            st.dataframe(pd.DataFrame(summary["candidates"]).round(4), hide_index=True)
        else:
            st.success("No drift detected, model unchanged.")

        table = pd.DataFrame([{"column": c, "test": v["test"], "p_value": f"{v['p_value']:.2e}",
                               "drifted": "🔴 yes" if v["drifted"] else "🟢 no"}
                              for c, v in drift["columns"].items()])
        st.markdown("**Per-column drift**")
        st.dataframe(table, hide_index=True, width="stretch")

        report = Path(drift["report_path"])
        if report.exists():
            st.download_button("Download full Evidently report (HTML)", report.read_bytes(),
                               file_name="drift_report.html", mime="text/html")
    else:
        st.caption("Press a button to run the pipeline.")

    if health and health.get("model_version"):
        st.caption(f"API is serving model version {health['model_version']} ({health['model_type']}).")
