import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp
import streamlit as st
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image
)

st.set_page_config(page_title="IDT PROJECT", layout="wide")
st.title(" Adaptive EV Charging and Power Allocation SYSTEM")
st.caption("SDG 7: Clean Energy | Simulation with sample data and graphs")

# ---------- Settings ----------
n_evs = st.sidebar.slider("Number of EVs", 4, 20, 10)
chargers = st.sidebar.slider("Chargers", 1, 8, 4)
solar_peak = st.sidebar.slider("Solar panel size (kW)", 0, 60, 30)
grid_limit = st.sidebar.slider("Grid limit (kW)", 5, 60, 20)
weather = st.sidebar.selectbox("Weather", ["Sunny", "Cloudy", "Rainy"])

DT = 0.5        # each time step is half an hour
P_MAX = 7.2     # maximum kW per charger
CO2_PER_KWH = 0.727   # India grid average, kg CO2 per kWh (CEA v20)
hours = np.arange(0, 24, DT)

# Solar: zero at night, highest at noon
factor = {"Sunny": 1.0, "Cloudy": 0.5, "Rainy": 0.2}[weather]
solar = solar_peak * factor * np.clip(np.sin(np.pi * (hours - 6) / 12), 0, None)

# Grid price in ₹ per kWh (sample values)
price = np.where((hours >= 18) & (hours < 22), 10.0, 7.0)

# ---------- EV data ----------
rng = np.random.default_rng(42)
arrive = rng.integers(7, 16, n_evs)
depart = arrive + rng.integers(3, 8, n_evs)
need = rng.integers(8, 21, n_evs)
evs = pd.DataFrame({
    "Arrive": arrive.astype(float),
    "Depart": depart.astype(float),
    "Capacity_kWh": 40.0,
    "Charge_%": 100 - need * 2.5,
})
cols = list(evs.columns)

# ---------- Upload your own data ----------
file = st.sidebar.file_uploader("Upload EV data (CSV)", type="csv")
if file:
    evs = pd.read_csv(file)
    if not set(cols).issubset(evs.columns):
        st.error(f"CSV needs these columns: {', '.join(cols)}")
        st.stop()
    evs = evs[cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)

# Car names are automatic: Car 1, Car 2, ...
evs.insert(0, "EV", [f"Car {i+1}" for i in range(len(evs))])

# ---------- Edit cars ----------
st.subheader("Enter your cars")
# label, minimum, maximum, step
FIELDS = {
    "Arrive": ("Arrival time (hour)", 0.0, 23.5, 0.5),
    "Depart": ("Departure time (hour)", 0.5, 24.0, 0.5),
    "Capacity_kWh": ("Battery capacity (kWh)", 1.0, 200.0, 1.0),
    "Charge_%": ("Current charge (%)", 0.0, 100.0, 1.0),
}

# Keep edited values; reload only when the car count or CSV changes
source = file.file_id if file else n_evs
if st.session_state.get("source") != source:
    cars = evs.dropna().reset_index(drop=True)
    for col, (_, low, high, _) in FIELDS.items():
        cars[col] = cars[col].astype(float).clip(low, high)
    st.session_state.cars = cars
    st.session_state.source = source
cars = st.session_state.cars
if cars.empty:
    st.error("CSV mein koi valid car nahi hai.")
    st.stop()

def save(key, col, i):
    st.session_state.cars.at[i, col] = st.session_state[key]

i = st.selectbox("Select car", list(cars.index), format_func=lambda k: cars.at[k, "EV"])

for col, (label, low, high, step) in FIELDS.items():
    slide_key, type_key = f"slide_{col}", f"type_{col}"
    st.session_state[slide_key] = st.session_state[type_key] = float(cars.at[i, col])
    left, right = st.columns([3, 1])
    left.slider(label, low, high, step=step, key=slide_key,
                on_change=save, args=(slide_key, col, i))
    right.number_input("Or type", low, high, step=step, key=type_key,
                       on_change=save, args=(type_key, col, i))

st.caption("All cars")
st.dataframe(cars, hide_index=True)
evs = cars.copy()

evs = evs.dropna()
evs["Need_kWh"] = evs["Capacity_kWh"] * (100 - evs["Charge_%"]) / 100
bad = evs["Depart"] <= evs["Arrive"]
if bad.any():
    st.warning("Skip hui cars (Depart, Arrive ke baad hona chahiye): " + ", ".join(evs.loc[bad, "EV"]))
evs = evs[~bad & (evs["Need_kWh"] > 0)]
evs = evs[["EV", "Arrive", "Depart", "Need_kWh"]].reset_index(drop=True)
n_evs = len(evs)
if n_evs == 0:
    st.error("Kam se kam ek valid car daalo.")
    st.stop()

# ---------- Urgent EV button ----------
if "urgent" not in st.session_state:
    st.session_state.urgent = False
if st.sidebar.button("Add urgent EV"):
    st.session_state.urgent = True
if st.sidebar.button("Remove urgent EV"):
    st.session_state.urgent = False

if st.session_state.urgent:
    car = pd.DataFrame([{"EV": "URGENT", "Arrive": 12, "Depart": 15, "Need_kWh": 20}])
    evs = pd.concat([evs, car], ignore_index=True)
    n_evs = len(evs)

st.subheader("EV requests")
st.dataframe(evs, hide_index=True)

# ---------- FCFS ----------
def fcfs():
    power = np.zeros((n_evs, len(hours)))
    remaining = evs["Need_kWh"].astype(float).to_numpy().copy()
    queue = evs.sort_values("Arrive", kind="stable").index

    for t, hour in enumerate(hours):
        available = solar[t] + grid_limit
        busy = 0
        for i in queue:
            here = evs.Arrive[i] <= hour < evs.Depart[i]
            if here and remaining[i] > 0.001 and busy < chargers:
                p = min(P_MAX, remaining[i] / DT, available)
                power[i, t] = p
                remaining[i] -= p * DT
                available -= p
                busy += 1
    return power

# ---------- Priority MILP ----------
def milp():
    model = pulp.LpProblem("EV_charging", pulp.LpMinimize)
    slots = {i: [t for t, h in enumerate(hours) if evs.Arrive[i] <= h < evs.Depart[i]]
             for i in range(n_evs)}
    keys = [(i, t) for i in slots for t in slots[i]]

    p = pulp.LpVariable.dicts("power", keys, 0, P_MAX)
    on = pulp.LpVariable.dicts("on", keys, cat="Binary")
    grid = pulp.LpVariable.dicts("grid", range(len(hours)), 0, grid_limit)
    unmet = pulp.LpVariable.dicts("unmet", range(n_evs), 0)

    # Priority: higher when a lot of energy is needed in little time
    priority = [1 + evs.Need_kWh[i] / ((evs.Depart[i] - evs.Arrive[i]) * P_MAX)
                for i in range(n_evs)]

    model += (pulp.lpSum(100 * priority[i] * unmet[i] for i in range(n_evs))
              + pulp.lpSum(price[t] * DT * grid[t] for t in range(len(hours))))

    for i in range(n_evs):
        model += pulp.lpSum(p[i, t] * DT for t in slots[i]) + unmet[i] == float(evs.Need_kWh[i])
    for k in keys:
        model += p[k] <= P_MAX * on[k]
    for t in range(len(hours)):
        cars = [i for i in range(n_evs) if t in slots[i]]
        model += pulp.lpSum(on[i, t] for i in cars) <= chargers
        model += pulp.lpSum(p[i, t] for i in cars) <= float(solar[t]) + grid[t]

    model.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=20, gapRel=0.01))

    power = np.zeros((n_evs, len(hours)))
    for i, t in keys:
        power[i, t] = p[i, t].value() or 0
    return power

# ---------- Results ----------
def evaluate(power):
    load = power.sum(axis=0)
    grid = np.clip(load - solar, 0, None)
    delivered = load.sum() * DT
    solar_used = delivered - grid.sum() * DT
    full = (power.sum(axis=1) * DT >= evs["Need_kWh"] - 0.01).sum()
    deadline_met = int(full)  # All charging variables are restricted to arrival/departure windows.
    deadline_missed = int(n_evs - deadline_met)
    return {
        "Deadlines met": f"{deadline_met} of {n_evs}",
        "Deadlines missed": deadline_missed,
        "Energy delivered (kWh)": round(float(delivered), 1),
        "Grid energy (kWh)": round(float(grid.sum() * DT), 1),
        "Solar share (%)": round(float(100 * solar_used / delivered), 1) if delivered else 0,
        "Grid cost (₹)": round(float((grid * price).sum() * DT)),
        "CO₂ avoided (kg)": round(float(solar_used) * CO2_PER_KWH, 1),
        "EVs fully charged": f"{full} of {n_evs}",
    }

fcfs_power = fcfs()
milp_power = milp()
f, m = evaluate(fcfs_power), evaluate(milp_power)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cars fully charged (MILP)", m["EVs fully charged"], border=True)
c2.metric("Energy delivered (MILP)", f'{m["Energy delivered (kWh)"]} kWh', border=True)
c3.metric("Solar share (MILP)", f'{m["Solar share (%)"]}%', border=True)
c4.metric("CO₂ avoided (MILP)", f'{m["CO₂ avoided (kg)"]} kg', border=True)

st.subheader("FCFS vs Priority MILP")
st.table(pd.DataFrame({"FCFS": f, "MILP": m}).astype(str))

# Deadline status for each EV under both schedules.
st.subheader("Deadline completion by EV")
deadline_rows = []
for i in range(n_evs):
    required = float(evs["Need_kWh"].iloc[i])
    row = {
        "EV": str(evs["EV"].iloc[i]),
        "Arrival": float(evs["Arrive"].iloc[i]),
        "Departure deadline": float(evs["Depart"].iloc[i]),
        "Required (kWh)": round(required, 2),
    }
    for label, power in [("FCFS", fcfs_power), ("MILP", milp_power)]:
        delivered_ev = float(power[i].sum() * DT)
        complete = delivered_ev >= required - 0.01
        completion = "—"
        if complete:
            energy_before = 0.0
            for t, hour in enumerate(hours):
                slot_power = float(power[i, t])
                if slot_power > 1e-9 and energy_before + slot_power * DT >= required - 0.01:
                    completion = f"{hour + max(0.0, required - energy_before) / slot_power:.2f} h"
                    break
                energy_before += slot_power * DT
        row[f"{label} delivered (kWh)"] = round(delivered_ev, 2)
        row[f"{label} completion time"] = completion
        row[f"{label} deadline status"] = "Met" if complete else "Missed"
    deadline_rows.append(row)

st.dataframe(pd.DataFrame(deadline_rows), hide_index=True, use_container_width=True)
st.caption("Completion time is estimated within the half-hour charging slot. A deadline is met only when the EV receives its full required energy before departure.")

st.subheader("Solar vs charging load")
fig = go.Figure()
fig.add_scatter(x=hours, y=solar, name="Solar available", fill="tozeroy")
fig.add_scatter(x=hours, y=fcfs_power.sum(axis=0), name="FCFS load")
fig.add_scatter(x=hours, y=milp_power.sum(axis=0), name="MILP load")
fig.update_layout(xaxis_title="Hour of day", yaxis_title="kW")
st.plotly_chart(fig)

st.subheader("Charging timeline")
st.caption("A coloured bar means the car is charging. Blue = FCFS, orange = MILP.")
fig = go.Figure()
for name, power, colour in [("FCFS", fcfs_power, "#1f77b4"), ("MILP", milp_power, "#ff7f0e")]:
    car_row, slot = np.nonzero(power > 0.01)
    fig.add_bar(name=name, orientation="h", marker_color=colour,
                y=evs["EV"].to_numpy()[car_row], x=np.full(len(slot), DT), base=hours[slot],
                customdata=np.column_stack([hours[slot], power[car_row, slot]]),
                hovertemplate="%{y}<br>Hour %{customdata[0]}<br>%{customdata[1]:.1f} kW")
fig.update_layout(barmode="group", template="plotly_white", height=150 + 50 * n_evs,
                  xaxis=dict(title="Hour of day", range=[evs["Arrive"].min(), evs["Depart"].max()], dtick=1),
                  yaxis=dict(categoryorder="array", categoryarray=list(evs["EV"]), autorange="reversed"))
st.plotly_chart(fig, theme=None)

if st.session_state.urgent:
    st.subheader("Urgent EV result")
    for name, power in [("FCFS", fcfs_power), ("MILP", milp_power)]:
        got = power[-1].sum() * DT
        st.write(f"{name}: {got:.1f} of 20 kWh delivered before 3 pm")

# ---------- Download Simulation Report ----------

report = io.BytesIO()

with pd.ExcelWriter(report, engine="openpyxl") as writer:
    # EV details
    cars.to_excel(writer, sheet_name="EV Details", index=False)

    # Simulation results
    pd.DataFrame({
        "FCFS": f,
        "Priority MILP": m
    }).to_excel(writer, sheet_name="Comparison")

    # Charging power allocation
    pd.DataFrame(
        milp_power,
        index=evs["EV"],
        columns=hours
    ).to_excel(writer, sheet_name="MILP Schedule")

st.download_button(
    label="📥 Download Simulation Report",
    data=report.getvalue(),
    file_name="EV_Charging_Report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)


# ---------- PDF REPORT GENERATION ----------

def generate_pdf_report():

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()
    story = []

    # Project heading
    story.append(Paragraph(
        "ADAPTIVE EV CHARGING AND POWER ALLOCATION SYSTEM",
        styles["Title"]
    ))

    story.append(Paragraph(
        "Simulation Performance Report | SDG 7: Clean Energy",
        styles["Normal"]
    ))

    story.append(Spacer(1, 20))

    # Simulation settings
    story.append(Paragraph("1. Simulation Configuration", styles["Heading2"]))

    settings = [
        ["Parameter", "Value"],
        ["Number of EVs", str(n_evs)],
        ["Number of Chargers", str(chargers)],
        ["Solar Panel Size", f"{solar_peak} kW"],
        ["Grid Limit", f"{grid_limit} kW"],
        ["Weather", weather]
    ]

    table = Table(settings, colWidths=[220, 220])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.whitesmoke, colors.white])
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    # FCFS vs MILP results
    story.append(Paragraph("2. Performance Comparison", styles["Heading2"]))

    comparison = [["Metric", "FCFS", "Priority MILP"]]

    for key in f:
        comparison.append([
            key,
            str(f[key]),
            str(m[key])
        ])

    table = Table(comparison, colWidths=[190, 125, 125])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.whitesmoke, colors.white])
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    # EV-wise charging details
    story.append(Paragraph("3. EV-wise Energy Delivery", styles["Heading2"]))

    ev_table = [[
        "EV",
        "Required (kWh)",
        "FCFS (kWh)",
        "MILP (kWh)"
    ]]

    fcfs_delivered = fcfs_power.sum(axis=1) * DT
    milp_delivered = milp_power.sum(axis=1) * DT

    for i in range(n_evs):
        ev_table.append([
            str(evs["EV"].iloc[i]),
            round(float(evs["Need_kWh"].iloc[i]), 2),
            round(float(fcfs_delivered[i]), 2),
            round(float(milp_delivered[i]), 2)
        ])

    table = Table(ev_table, colWidths=[100, 115, 115, 115])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (1, 1), (-1, -1), "CENTER")
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    # Generate actual simulation graph
    story.append(Paragraph("4. Solar Generation vs Charging Load", styles["Heading2"]))

    chart_buffer = io.BytesIO()

    plt.figure(figsize=(8, 4))
    plt.plot(hours, solar, label="Solar Available")
    plt.plot(hours, fcfs_power.sum(axis=0), label="FCFS Load")
    plt.plot(hours, milp_power.sum(axis=0), label="MILP Load")

    plt.xlabel("Hour of Day")
    plt.ylabel("Power (kW)")
    plt.title("Solar vs Charging Load")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(chart_buffer, format="png", dpi=150)
    plt.close()

    chart_buffer.seek(0)

    story.append(Image(
        chart_buffer,
        width=450,
        height=225
    ))

    story.append(Spacer(1, 15))

    # Footer
    story.append(Paragraph(
        "Generated by Adaptive EV Charging and Power Allocation System.",
        styles["Italic"]
    ))

    doc.build(story)

    buffer.seek(0)
    return buffer.getvalue()


# ---------- PDF DOWNLOAD BUTTON ----------

pdf_data = generate_pdf_report()

st.download_button(
    label="📄 Download PDF Simulation Report",
    data=pdf_data,
    file_name="EV_Charging_Simulation_Report.pdf",
    mime="application/pdf",
    key="pdf_report_download"
)
