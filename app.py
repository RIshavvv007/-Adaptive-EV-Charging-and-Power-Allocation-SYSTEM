import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pulp
import streamlit as st

st.set_page_config(page_title="EV Charging", page_icon="⚡", layout="wide")
st.title("⚡ Adaptive EV Charging and Power Allocation")
st.caption("SDG 7: Clean Energy | Simulation with sample data")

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
evs = pd.DataFrame({
    "EV": [f"EV{i+1}" for i in range(n_evs)],
    "Arrive": arrive,
    "Depart": arrive + rng.integers(3, 8, n_evs),
    "Need_kWh": rng.integers(8, 21, n_evs),
})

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
    return {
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
c4.metric("🌱 CO₂ avoided (MILP)", f'{m["CO₂ avoided (kg)"]} kg', border=True)

st.subheader("FCFS vs Priority MILP")
st.table(pd.DataFrame({"FCFS": f, "MILP": m}).astype(str))

st.subheader("Solar vs charging load")
fig = go.Figure()
fig.add_scatter(x=hours, y=solar, name="Solar available", fill="tozeroy")
fig.add_scatter(x=hours, y=fcfs_power.sum(axis=0), name="FCFS load")
fig.add_scatter(x=hours, y=milp_power.sum(axis=0), name="MILP load")
fig.update_layout(xaxis_title="Hour of day", yaxis_title="kW")
st.plotly_chart(fig)

st.subheader("Charging timeline")
for name, power in [("FCFS", fcfs_power), ("Priority MILP", milp_power)]:
    st.plotly_chart(px.imshow(power, x=hours, y=evs["EV"], aspect="auto",
                              labels={"x": "Hour of day", "y": "Car", "color": "kW"},
                              title=name))

if st.session_state.urgent:
    st.subheader("Urgent EV result")
    for name, power in [("FCFS", fcfs_power), ("MILP", milp_power)]:
        got = power[-1].sum() * DT
        st.write(f"{name}: {got:.1f} of 20 kWh delivered before 3 pm")