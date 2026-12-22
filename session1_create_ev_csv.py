import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

n = 50
cities = ["Chennai", "Coimbatore", "Madurai", "Salem", "Tiruchirappalli", "Vellore"]
stations = [f"STN-{c[:3].upper()}-{i:02d}" for c in cities for i in range(1, 4)]
vehicles = ["Tata Nexon EV", "MG ZS EV", "Ola S1 Pro", "Ather 450X", "Hyundai Kona EV", "Mahindra XUV400"]
chargers = ["DC Fast (50kW)", "AC Type-2 (7.4kW)", "DC Ultra-Fast (120kW)", "AC Slow (3.3kW)"]
payments = ["UPI", "Credit Card", "RFID Card", "EV App Wallet"]

base_time = datetime(2026, 12, 1, 6, 0)
rows = []
for i in range(1, n + 1):
    city = np.random.choice(cities)
    station = f"STN-{city[:3].upper()}-{np.random.randint(1, 4):02d}"
    vehicle = np.random.choice(vehicles)
    charger = np.random.choice(chargers, p=[0.35, 0.30, 0.15, 0.20])
    start = base_time + timedelta(hours=int(np.random.randint(0, 480)), minutes=int(np.random.choice([0, 15, 30, 45])))
    if "DC Ultra" in charger:
        dur = int(np.random.randint(15, 45))
        energy = round(np.random.uniform(20.0, 55.0), 2)
        rate = 22.0
    elif "DC Fast" in charger:
        dur = int(np.random.randint(25, 70))
        energy = round(np.random.uniform(12.0, 40.0), 2)
        rate = 18.0
    elif "Type-2" in charger:
        dur = int(np.random.randint(60, 210))
        energy = round(np.random.uniform(6.0, 22.0), 2)
        rate = 12.0
    else:
        dur = int(np.random.randint(90, 300))
        energy = round(np.random.uniform(2.5, 10.0), 2)
        rate = 9.0
    cost = round(energy * rate, 2)
    rows.append({
        "Session_ID": f"EVS-{i:04d}",
        "Station_ID": station,
        "City": city,
        "Vehicle_Model": vehicle,
        "Charger_Type": charger,
        "Start_Time": start.strftime("%Y-%m-%d %H:%M"),
        "Duration_Mins": dur,
        "Energy_kWh": energy,
        "Tariff_INR_per_kWh": rate,
        "Total_Cost_INR": cost,
        "Payment_Mode": np.random.choice(payments),
        "User_Rating": round(np.random.uniform(3.5, 5.0), 1),
    })

df = pd.DataFrame(rows)
df.to_csv("EV_Charging_Sessions.csv", index=False)
print(f"Created EV_Charging_Sessions.csv with {len(df)} rows and {len(df.columns)} columns.")
print(df.head(5).to_string(index=False))
