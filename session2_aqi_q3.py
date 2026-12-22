import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(2026)

# 1. Create Air_Quality_Index.csv (Set 2) with realistic Indian CPCB AQI categories
cities = ["Chennai", "Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Kolkata", "Pune", "Coimbatore"]
categories_order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

rows = []
for i in range(1, 121):
    city = np.random.choice(cities)
    aqi = int(np.clip(np.random.gamma(shape=2.6, scale=65), 18, 480))
    if aqi <= 50:
        cat = "Good"
    elif aqi <= 100:
        cat = "Satisfactory"
    elif aqi <= 200:
        cat = "Moderate"
    elif aqi <= 300:
        cat = "Poor"
    elif aqi <= 400:
        cat = "Very Poor"
    else:
        cat = "Severe"
    pm25 = round(aqi * np.random.uniform(0.35, 0.55), 1)
    pm10 = round(aqi * np.random.uniform(0.65, 0.95), 1)
    rows.append({
        "Record_ID": f"AQI-{i:04d}",
        "City": city,
        "Date": f"2026-12-{(i % 28) + 1:02d}",
        "PM2_5": pm25,
        "PM10": pm10,
        "AQI_Value": aqi,
        "AQI_Category": cat,
    })

df = pd.DataFrame(rows)
df.to_csv("Air_Quality_Index.csv", index=False)

# 2. Set 2 Q3: Make AQI_Category an ordered Categorical and draw count bar chart with 'Reds' palette
df = pd.read_csv("Air_Quality_Index.csv")
df["AQI_Category"] = pd.Categorical(
    df["AQI_Category"],
    categories=categories_order,
    ordered=True
)

counts = df["AQI_Category"].value_counts().reindex(categories_order)
print("Ordered AQI_Category dtype:", df["AQI_Category"].dtype)
print("\nCategory Counts:")
print(counts)

sns.set_theme(style="whitegrid", font_scale=1.05)
fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
sns.countplot(
    data=df,
    x="AQI_Category",
    hue="AQI_Category",
    order=categories_order,
    palette="Reds",
    legend=False,
    edgecolor="#333333",
    linewidth=0.8,
    ax=ax
)

for p in ax.patches:
    h = int(p.get_height())
    ax.annotate(
        f"{h}",
        (p.get_x() + p.get_width() / 2.0, h),
        ha="center", va="bottom",
        fontsize=10, fontweight="bold", xytext=(0, 4), textcoords="offset points"
    )

ax.set_title("Distribution of Air Quality Index (AQI) Categories (Ordered)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("AQI Category (Ordered: Good → Severe)", fontsize=11)
ax.set_ylabel("Number of Observations (Count)", fontsize=11)
ax.set_ylim(0, counts.max() + 6)
sns.despine()
plt.tight_layout()
plt.savefig("aqi_count_bar_chart.png", dpi=300)
plt.close()
print("Saved aqi_count_bar_chart.png successfully.")
