"""
DSA0606 - Data Handling and Visualization
Assignment 1 - CO1 (Python): Redesigning the Monthly Market Bulletin
Student: N. Jashwanth Royal | Register No.: 192424256 | Slot: C
"""

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import TwoSlopeNorm, to_rgb
import seaborn as sns
from colorspacious import cspace_convert

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reusable Bulletin Style & Palette Function (Task 11)
# ---------------------------------------------------------------------------
BULLETIN_STYLE = {
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "grid.color": "#E0E0E0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}

def get_bulletin_palette(family: str):
    """Return validated colour palettes for the Agricultural Market Bulletin."""
    palettes = {
        "qualitative": {
            "Vegetables": "#0072B2",  # Blue (Okabe-Ito)
            "Fruits":     "#E69F00",  # Orange
            "Pulses":     "#009E73",  # Bluish green
            "Cereals":    "#D55E00",  # Vermilion
            "Spices":     "#CC79A7",  # Reddish purple
            "Flowers":    "#56B4E9",  # Sky blue
        },
        "sequential": "viridis",
        "diverging":  "RdBu_r",
        "accent": {
            "highlight": "#D55E00",
            "highlight_bw_safe": "#8B2500",
            "context":   "#BBBBBB",
            "text":      "#333333",
            "bg":        "#FFFFFF",
        },
    }
    return palettes[family]

# ---------------------------------------------------------------------------
# Reference Formulae Helpers
# ---------------------------------------------------------------------------
def hex_to_rgb255(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def relative_luminance(hex_color: str) -> float:
    r, g, b = hex_to_rgb255(hex_color)
    def lin(c255):
        c = c255 / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)

def contrast_ratio(hex1: str, hex2: str) -> float:
    l1, l2 = relative_luminance(hex1), relative_luminance(hex2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)

def grayscale_y(hex_color: str) -> float:
    r, g, b = hex_to_rgb255(hex_color)
    return 0.299 * r + 0.587 * g + 0.114 * b

def simulate_cvd_hex(hex_color: str, cvd_type="deuteranomaly", severity=100) -> str:
    rgb = np.array(to_rgb(hex_color))
    sim = cspace_convert(rgb, {"name": "sRGB1+CVD", "cvd_type": cvd_type, "severity": severity}, "sRGB1")
    sim = np.clip(sim, 0, 1)
    return "#{:02X}{:02X}{:02X}".format(int(round(sim[0]*255)), int(round(sim[1]*255)), int(round(sim[2]*255)))

# ---------------------------------------------------------------------------
# Datasets (Tables 3 to 11)
# ---------------------------------------------------------------------------
df_markets = pd.DataFrame([
    ("M1",  "Vegetables", 52000,  1850, "B"),
    ("M2",  "Fruits",     18500,  3400, "A"),
    ("M3",  "Cereals",     7400,  2300, "A"),
    ("M4",  "Pulses",      2600,  6800, "B"),
    ("M5",  "Spices",       950, 12500, "A"),
    ("M6",  "Flowers",      410,  9600, "C"),
    ("M7",  "Vegetables",   120,  2100, "C"),
    ("M8",  "Spices",        45, 15800, "B"),
    ("M9",  "Fruits",      3200,  4100, "B"),
    ("M10", "Cereals",        0,  2250, "C"),
], columns=["Market", "Crop_group", "Arrivals", "Modal_price", "Grade"])

df_tomato = pd.DataFrame({
    "Market": [f"K{i}" for i in range(1, 9)],
    "Price_2024": [22, 35, 18, 41, 27, 15, 30, 24],
    "Price_2025": [28, 31, 26, 44, 25, 21, 39, 24],
})
df_tomato["Pct_Change"] = (df_tomato["Price_2025"] - df_tomato["Price_2024"]) / df_tomato["Price_2024"] * 100.0

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
onion_prices = [34, 30, 26, 22, 21, 24, 29, 38, 52, 68, 61, 45]
rainfall_mm  = [25, 10, 15, 40, 60, 50, 70, 110, 120, 280, 350, 140]
wind_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
wind_pct  = [8, 22, 18, 9, 6, 12, 15, 10]

df_districts = pd.DataFrame([
    ("Chennai", 12.4), ("Coimbatore", -6.8), ("Madurai", 3.1), ("Salem", -18.0),
    ("Tiruchirappalli", 7.5), ("Tirunelveli", -2.2), ("Vellore", 25.0),
    ("Erode", -11.6), ("Thanjavur", 0.4), ("Dindigul", 16.9),
], columns=["District", "Change_pct"])

# ---------------------------------------------------------------------------
# Generate Charts for Tasks 2 - 11
# ---------------------------------------------------------------------------
with plt.rc_context(BULLETIN_STYLE):
    okabe = get_bulletin_palette("qualitative")
    grade_markers = {"A": "o", "B": "s", "C": "^"}

    # TASK 2 & 3: Five-variable chart with area-proportional bubbles, guides & formatters
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    df_nz = df_markets[df_markets["Arrivals"] > 0].copy()
    max_arr = df_markets["Arrivals"].max()
    # Scale marker area (s in pt^2) strictly proportional to Arrivals
    max_s = 1200.0
    for grade, marker in grade_markers.items():
        sub = df_nz[df_nz["Grade"] == grade]
        ax.scatter(
            sub["Modal_price"],
            sub["Arrivals"],
            s=max_s * (sub["Arrivals"] / max_arr),
            c=[okabe[c] for c in sub["Crop_group"]],
            marker=marker,
            alpha=0.88,
            edgecolors="#222222",
            linewidths=0.9,
            label=f"Grade {grade}",
        )
    # Show M10 (Arrivals=0) explicitly at bottom margin with annotation
    m10 = df_markets[df_markets["Market"] == "M10"].iloc[0]
    ax.scatter(m10["Modal_price"], 15, s=65, c=okabe[m10["Crop_group"]], marker="^",
               edgecolors="#222222", linewidths=1.0, zorder=5)
    for _, r in df_markets.iterrows():
        y_pos = r["Arrivals"] if r["Arrivals"] > 0 else 15
        lbl = f"{r['Market']} (0t)" if r["Arrivals"] == 0 else r["Market"]
        ax.annotate(lbl, (r["Modal_price"], y_pos), xytext=(7, 5), textcoords="offset points",
                    fontsize=8.5, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlim(0, 16500)
    ax.set_xticks([0, 4000, 8000, 12000, 16000])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"Rs.{int(x):,}"))
    ax.set_ylim(10, 120000)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{int(y):,} t"))
    ax.set_xlabel("Modal Price (Rs per quintal)")
    ax.set_ylabel("Arrivals (tonnes, log scale; M10 = 0 annotated)")
    ax.set_title("Tasks 2 & 3: Five-Variable Market Overview (Price, Arrivals, Crop Group, Grade, Market)")
    ax.grid(True, which="major")
    # Crop colour legend + Grade shape legend
    crop_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col,
                               markeredgecolor="#222", markersize=8, label=grp)
                    for grp, col in okabe.items()]
    grade_handles = [plt.Line2D([0], [0], marker=m, color="w", markerfacecolor="#666666",
                                markeredgecolor="#222", markersize=8, label=f"Grade {g}")
                     for g, m in grade_markers.items()]
    leg1 = ax.legend(handles=crop_handles, title="Crop Group (Colour)", loc="upper right", frameon=True, fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=grade_handles, title="Quality Grade (Shape)", loc="lower left", frameon=True, fontsize=8)
    fig.savefig(os.path.join(OUT_DIR, "fig_task2_3_five_vars.png"))
    plt.close(fig)

    # TASK 4A: Tomato 2025 vs 2024 with equal aspect ratio & y = x
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([10, 50], [10, 50], linestyle="--", color="#666666", linewidth=1.2, label="No change (y = x)")
    colors_t = ["#D55E00" if y > x else ("#0072B2" if y < x else "#555555")
                for x, y in zip(df_tomato["Price_2024"], df_tomato["Price_2025"])]
    ax.scatter(df_tomato["Price_2024"], df_tomato["Price_2025"], c=colors_t, s=80, edgecolors="#222222", zorder=4)
    for _, r in df_tomato.iterrows():
        ax.annotate(f"{r['Market']} ({r['Pct_Change']:+.1f}%)",
                    (r["Price_2024"], r["Price_2025"]), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    ax.set_xlim(10, 50)
    ax.set_ylim(10, 50)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("2024 Modal Price of Tomato (Rs/kg)")
    ax.set_ylabel("2025 Modal Price of Tomato (Rs/kg)")
    ax.set_title("Task 4A: Tomato Modal Price (2025 vs 2024, Equal Scale)")
    ax.grid(True)
    ax.legend(loc="upper left")
    fig.savefig(os.path.join(OUT_DIR, "fig_task4_tomato_equal.png"))
    plt.close(fig)

    # TASK 4B: Onion price aspect ratio comparison (12x4 cm vs 12x12 cm)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    x_idx = np.arange(len(months))
    for ax, ttl, aspect in [(ax1, "Wide Aspect (12 cm × 4 cm, Banked ≈ 44°)", 1.0/3.0),
                            (ax2, "Square Aspect (12 cm × 12 cm, Steep ≈ 71°)", 1.0)]:
        ax.plot(x_idx, onion_prices, marker="o", color="#0072B2", linewidth=2.0)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(months, rotation=45, fontsize=8)
        ax.set_ylim(20, 80)
        ax.set_ylabel("Onion Modal Price (Rs/kg)")
        ax.set_title(ttl, fontsize=10)
        ax.grid(True)
        ax.set_box_aspect(aspect)
    fig.suptitle("Task 4B: Effect of Aspect Ratio on Perceived Price Slope (Onion 2025)", fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "fig_task4_onion_aspect.png"))
    plt.close(fig)

    # TASK 5: Log10 vs Linear Arrivals Axis
    fig, (ax_lin, ax_log) = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=False)
    df_sorted = df_nz.sort_values("Arrivals")
    y_pos = np.arange(len(df_sorted))
    ax_lin.hlines(y_pos, 0, df_sorted["Arrivals"], color="#BBBBBB", linewidth=1.8)
    ax_lin.scatter(df_sorted["Arrivals"], y_pos, color="#D55E00", s=55, zorder=3)
    ax_lin.set_yticks(y_pos)
    ax_lin.set_yticklabels(df_sorted["Market"])
    ax_lin.set_xlim(0, 55000)
    ax_lin.set_xlabel("Arrivals (tonnes) — Linear Scale (6 markets crowded in first 1 cm)")
    ax_lin.set_title("Task 5: Linear Axis vs Logarithmic Axis for Market Arrivals (M10 = 0 t reported separately)")
    ax_lin.grid(True, axis="x")

    ax_log.hlines(y_pos, 10, df_sorted["Arrivals"], color="#BBBBBB", linewidth=1.8)
    ax_log.scatter(df_sorted["Arrivals"], y_pos, color="#0072B2", s=55, zorder=3)
    ax_log.set_xscale("log")
    ax_log.set_xlim(10, 100000)
    ax_log.xaxis.set_major_locator(ticker.LogLocator(base=10.0))
    ax_log.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax_log.set_yticks(y_pos)
    ax_log.set_yticklabels(df_sorted["Market"])
    ax_log.set_xlabel("Arrivals (tonnes) — Log10 Scale (Equal spacing = 10× ratio; Note: M10 = 0 tonnes omitted from log scale)")
    ax_log.grid(True, axis="x", which="major")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task5_log_axis.png"))
    plt.close(fig)

    # TASK 6: Polar Rainfall Bar Chart + Wind Rose + Cartesian Comparison
    fig = plt.figure(figsize=(12.5, 4.5))
    ax_p1 = fig.add_subplot(1, 3, 1, projection="polar")
    ax_p1.set_theta_zero_location("N")
    ax_p1.set_theta_direction(-1)
    theta_m = np.deg2rad([(m - 0.5) * 30 for m in range(1, 13)])
    width_m = np.deg2rad(26)
    ax_p1.bar(theta_m, rainfall_mm, width=width_m, color="#3182BD", edgecolor="#222222", alpha=0.85)
    ax_p1.set_xticks(theta_m)
    ax_p1.set_xticklabels(months, fontsize=8)
    ax_p1.set_title("Task 6A: Monthly Rainfall (mm)\nPolar Radial Bar Chart", pad=14, fontsize=10)

    ax_p2 = fig.add_subplot(1, 3, 2, projection="polar")
    ax_p2.set_theta_zero_location("N")
    ax_p2.set_theta_direction(-1)
    theta_w = np.deg2rad(np.arange(0, 360, 45))
    ax_p2.bar(theta_w, wind_pct, width=np.deg2rad(38), color="#009E73", edgecolor="#222222", alpha=0.85)
    ax_p2.set_xticks(theta_w)
    ax_p2.set_xticklabels(wind_dirs, fontsize=9, fontweight="bold")
    ax_p2.set_title("Task 6B: Wind Rose (% Days)\nPrevailing: NE (22%)", pad=14, fontsize=10)

    ax_c = fig.add_subplot(1, 3, 3)
    ax_c.bar(months, rainfall_mm, color="#3182BD", edgecolor="#222222", alpha=0.85)
    ax_c.set_ylabel("Rainfall (mm)")
    ax_c.set_xticklabels(months, rotation=45, fontsize=8)
    ax_c.set_title("Cartesian Comparison:\nEasier Bar Heights, Breaks Dec→Jan", fontsize=10)
    ax_c.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task6_polar_wind.png"))
    plt.close(fig)

    # TASK 7: Qualitative Palette Comparison (Original vs Deuteranopia vs Revised Okabe-Ito)
    orig_pal = {"Vegetables": "#E41A1C", "Fruits": "#4DAF4A", "Pulses": "#377EB8",
                "Cereals": "#FF7F00", "Spices": "#984EA3", "Flowers": "#FFFF33"}
    deut_pal = {"Vegetables": "#938208", "Fruits": "#A69852", "Pulses": "#5274B7",
                "Cereals": "#C4AE00", "Spices": "#586EA1", "Flowers": "#FFFA47"}
    groups = list(orig_pal.keys())
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 4.2))
    for ax, title, pal in [
        (axes[0], "Original Proposed Palette (Normal Vision)", orig_pal),
        (axes[1], "Original Palette under Deuteranopia (Vegetables/Fruits/Cereals & Pulses/Spices Confused)", deut_pal),
        (axes[2], "Revised Okabe-Ito Palette (CVD-Safe + Distinct Shapes Added)", okabe),
    ]:
        for i, g in enumerate(groups):
            ax.barh(0, 1, left=i, color=pal[g], edgecolor="#222222")
            txt_col = "#000000" if relative_luminance(pal[g]) > 0.35 else "#FFFFFF"
            ax.text(i + 0.5, 0, f"{g}\n{pal[g]}", ha="center", va="center", fontsize=8, fontweight="bold", color=txt_col)
        ax.set_xlim(0, len(groups))
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_title(title, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task7_qualitative_palettes.png"))
    plt.close(fig)

    # TASK 8: Diverging Price Change (RdBu_r + TwoSlopeNorm) & Sequential Arrivals (viridis on log10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    df_d = df_districts.sort_values("Change_pct")
    norm_div = TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)
    cmap_div = plt.get_cmap("RdBu_r")
    bar_cols = [cmap_div(norm_div(v)) for v in df_d["Change_pct"]]
    ax1.barh(df_d["District"], df_d["Change_pct"], color=bar_cols, edgecolor="#333333")
    ax1.axvline(0, color="#222222", linewidth=1.2)
    ax1.set_xlim(-25, 25)
    for i, v in enumerate(df_d["Change_pct"]):
        ax1.text(v + (0.8 if v >= 0 else -0.8), i, f"{v:+.1f}%", va="center",
                 ha="left" if v >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Modal Price Change 2024 → 2025 (%)")
    ax1.set_title("Task 8A: Diverging Scale (RdBu_r, TwoSlopeNorm -25..0..+25)")
    ax1.grid(True, axis="x")

    df_s2 = df_nz.sort_values("Arrivals")
    log_vals = np.log10(df_s2["Arrivals"])
    norm_seq = plt.Normalize(vmin=np.log10(45), vmax=np.log10(52000))
    cmap_seq = plt.get_cmap("viridis")
    seq_cols = [cmap_seq(norm_seq(lv)) for lv in log_vals]
    ax2.barh(df_s2["Market"], log_vals, color=seq_cols, edgecolor="#333333")
    ax2.set_xlabel("log10(Arrivals in tonnes)")
    ax2.set_title("Task 8B: Sequential Scale (viridis on log10 Arrivals)")
    ax2.grid(True, axis="x")
    sm = plt.cm.ScalarMappable(cmap=cmap_seq, norm=norm_seq)
    fig.colorbar(sm, ax=ax2, label="log10(Arrivals)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task8_diverging_sequential.png"))
    plt.close(fig)

    # TASK 9: Highlighting M5 (Original vs B&W Print-Safe)
    df_p = df_markets.sort_values("Modal_price")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    cols_orig = ["#D55E00" if m == "M5" else "#BBBBBB" for m in df_p["Market"]]
    ax1.barh(df_p["Market"], df_p["Modal_price"], color=cols_orig, edgecolor="#555555", linewidth=0.5)
    for i, (_, r) in enumerate(df_p.iterrows()):
        if r["Market"] == "M5":
            ax1.text(r["Modal_price"] + 300, i, "M5 (Spices): Rs.12,500", va="center",
                     fontsize=9, fontweight="bold", color="#D55E00")
    ax1.set_xlim(0, 19500)
    ax1.set_xlabel("Modal Price (Rs/quintal)")
    ax1.set_title("Task 9A: Colour Highlight (M5 = #D55E00, Context = #BBBBBB)")
    ax1.grid(True, axis="x")

    # Grayscale simulation of B&W-safe revision (darker highlight #8B2500 + hatching/thick border)
    cols_bw = ["#3E3E3E" if m == "M5" else "#CCCCCC" for m in df_p["Market"]]
    bars = ax2.barh(df_p["Market"], df_p["Modal_price"], color=cols_bw, edgecolor="#222222", linewidth=0.6)
    for b, m in zip(bars, df_p["Market"]):
        if m == "M5":
            b.set_linewidth(2.0)
            b.set_hatch("//")
    for i, (_, r) in enumerate(df_p.iterrows()):
        if r["Market"] == "M5":
            ax2.text(r["Modal_price"] + 300, i, "★ M5 (Focus): Rs.12,500", va="center",
                     fontsize=9, fontweight="bold", color="#111111")
    ax2.set_xlim(0, 19500)
    ax2.set_xlabel("Modal Price (Rs/quintal)")
    ax2.set_title("Task 9B: B&W Print-Safe Simulation (#8B2500→Y=68 + Hatch + Bold Label)")
    ax2.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task9_highlight.png"))
    plt.close(fig)

    # TASK 10: Palette Luminance & CVD Simulation (colorspacious deuteranomaly)
    pals = {
        "P1 (viridis)": ["#440154", "#3B528B", "#21908C", "#5DC863", "#FDE725"],
        "P2 (rainbow)": ["#FF0000", "#FFFF00", "#00FF00", "#00FFFF", "#0000FF"],
        "P3 (Blues)":   ["#EFF3FF", "#BDD7E7", "#6BAED6", "#3182BD", "#08519C"],
    }
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 4.8))
    for row_i, (pname, hexes) in enumerate(pals.items()):
        sim_hexes = [simulate_cvd_hex(h, "deuteranomaly", 100) for h in hexes]
        for col_i, (sub_title, arr) in enumerate([(f"{pname} — Normal", hexes),
                                                  (f"{pname} — Deuteranomaly (colorspacious)", sim_hexes)]):
            ax = axes[row_i, col_i]
            for j, h in enumerate(arr):
                ax.barh(0, 1, left=j, color=h, edgecolor="#222222")
                y_val = grayscale_y(h)
                tc = "#000000" if relative_luminance(h) > 0.35 else "#FFFFFF"
                ax.text(j + 0.5, 0, f"{h}\nY={y_val:.0f}", ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold")
            ax.set_xlim(0, 5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(sub_title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task10_cvd_simulation.png"))
    plt.close(fig)

    # TASK 11: Redesigned Mobile-Ready (9 cm wide) Grayscale-Safe Sorted Dot Plot for 30 Districts
    np.random.seed(7)
    dist_30 = [
        "Vellore", "Dindigul", "Chennai", "Tiruchirappalli", "Madurai", "Thanjavur",
        "Tirunelveli", "Coimbatore", "Erode", "Salem", "Namakkal", "Karur",
        "Cuddalore", "Villupuram", "Kancheepuram", "Tiruvallur", "Krishnagiri", "Dharmapuri",
        "Theni", "Virudhunagar", "Sivaganga", "Ramanathapuram", "Thoothukudi", "Kanniyakumari",
        "Nilgiris", "Tiruppur", "Pudukkottai", "Nagapattinam", "Tiruvarur", "Ariyalur"
    ]
    vals_30 = [25.0, 16.9, 12.4, 7.5, 3.1, 0.4, -2.2, -6.8, -11.6, -18.0] + list(np.round(np.random.uniform(-20, 22, 20), 1))
    df30 = pd.DataFrame({"District": dist_30, "Change": vals_30}).sort_values("Change")

    # 9 cm = 3.543 inches wide; tall mobile scroll-friendly dot plot
    fig, ax = plt.subplots(figsize=(3.55, 7.5))
    ax.axvline(0, color="#222222", linewidth=1.0)
    for idx, (_, r) in enumerate(df30.iterrows()):
        v = r["Change"]
        is_ext = abs(v) >= 15.0
        col = "#111111" if is_ext else "#777777"
        mk = "D" if v >= 0 else "o"
        ax.plot([0, v], [idx, idx], color="#BBBBBB", linewidth=0.9)
        ax.scatter(v, idx, color=col, marker=mk, s=28 if is_ext else 18, zorder=4)
    ax.set_yticks(range(len(df30)))
    ax.set_yticklabels(df30["District"], fontsize=6.5)
    ax.set_xlim(-25, 28)
    ax.set_xlabel("Price Change (%) [◆ Rise, ● Fall]", fontsize=7.5)
    ax.set_title("Task 11: Mobile (9 cm) & B&W-Safe\n30-District Sorted Dot Plot", fontsize=8.5)
    ax.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_task11_mobile_bw_30districts.png"))
    plt.close(fig)

print("All DSA06 Assignment 1 charts generated successfully in:", OUT_DIR)
