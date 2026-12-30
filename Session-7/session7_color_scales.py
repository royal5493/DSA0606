import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patches as mpatches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Color Science Helpers (WCAG 2.1 + ITU-R BT.601 Grayscale)
# ---------------------------------------------------------------------------
def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def relative_luminance(h):
    r, g, b = [c / 255.0 for c in hex_to_rgb(h)]
    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)

def contrast_ratio(h1, h2):
    l1, l2 = relative_luminance(h1), relative_luminance(h2)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)

def grayscale_y(h):
    r, g, b = hex_to_rgb(h)
    return 0.299 * r + 0.587 * g + 0.114 * b

def to_grayscale_hex(h):
    y = int(round(grayscale_y(h)))
    return f"#{y:02X}{y:02X}{y:02X}"

# ---------------------------------------------------------------------------
# TASK 7: Color to Distinguish (Table 8)
# ---------------------------------------------------------------------------
table8 = [
    ("Vegetables", "#E41A1C", "#938208"),
    ("Fruits",     "#4DAF4A", "#A69852"),
    ("Pulses",     "#377EB8", "#5274B7"),
    ("Cereals",    "#FF7F00", "#C4AE00"),
    ("Spices",     "#984EA3", "#586EA1"),
    ("Flowers",    "#FFFF33", "#FFFA47"),
]

t7_rows = []
for name, norm_hex, deut_hex in table8:
    l_norm = relative_luminance(norm_hex)
    cr_white = contrast_ratio(norm_hex, "#FFFFFF")
    l_deut = relative_luminance(deut_hex)
    cr_deut_white = contrast_ratio(deut_hex, "#FFFFFF")
    flag = "FAIL (< 3:1)" if cr_white < 3.0 else "PASS (>= 3:1)"
    t7_rows.append({
        "Group": name,
        "Normal_Hex": norm_hex,
        "L_Normal": l_norm,
        "CR_White": cr_white,
        "Status": flag,
        "Deut_Hex": deut_hex,
        "L_Deut": l_deut,
        "CR_Deut_White": cr_deut_white,
    })
df_t7 = pd.DataFrame(t7_rows)

cr_veg_fru_deut = contrast_ratio("#938208", "#A69852")
cr_veg_cer_deut = contrast_ratio("#938208", "#C4AE00")
cr_pul_spi_deut = contrast_ratio("#5274B7", "#586EA1")
cr_fru_cer_deut = contrast_ratio("#A69852", "#C4AE00")

# Revised Okabe-Ito palette with redundant marker shapes
okabe_ito = [
    ("Vegetables", "#D55E00", "o", "Vermillion"),
    ("Fruits",     "#009E73", "s", "Bluish Green"),
    ("Pulses",     "#0072B2", "^", "Blue"),
    ("Cereals",    "#E69F00", "D", "Orange"),
    ("Spices",     "#CC79A7", "v", "Reddish Purple"),
    ("Flowers",    "#56B4E9", "P", "Sky Blue"),
]
oi_rows = []
for name, hx, mk, cname in okabe_ito:
    oi_rows.append({
        "Group": name,
        "Color_Name": cname,
        "Hex": hx,
        "Marker": mk,
        "L": relative_luminance(hx),
        "CR_White": contrast_ratio(hx, "#FFFFFF"),
    })
df_oi = pd.DataFrame(oi_rows)
oi_lightest = df_oi.sort_values("L", ascending=False).head(2)
cr_oi_two_lightest = contrast_ratio(oi_lightest.iloc[0]["Hex"], oi_lightest.iloc[1]["Hex"])

# Plot Task 7
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=220)
fig.patch.set_facecolor("white")

# Panel A: Table 8 Normal vs Deuteranopia
ax = axes[0]
y_pos = np.arange(len(table8))[::-1]
for idx, row in df_t7.iterrows():
    y = y_pos[idx]
    ax.add_patch(mpatches.Rectangle((0.0, y - 0.35), 0.42, 0.7, facecolor=row["Normal_Hex"], edgecolor="#333333", lw=0.8))
    ax.add_patch(mpatches.Rectangle((0.50, y - 0.35), 0.42, 0.7, facecolor=row["Deut_Hex"], edgecolor="#333333", lw=0.8))
    ax.text(-0.04, y, row["Group"], va="center", ha="right", fontsize=9, fontweight="bold", color="#222222")
    badge_col = "#B91C1C" if row["CR_White"] < 3.0 else "#15803D"
    ax.text(0.21, y, f"{row['CR_White']:.2f}:1", va="center", ha="center", fontsize=8,
            color="white" if row["L_Normal"] < 0.35 else "#111111", fontweight="bold")
    ax.text(0.71, y, row["Deut_Hex"], va="center", ha="center", fontsize=7.5,
            color="white" if row["L_Deut"] < 0.35 else "#111111", fontweight="bold")
ax.set_xlim(-0.45, 1.0)
ax.set_ylim(-0.7, len(table8) - 0.1)
ax.set_xticks([0.21, 0.71])
ax.set_xticklabels(["Normal Vision\n(CR vs White)", "Deuteranopia\n(Simulated)"], fontsize=8.5, fontweight="bold")
ax.set_yticks([])
ax.set_title("A. Table 8 Audit: Contrast & CVD", fontsize=10, fontweight="bold", pad=10)
for sp in ["top", "right", "left", "bottom"]:
    ax.spines[sp].set_visible(False)

# Panel B: Confusable Pairs in Deuteranopia
ax = axes[1]
pairs = [
    ("Veg vs Fruits\n(#938208 / #A69852)", cr_veg_fru_deut),
    ("Veg vs Cereals\n(#938208 / #C4AE00)", cr_veg_cer_deut),
    ("Pulses vs Spices\n(#5274B7 / #586EA1)", cr_pul_spi_deut),
    ("Fruits vs Cereals\n(#A69852 / #C4AE00)", cr_fru_cer_deut),
]
p_labels = [p[0] for p in pairs][::-1]
p_vals = [p[1] for p in pairs][::-1]
bars = ax.barh(p_labels, p_vals, color="#D97706", edgecolor="#333333", height=0.55)
ax.axvline(3.0, color="#DC2626", linestyle="--", lw=1.4, label="WCAG 3:1 Non-Text Min")
for b, v in zip(bars, p_vals):
    ax.text(v + 0.08, b.get_y() + b.get_height()/2, f"{v:.2f}:1", va="center", fontsize=8.5, fontweight="bold")
ax.set_xlim(0, 3.6)
ax.set_xlabel("Contrast Ratio (Deuteranopia)", fontsize=8.5)
ax.set_title("B. Deuteranopia Confusable Pairs", fontsize=10, fontweight="bold", pad=10)
ax.legend(loc="lower right", fontsize=7.5, frameon=True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Panel C: Revised Okabe-Ito with Redundant Shape + Direct Labels
ax = axes[2]
months = np.arange(1, 7)
np.random.seed(42)
base_trends = [
    [100, 108, 112, 118, 125, 132],
    [95,  99,  104, 102, 109, 115],
    [88,  91,  90,  94,  96,  101],
    [80,  82,  85,  83,  86,  89],
    [72,  75,  73,  77,  79,  76],
    [60,  63,  65,  64,  67,  70],
]
for i, row in df_oi.iterrows():
    yvals = base_trends[i]
    ax.plot(months, yvals, color=row["Hex"], marker=row["Marker"], markersize=6.5,
            linewidth=2.0, markeredgecolor="#222222", markeredgewidth=0.6)
    ax.text(6.15, yvals[-1], f"{row['Group']}", va="center", ha="left", fontsize=8,
            fontweight="bold", color="#222222")
ax.set_xlim(0.7, 7.6)
ax.set_ylim(52, 140)
ax.set_xticks(months)
ax.set_xticklabels(["Oct", "Nov", "Dec", "Jan", "Feb", "Mar"], fontsize=8)
ax.set_ylabel("Price Index (Base = 100)", fontsize=8.5)
ax.set_title("C. Revised Okabe-Ito + Shape & Direct Labels", fontsize=10, fontweight="bold", pad=10)
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task7_color_distinguish.png"), dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# TASK 8: Color to Represent Data (Table 9 & Table 3)
# ---------------------------------------------------------------------------
table9 = [
    ("Chennai",         +12.4),
    ("Coimbatore",       -6.8),
    ("Madurai",          +3.1),
    ("Salem",           -18.0),
    ("Tiruchirappalli",  +7.5),
    ("Tirunelveli",      -2.2),
    ("Vellore",         +25.0),
    ("Erode",           -11.6),
    ("Thanjavur",        +0.4),
    ("Dindigul",        +16.9),
]
df_t9 = pd.DataFrame(table9, columns=["District", "Pct_Change"])
df_t9["Norm_t"] = (df_t9["Pct_Change"] + 25.0) / 50.0

breaks = [-25, -15, -5, 5, 15, 25]
class_labels = ["[-25, -15)", "[-15, -5)", "[-5, +5)", "[+5, +15)", "[+15, +25]"]
df_t9["Class"] = pd.cut(df_t9["Pct_Change"], bins=breaks, labels=class_labels, right=False, include_lowest=True)
# Include +25.0 in the top bin
df_t9.loc[df_t9["Pct_Change"] == 25.0, "Class"] = "[+15, +25]"
class_counts = df_t9["Class"].value_counts().reindex(class_labels, fill_value=0)

table3 = [
    ("M1", 52000), ("M2", 18500), ("M3", 7400), ("M4", 2600), ("M5", 950),
    ("M6", 410),   ("M7", 120),   ("M8", 45),   ("M9", 3200), ("M10", 0),
]
df_t3 = pd.DataFrame(table3, columns=["Market", "Arrivals"])
df_t3["Linear_Norm"] = df_t3["Arrivals"] / df_t3["Arrivals"].max()
df_t3["Log10_Plus1"] = np.log10(df_t3["Arrivals"] + 1)
df_t3["Log_Norm"] = df_t3["Log10_Plus1"] / df_t3["Log10_Plus1"].max()

# Plot Task 8
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=220)
fig.patch.set_facecolor("white")

# Left: Diverging RdBu_r with TwoSlopeNorm(-25, 0, 25)
ax = axes[0]
df_sorted = df_t9.sort_values("Pct_Change")
norm = TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)
cmap = plt.get_cmap("RdBu_r")
colors = [cmap(norm(v)) for v in df_sorted["Pct_Change"]]
bars = ax.barh(df_sorted["District"], df_sorted["Pct_Change"], color=colors, edgecolor="#333333", lw=0.7)
ax.axvline(0, color="#111111", lw=1.2)
for b, v in zip(bars, df_sorted["Pct_Change"]):
    offset = 0.8 if v >= 0 else -0.8
    ha = "left" if v >= 0 else "right"
    ax.text(v + offset, b.get_y() + b.get_height()/2, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.5, fontweight="bold")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, pad=0.02, aspect=25)
cbar.set_label("MoM Price Change (%)", fontsize=8.5)
ax.set_xlim(-25, 31)
ax.set_xlabel("Price Change (%)", fontsize=9)
ax.set_title("A. District Price Change (RdBu_r, TwoSlopeNorm vcenter=0)", fontsize=10, fontweight="bold", pad=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Right: Table 3 Linear vs log10(arrivals + 1)
ax = axes[1]
x = np.arange(len(df_t3))
w = 0.38
ax.bar(x - w/2, df_t3["Linear_Norm"], width=w, color="#94A3B8", edgecolor="#333333", lw=0.6, label="Linear (x / 52,000)")
ax.bar(x + w/2, df_t3["Log_Norm"], width=w, color="#0072B2", edgecolor="#333333", lw=0.6, label="Log10(x + 1) Normalized")
ax.set_xticks(x)
ax.set_xticklabels(df_t3["Market"], fontsize=8.5, fontweight="bold")
ax.set_ylabel("Normalized Color Scale Position [0, 1]", fontsize=8.5)
ax.set_ylim(0, 1.12)
ax.set_title("B. Table 3 Arrivals: Linear Compression vs Log10(x + 1)", fontsize=10, fontweight="bold", pad=10)
ax.legend(loc="upper right", fontsize=8, frameon=True)
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task8_diverging_and_log.png"), dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# TASK 9: Color to Highlight (M1-M10 Modal Prices, Highlight M5)
# ---------------------------------------------------------------------------
modal_prices = [
    ("M1", 2450), ("M2", 2680), ("M3", 2390), ("M4", 2510), ("M5", 3420),
    ("M6", 2290), ("M7", 2560), ("M8", 2410), ("M9", 2620), ("M10", 2340),
]
df_t9_m = pd.DataFrame(modal_prices, columns=["Market", "Modal_Price"])

col_hi = "#D55E00"
col_ctx = "#BBBBBB"
col_txt = "#333333"
col_bg = "#FFFFFF"

cr_hi_w = contrast_ratio(col_hi, col_bg)
cr_ctx_w = contrast_ratio(col_ctx, col_bg)
cr_txt_w = contrast_ratio(col_txt, col_bg)
cr_hi_ctx = contrast_ratio(col_hi, col_ctx)

y_hi = grayscale_y(col_hi)
y_ctx = grayscale_y(col_ctx)
# B&W print-safe revision: darker highlight #A63603 + lighter context #D9D9D9
col_hi_bw = "#A63603"
col_ctx_bw = "#D9D9D9"
y_hi_bw = grayscale_y(col_hi_bw)
y_ctx_bw = grayscale_y(col_ctx_bw)
cr_hi_bw_ctx_bw = contrast_ratio(col_hi_bw, col_ctx_bw)

fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=220)
fig.patch.set_facecolor("white")

# Panel A: Color version
ax = axes[0]
df_m_sorted = df_t9_m.sort_values("Modal_Price")
bar_cols = [col_hi if m == "M5" else col_ctx for m in df_m_sorted["Market"]]
bars = ax.barh(df_m_sorted["Market"], df_m_sorted["Modal_Price"], color=bar_cols, edgecolor="#333333", lw=0.6)
for b, (m, p) in zip(bars, zip(df_m_sorted["Market"], df_m_sorted["Modal_Price"])):
    fw = "bold" if m == "M5" else "normal"
    tc = col_hi if m == "M5" else "#555555"
    ax.text(p + 45, b.get_y() + b.get_height()/2, f"Rs.{p:,}" + ("  <-- Spike (+38%)" if m == "M5" else ""),
            va="center", fontsize=8.5, fontweight=fw, color=tc)
ax.set_xlim(0, 4450)
ax.set_xlabel("Modal Price (Rs. / Quintal)", fontsize=9, color=col_txt)
ax.set_title("A. Color Highlight: Only M5 Emphasized (#D55E00)", fontsize=10, fontweight="bold", color=col_txt, pad=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Panel B: B&W Print-Safe Revision (Simulated Grayscale)
ax = axes[1]
bar_cols_bw = [to_grayscale_hex(col_hi_bw) if m == "M5" else to_grayscale_hex(col_ctx_bw) for m in df_m_sorted["Market"]]
hatches = ["///" if m == "M5" else "" for m in df_m_sorted["Market"]]
bars = ax.barh(df_m_sorted["Market"], df_m_sorted["Modal_Price"], color=bar_cols_bw, edgecolor="#111111", lw=0.8)
for b, h, (m, p) in zip(bars, hatches, zip(df_m_sorted["Market"], df_m_sorted["Modal_Price"])):
    if h:
        b.set_hatch(h)
        b.set_linewidth(1.5)
    fw = "bold" if m == "M5" else "normal"
    ax.text(p + 45, b.get_y() + b.get_height()/2, f"Rs.{p:,}" + ("  [M5 TARGET]" if m == "M5" else ""),
            va="center", fontsize=8.5, fontweight=fw, color="#111111" if m == "M5" else "#555555")
ax.set_xlim(0, 4450)
ax.set_xlabel("Modal Price (Rs. / Quintal)", fontsize=9, color=col_txt)
ax.set_title(f"B. B&W Print-Safe Revision (Y={y_hi_bw:.0f} vs {y_ctx_bw:.0f} + Hatch)", fontsize=10, fontweight="bold", color=col_txt, pad=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "task9_highlight_m5.png"), dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# LAB RECORD: Set 2 Q2 (viridis vs jet heatmap)
# ---------------------------------------------------------------------------
np.random.seed(7)
x_grid, y_grid = np.meshgrid(np.linspace(-2, 2, 40), np.linspace(-2, 2, 40))
Z = np.exp(-(x_grid**2 + y_grid**2) / 1.5) * 100 + 12 * np.sin(x_grid * 1.5)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)
fig.patch.set_facecolor("white")
for ax, cm_name, title in [
    (axes[0], "viridis", "Perceptually Uniform: viridis (Recommended)"),
    (axes[1], "jet",     "Rainbow: jet (False Bands at Cyan/Yellow)"),
]:
    im = ax.imshow(Z, cmap=cm_name, origin="lower", aspect="auto")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Market Zone X")
    ax.set_ylabel("Market Zone Y")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Price Intensity")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "lab_set2_q2_viridis_vs_jet.png"), dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# LAB RECORD: Set 7 Q3 (Z-score heatmap centered at 0)
# ---------------------------------------------------------------------------
np.random.seed(19)
crops = ["Tomato", "Onion", "Potato", "Banana", "Chilli", "Rice"]
months_lbl = ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar"]
z_mat = np.round(np.random.normal(0, 1.2, size=(6, 6)), 2)
z_mat = np.clip(z_mat, -2.5, 2.5)

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=220)
fig.patch.set_facecolor("white")
z_norm = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
im = ax.imshow(z_mat, cmap="RdBu_r", norm=z_norm, aspect="auto")
ax.set_xticks(np.arange(len(months_lbl)))
ax.set_xticklabels(months_lbl, fontsize=9, fontweight="bold")
ax.set_yticks(np.arange(len(crops)))
ax.set_yticklabels(crops, fontsize=9, fontweight="bold")
for i in range(z_mat.shape[0]):
    for j in range(z_mat.shape[1]):
        val = z_mat[i, j]
        txt_col = "white" if abs(val) > 1.3 else "#111111"
        ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Price Z-Score (Centered at 0)", fontsize=9)
ax.set_title("Lab Set 7 Q3: Monthly Crop Price Z-Score Heatmap (RdBu_r, vcenter=0)", fontsize=10.5, fontweight="bold", pad=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "lab_set7_q3_zscore_heatmap.png"), dpi=220, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Generate HTML Report -> Chrome Headless PDF
# ---------------------------------------------------------------------------
t7_html_rows = ""
for _, r in df_t7.iterrows():
    badge = '<span class="badge-fail">FAIL (&lt; 3:1)</span>' if r["CR_White"] < 3.0 else '<span class="badge-pass">PASS (&ge; 3:1)</span>'
    t7_html_rows += f"""
    <tr>
      <td><b>{r['Group']}</b></td>
      <td><span class="swatch" style="background:{r['Normal_Hex']};"></span><code>{r['Normal_Hex']}</code></td>
      <td>{r['L_Normal']:.4f}</td>
      <td><b>{r['CR_White']:.2f}:1</b></td>
      <td>{badge}</td>
      <td><span class="swatch" style="background:{r['Deut_Hex']};"></span><code>{r['Deut_Hex']}</code></td>
      <td>{r['L_Deut']:.4f}</td>
    </tr>"""

oi_html_rows = ""
for _, r in df_oi.iterrows():
    oi_html_rows += f"""
    <tr>
      <td><b>{r['Group']}</b></td>
      <td>{r['Color_Name']}</td>
      <td><span class="swatch" style="background:{r['Hex']};"></span><code>{r['Hex']}</code></td>
      <td><code>{r['Marker']}</code></td>
      <td>{r['L']:.4f}</td>
      <td>{r['CR_White']:.2f}:1</td>
    </tr>"""

t9_html_rows = ""
for _, r in df_t9.iterrows():
    t9_html_rows += f"""
    <tr>
      <td><b>{r['District']}</b></td>
      <td>{r['Pct_Change']:+.1f}%</td>
      <td>{r['Norm_t']:.4f}</td>
      <td>{r['Class']}</td>
    </tr>"""

t3_html_rows = ""
for _, r in df_t3.iterrows():
    t3_html_rows += f"""
    <tr>
      <td><b>{r['Market']}</b></td>
      <td>{r['Arrivals']:,}</td>
      <td>{r['Linear_Norm']:.4f}</td>
      <td>{r['Log10_Plus1']:.4f}</td>
      <td>{r['Log_Norm']:.4f}</td>
    </tr>"""

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>DSA0606 Session 7 Report</title>
<style>
  @page {{ size: A4; margin: 14mm 14mm 14mm 14mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1E293B; font-size: 9.5pt; line-height: 1.45; margin: 0; }}
  .header {{ border-bottom: 2.5px solid #0F172A; padding-bottom: 8px; margin-bottom: 14px; }}
  .header h1 {{ margin: 0 0 4px 0; font-size: 15pt; color: #0F172A; }}
  .meta {{ font-size: 8.5pt; color: #475569; }}
  h2 {{ font-size: 11.5pt; color: #0F172A; border-left: 4px solid #0072B2; padding-left: 8px; margin: 14px 0 6px 0; }}
  h3 {{ font-size: 10pt; color: #1E3A8A; margin: 10px 0 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 8px 0 10px 0; font-size: 8.5pt; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 4px 6px; text-align: left; }}
  th {{ background: #F1F5F9; font-weight: 700; color: #0F172A; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border: 1px solid #333; vertical-align: middle; margin-right: 5px; border-radius: 2px; }}
  .badge-fail {{ background: #FEE2E2; color: #991B1B; padding: 1px 5px; border-radius: 3px; font-weight: 700; font-size: 7.5pt; }}
  .badge-pass {{ background: #DCFCE7; color: #166534; padding: 1px 5px; border-radius: 3px; font-weight: 700; font-size: 7.5pt; }}
  .callout {{ background: #F8FAFC; border: 1px solid #CBD5E1; border-left: 4px solid #D55E00; padding: 7px 10px; margin: 8px 0; font-size: 8.8pt; }}
  .fig {{ text-align: center; margin: 8px 0 12px 0; page-break-inside: avoid; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid #E2E8F0; border-radius: 4px; }}
  .cap {{ font-size: 8pt; color: #475569; margin-top: 3px; font-style: italic; }}
  .page-break {{ page-break-before: always; }}
  code {{ background: #F1F5F9; padding: 1px 3px; border-radius: 2px; font-size: 8.2pt; }}
</style>
</head>
<body>
<div class="header">
  <h1>DSA0606 – Data Handling and Visualization | Session 7 Report</h1>
  <div class="meta">
    <b>Assignment 1 Stage 3 (Tasks 7, 8, 9) + Lab Records (Set 2 Q2 &amp; Set 7 Q3)</b><br>
    <b>Student:</b> N. Jashwanth Royal &nbsp;|&nbsp; <b>Reg No:</b> 192424256 &nbsp;|&nbsp; <b>Faculty:</b> Manikandan Muthaiyan &nbsp;|&nbsp; <b>Term:</b> HS1 Dec 2026 – Mar 2027 (UG) &nbsp;|&nbsp; <b>Slot C</b>
  </div>
</div>

<h2>Task 7: Color to Distinguish (5 Marks)</h2>
<p>Using WCAG 2.1 relative luminance <code>L = 0.2126 R_lin + 0.7152 G_lin + 0.0722 B_lin</code> and contrast ratio <code>CR = (L_light + 0.05) / (L_dark + 0.05)</code> against white (<code>#FFFFFF</code>, <code>L = 1.0</code>), we audit Table 8's categorical crop-group colors for normal vision and deuteranopia.</p>

<table>
  <thead>
    <tr><th>Crop Group</th><th>Normal Hex</th><th>Luminance L</th><th>CR vs White</th><th>WCAG 3:1 Check</th><th>Deuteranopia Hex</th><th>Deut. L</th></tr>
  </thead>
  <tbody>{t7_html_rows}</tbody>
</table>

<div class="callout">
  <b>Deuteranopia Confusable Pairs:</b>
  <ul>
    <li><b>Vegetables vs. Fruits</b> (<code>#938208</code> vs <code>#A69852</code>): CR = <b>{cr_veg_fru_deut:.2f}:1</b> (indistinguishable olive-yellow tones).</li>
    <li><b>Vegetables vs. Cereals</b> (<code>#938208</code> vs <code>#C4AE00</code>): CR = <b>{cr_veg_cer_deut:.2f}:1</b> (severe red-green collapse).</li>
    <li><b>Pulses vs. Spices</b> (<code>#5274B7</code> vs <code>#586EA1</code>): CR = <b>{cr_pul_spi_deut:.2f}:1</b> (both collapse to muted blue).</li>
    <li><b>Fruits vs. Cereals</b> (<code>#A69852</code> vs <code>#C4AE00</code>): CR = <b>{cr_fru_cer_deut:.2f}:1</b>.</li>
  </ul>
  <b>Revised Okabe-Ito Palette + Redundant Cues:</b> Replacing Table 8 with Okabe-Ito paired with distinct marker shapes (<code>o, s, ^, D, v, P</code>) and direct end-of-line labels ensures color-blind and B&amp;W legibility. The two lightest Okabe-Ito colors (<code>{oi_lightest.iloc[0]['Hex']}</code> and <code>{oi_lightest.iloc[1]['Hex']}</code>) have a pairwise contrast of <b>{cr_oi_two_lightest:.2f}:1</b>, which is compensated by redundant shape and direct-label encoding.<br>
  <b>Rule for 15 Crop Groups:</b> Never assign 15 distinct hues (human pre-attentive discrimination saturates at 6–8 hues). Instead, use <b>small multiples (faceting)</b>, or highlight the top 5–6 groups while collapsing the remainder into neutral grey ("Other") with direct labels.
</div>

<table>
  <thead>
    <tr><th>Crop Group</th><th>Okabe-Ito Color</th><th>Hex</th><th>Redundant Marker</th><th>Luminance L</th><th>CR vs White</th></tr>
  </thead>
  <tbody>{oi_html_rows}</tbody>
</table>

<div class="fig">
  <img src="outputs/task7_color_distinguish.png" alt="Task 7 Chart">
  <div class="cap">Figure 1: Table 8 WCAG/deuteranopia audit (A, B) and revised Okabe-Ito palette with redundant shape + direct labels (C).</div>
</div>

<div class="page-break"></div>
<h2>Task 8: Color to Represent Data (4 Marks)</h2>
<p>Table 9 district month-over-month price changes are normalized via <code>t = (v + 25) / 50</code> and binned into 5 symmetric classes across breaks <code>(-25, -15, -5, 5, 15, 25)</code>.</p>

<table>
  <thead><tr><th>District</th><th>Price Change (%)</th><th>Normalized t = (v+25)/50</th><th>5-Class Bin</th></tr></thead>
  <tbody>{t9_html_rows}</tbody>
</table>

<div class="callout">
  <b>5-Class Counts:</b> <code>[-25, -15)</code>: <b>{class_counts.iloc[0]}</b> &nbsp;|&nbsp; <code>[-15, -5)</code>: <b>{class_counts.iloc[1]}</b> &nbsp;|&nbsp; <code>[-5, +5)</code>: <b>{class_counts.iloc[2]}</b> &nbsp;|&nbsp; <code>[+5, +15)</code>: <b>{class_counts.iloc[3]}</b> &nbsp;|&nbsp; <code>[+15, +25]</code>: <b>{class_counts.iloc[4]}</b>.<br>
  <b>Midpoint-Shift Failure:</b> Auto-scaling a diverging colormap to the data range <code>[-18.0, +25.0]</code> shifts the neutral white midpoint to <code>(-18.0 + 25.0)/2 = +3.5%</code>. Consequently, positive price increases such as Madurai (<code>+3.1%</code>) and Thanjavur (<code>+0.4%</code>) are falsely colored blue (negative). Anchoring <code>TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)</code> preserves semantic zero.<br>
  <b>Table 3 Arrivals (Linear vs. Log10):</b> Arrivals span 3+ orders of magnitude (<code>0</code> to <code>52,000</code>). Under linear scaling, 7 of 10 markets are compressed below <code>0.07</code> of the color scale. Using <code>log10(arrivals + 1)</code> spreads all markets evenly across <code>[0.00, 4.72]</code> while safely handling <code>M10 = 0</code>.<br>
  <b>Why Rainbow Misleads:</b> Rainbow scales (e.g., <code>jet</code>) have non-monotonic luminance, creating artificial bright bands at yellow/cyan that exaggerate small differences, hide true gradients, and fail under color-vision deficiency and B&amp;W printing.
</div>

<table>
  <thead><tr><th>Market</th><th>Arrivals (t)</th><th>Linear Norm (x/52000)</th><th>log10(x + 1)</th><th>Log Norm [0, 1]</th></tr></thead>
  <tbody>{t3_html_rows}</tbody>
</table>

<div class="fig">
  <img src="outputs/task8_diverging_and_log.png" alt="Task 8 Chart">
  <div class="cap">Figure 2: Centered diverging RdBu_r chart for Table 9 (A) and linear vs log10(arrivals+1) comparison for Table 3 (B).</div>
</div>

<div class="page-break"></div>
<h2>Task 9: Color to Highlight (5 Marks)</h2>
<p>To draw immediate pre-attentive focus to market <b>M5</b> (modal price spike at Rs. 3,420/quintal), we apply a single accent color (<code>#D55E00</code>) against neutral context bars (<code>#BBBBBB</code>), dark grey text (<code>#333333</code>), and white background (<code>#FFFFFF</code>).</p>

<table>
  <thead><tr><th>Element</th><th>Hex</th><th>Luminance L</th><th>Grayscale Y (0–255)</th><th>CR vs White</th><th>Notes</th></tr></thead>
  <tbody>
    <tr><td><b>Highlight (M5)</b></td><td><span class="swatch" style="background:#D55E00;"></span><code>#D55E00</code></td><td>{relative_luminance(col_hi):.4f}</td><td>{y_hi:.1f}</td><td><b>{cr_hi_w:.2f}:1</b></td><td>PASS (&ge; 3:1 non-text)</td></tr>
    <tr><td><b>Context (M1–M4, M6–M10)</b></td><td><span class="swatch" style="background:#BBBBBB;"></span><code>#BBBBBB</code></td><td>{relative_luminance(col_ctx):.4f}</td><td>{y_ctx:.1f}</td><td>{cr_ctx_w:.2f}:1</td><td>Recedes into background</td></tr>
    <tr><td><b>Text / Labels</b></td><td><span class="swatch" style="background:#333333;"></span><code>#333333</code></td><td>{relative_luminance(col_txt):.4f}</td><td>{grayscale_y(col_txt):.1f}</td><td><b>{cr_txt_w:.2f}:1</b></td><td>PASS WCAG AAA (&ge; 7:1)</td></tr>
    <tr><td><b>B&amp;W Revised Highlight</b></td><td><span class="swatch" style="background:#A63603;"></span><code>#A63603</code></td><td>{relative_luminance(col_hi_bw):.4f}</td><td>{y_hi_bw:.1f}</td><td><b>{contrast_ratio(col_hi_bw, col_bg):.2f}:1</b></td><td>Stronger B&amp;W separation + hatch</td></tr>
  </tbody>
</table>

<div class="callout">
  <b>Highlight vs. Context Contrast:</b> Original <code>#D55E00</code> vs <code>#BBBBBB</code> = <b>{cr_hi_ctx:.2f}:1</b> (grayscale gap <code>&Delta;Y = {y_ctx - y_hi:.1f}</code>). In the B&amp;W print-safe revision (<code>#A63603</code> vs <code>#D9D9D9</code> + diagonal hatching + bold direct label), contrast increases to <b>{cr_hi_bw_ctx_bw:.2f}:1</b> (<code>&Delta;Y = {y_ctx_bw - y_hi_bw:.1f}</code>).<br>
  <b>Rule of One Accent Color &amp; Direct Labels:</b> Restricting accent color to a single focal item (M5) exploits pre-attentive pop-out; pairing it with direct value labels eliminates legend-lookup eye movement and guarantees readability in monochrome print.
</div>

<div class="fig">
  <img src="outputs/task9_highlight_m5.png" alt="Task 9 Chart">
  <div class="cap">Figure 3: Modal prices of M1–M10 highlighting only M5 in color (A) and B&amp;W print-safe revision with hatching (B).</div>
</div>

<h2>Lab Records: Set 2 Q2 &amp; Set 7 Q3</h2>
<div class="fig">
  <img src="outputs/lab_set2_q2_viridis_vs_jet.png" alt="Lab Set 2 Q2">
  <div class="cap">Figure 4 (Lab Set 2 Q2): Comparison of perceptually uniform viridis vs. rainbow jet heatmap.</div>
</div>
<div class="fig">
  <img src="outputs/lab_set7_q3_zscore_heatmap.png" alt="Lab Set 7 Q3">
  <div class="cap">Figure 5 (Lab Set 7 Q3): Crop price Z-score heatmap centered at 0 using RdBu_r and TwoSlopeNorm.</div>
</div>
</body>
</html>
"""

html_path = os.path.join(BASE_DIR, "_temp_session7.html")
pdf_path = os.path.join(BASE_DIR, "Session7_Assignment1_Stage3_Report.pdf")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
subprocess.run([
    chrome_exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_path}", html_path
], check=True)

if os.path.exists(html_path):
    os.remove(html_path)

print("Session 7 complete:", pdf_path)
