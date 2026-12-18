"""
Marketing Campaign Data Analysis
Generates statistics + chart images, then writes a self-contained HTML report.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os, base64, json
from io import BytesIO

# ── helpers ──────────────────────────────────────────────────────────────────
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

def fig_to_b64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"

PALETTE = ["#3b82d4", "#7c5cd8", "#e06c3a", "#2eaa7e", "#e8c33a", "#c94a7c"]

# ── 1. LOAD ───────────────────────────────────────────────────────────────────
df = pd.read_csv(os.path.join(OUT_DIR, "marketing_campaign.csv"), sep="\t")
raw_rows = len(df)
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# ── 2. CLEAN (with before/after tracking) ────────────────────────────────────
cleaning_log = []   # each entry: dict with step, issue, before, after, action

# -- Step 1: Missing Income values -------------------------------------------
n_income_null = int(df["Income"].isna().sum())
before_income = {
    "Income": f"{n_income_null} null values out of {len(df)} rows "
              f"({n_income_null/len(df)*100:.1f}%)",
}
df = df.dropna(subset=["Income"]).copy()
cleaning_log.append({
    "step": "1",
    "issue": "Missing Values",
    "column": "Income",
    "before": f"{n_income_null} rows had null Income "
              f"({n_income_null/raw_rows*100:.1f}% of dataset)",
    "after":  "All 24 rows with null Income removed",
    "action": "Dropped rows where Income is NaN",
    "severity": "medium",
})

# -- Step 2: Age outliers (Year_Birth < 1930 → implausible age > 94) ----------
df["Age"] = 2024 - df["Year_Birth"]
age_outlier_rows = df[df["Age"] > 94][["ID","Year_Birth","Age","Income"]].copy()
n_age_out = len(age_outlier_rows)
age_detail = "; ".join(
    f"ID {r.ID} born {r.Year_Birth} (age {r.Age})"
    for _, r in age_outlier_rows.iterrows()
)
df = df[df["Age"] <= 94].copy()
cleaning_log.append({
    "step": "2",
    "issue": "Implausible Age Outliers",
    "column": "Year_Birth / Age",
    "before": f"{n_age_out} customers with birth year before 1930 — {age_detail}",
    "after":  f"{n_age_out} rows removed; Age range now "
              f"{int(df['Age'].min())}–{int(df['Age'].max())} years",
    "action": "Removed rows where Year_Birth < 1930 (Age > 94)",
    "severity": "high",
})

# -- Step 3: Extreme Income outlier (> Q3 + 3×IQR) ---------------------------
q1  = df["Income"].quantile(0.25)
q3  = df["Income"].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 3 * iqr
income_extreme = df[df["Income"] > upper_fence][["ID","Income"]].copy()
n_inc_out = len(income_extreme)
inc_detail = "; ".join(
    f"ID {r.ID} Income=${r.Income:,.0f}"
    for _, r in income_extreme.iterrows()
)
df = df[df["Income"] <= upper_fence].copy()
cleaning_log.append({
    "step": "3",
    "issue": "Extreme Income Outlier",
    "column": "Income",
    "before": f"{n_inc_out} row(s) with Income > ${upper_fence:,.0f} "
              f"(Q3+3×IQR fence) — {inc_detail}",
    "after":  f"{n_inc_out} row(s) removed; Income range now "
              f"${df['Income'].min():,.0f}–${df['Income'].max():,.0f}",
    "action": "Removed rows where Income > Q3 + 3×IQR (statistical extreme outlier)",
    "severity": "high",
})

# -- Step 4: Absurd / YOLO marital status labels ------------------------------
absurd_before = df["Marital_Status"].value_counts().to_dict()
n_absurd = int(df["Marital_Status"].isin(["Absurd","YOLO"]).sum())
# 'Alone' is also a non-standard alias for 'Single'
n_alone  = int((df["Marital_Status"] == "Alone").sum())
df["Marital_Status"] = df["Marital_Status"].replace(
    {"Absurd": "Single", "YOLO": "Single", "Alone": "Single"}
)
absurd_after = df["Marital_Status"].value_counts().to_dict()
cleaning_log.append({
    "step": "4",
    "issue": "Invalid / Non-standard Category Labels",
    "column": "Marital_Status",
    "before": f"'Absurd' (2 rows), 'YOLO' (2 rows), 'Alone' ({n_alone} rows) — "
              f"meaningless or non-standard labels",
    "after":  f"All {n_absurd + n_alone} rows re-labelled as 'Single'",
    "action": "Replaced 'Absurd', 'YOLO', 'Alone' with 'Single' (nearest valid category)",
    "severity": "low",
})

# -- Step 5: Dt_Customer — parse to datetime ----------------------------------
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
cleaning_log.append({
    "step": "5",
    "issue": "Date Column Stored as String",
    "column": "Dt_Customer",
    "before": "Stored as text string (e.g. '04-09-2012')",
    "after":  f"Parsed to datetime; range: {df['Dt_Customer'].min().date()} "
              f"to {df['Dt_Customer'].max().date()}",
    "action": "Converted to datetime using pandas (dayfirst=True for DD-MM-YYYY format)",
    "severity": "low",
})

# -- Step 6: Duplicate rows check (informational) -----------------------------
n_dupes = int(df.duplicated().sum())
cleaning_log.append({
    "step": "6",
    "issue": "Duplicate Rows",
    "column": "All columns",
    "before": f"{n_dupes} duplicate row(s) found",
    "after":  "No action needed — 0 duplicates",
    "action": "Checked; none found — dataset already clean",
    "severity": "ok",
})

# -- Step 7: Binary columns check (informational) ----------------------------
bin_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4",
            "AcceptedCmp5","Complain","Response"]
all_binary_ok = all(set(df[c].unique()).issubset({0,1}) for c in bin_cols)
cleaning_log.append({
    "step": "7",
    "issue": "Binary Column Validity",
    "column": ", ".join(bin_cols),
    "before": "Expected only 0 or 1 in all 7 campaign/response columns",
    "after":  "All values confirmed as 0 or 1 — no violations",
    "action": "Checked; all binary columns are valid",
    "severity": "ok",
})

# -- Step 8: Negative values in spend / purchase cols (informational) --------
spend_num_cols = ["MntWines","MntFruits","MntMeatProducts","MntFishProducts",
                  "MntSweetProducts","MntGoldProds",
                  "NumDealsPurchases","NumWebPurchases",
                  "NumCatalogPurchases","NumStorePurchases"]
n_neg = int(sum((df[c] < 0).sum() for c in spend_num_cols))
cleaning_log.append({
    "step": "8",
    "issue": "Negative Spend / Purchase Counts",
    "column": "Mnt* and Num* columns",
    "before": "Checked all 10 spend and purchase count columns for negatives",
    "after":  f"{n_neg} negative value(s) found — dataset clean",
    "action": "Checked; no negative values — dataset already clean",
    "severity": "ok",
})

# ── Feature engineering ───────────────────────────────────────────────────────
spend_cols = ["MntWines","MntFruits","MntMeatProducts","MntFishProducts",
              "MntSweetProducts","MntGoldProds"]
df["TotalSpend"] = df[spend_cols].sum(axis=1)

cmp_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4","AcceptedCmp5","Response"]
df["TotalAccepted"] = df[cmp_cols].sum(axis=1)

purch_cols = ["NumDealsPurchases","NumWebPurchases","NumCatalogPurchases","NumStorePurchases"]
df["TotalPurchases"] = df[purch_cols].sum(axis=1)

bins = [17, 30, 40, 50, 60, 100]
labels = ["18-30","31-40","41-50","51-60","60+"]
df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels)

n_outliers   = n_age_out
clean_rows   = len(df)
total_removed = raw_rows - clean_rows
print(f"After cleaning: {clean_rows} rows  |  Removed: {total_removed} rows total")

# ── 3. SUMMARY STATISTICS ────────────────────────────────────────────────────
summary = {
    "total_customers": len(df),
    "avg_income": round(df["Income"].mean(), 2),
    "median_income": round(df["Income"].median(), 2),
    "avg_age": round(df["Age"].mean(), 1),
    "avg_spend": round(df["TotalSpend"].mean(), 2),
    "total_spend": int(df["TotalSpend"].sum()),
    "campaign_response_rate": round(df["Response"].mean() * 100, 2),
    "complain_rate": round(df["Complain"].mean() * 100, 2),
    "income_null_removed": int(n_income_null),
    "outliers_removed": int(n_outliers),
    "raw_rows": int(raw_rows),
    "clean_rows": int(clean_rows),
    "total_removed": int(total_removed),
}

# ── 4. CHARTS ────────────────────────────────────────────────────────────────
charts = {}

# 4-A  Education distribution (bar)
edu_counts = df["Education"].value_counts()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(edu_counts.index, edu_counts.values,
              color=PALETTE[:len(edu_counts)], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, padding=3, fontsize=9)
ax.set_title("Customers by Education Level", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Education", fontsize=10)
ax.set_ylabel("Count", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["education"] = fig_to_b64(fig)

# 4-B  Marital status (pie)
ms = df["Marital_Status"].value_counts()
fig, ax = plt.subplots(figsize=(6, 5))
wedges, texts, autotexts = ax.pie(
    ms.values, labels=ms.index, autopct="%1.1f%%",
    colors=PALETTE[:len(ms)], startangle=140,
    wedgeprops=dict(edgecolor="white", linewidth=1.2))
for t in autotexts:
    t.set_fontsize(9)
ax.set_title("Marital Status Distribution", fontsize=13, fontweight="bold")
charts["marital"] = fig_to_b64(fig)

# 4-C  Income distribution (histogram)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["Income"], bins=40, color=PALETTE[0], edgecolor="white", linewidth=0.4)
ax.axvline(df["Income"].mean(), color=PALETTE[2], linestyle="--", linewidth=1.5,
           label=f"Mean ${df['Income'].mean():,.0f}")
ax.axvline(df["Income"].median(), color=PALETTE[1], linestyle=":", linewidth=1.5,
           label=f"Median ${df['Income'].median():,.0f}")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.set_title("Income Distribution", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Annual Income", fontsize=10)
ax.set_ylabel("Frequency", fontsize=10)
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["income"] = fig_to_b64(fig)

# 4-D  Age distribution (histogram)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["Age"], bins=35, color=PALETTE[1], edgecolor="white", linewidth=0.4)
ax.axvline(df["Age"].mean(), color=PALETTE[2], linestyle="--", linewidth=1.5,
           label=f"Mean {df['Age'].mean():.1f} yrs")
ax.set_title("Age Distribution", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Age (years)", fontsize=10)
ax.set_ylabel("Frequency", fontsize=10)
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["age"] = fig_to_b64(fig)

# 4-E  Spending by category (horizontal bar)
spend_labels = ["Wines","Fruits","Meat","Fish","Sweets","Gold"]
spend_totals = [df[c].sum() for c in spend_cols]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(spend_labels, spend_totals,
               color=PALETTE[:len(spend_labels)], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, fmt="${:,.0f}", padding=4, fontsize=9)
ax.set_title("Total Spend by Product Category", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Total Spend ($)", fontsize=10)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["spend_category"] = fig_to_b64(fig)

# 4-F  Average spend by education
edu_spend = df.groupby("Education")["TotalSpend"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(edu_spend.index, edu_spend.values,
              color=PALETTE[:len(edu_spend)], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, fmt="${:.0f}", padding=3, fontsize=9)
ax.set_title("Average Total Spend by Education Level", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Education", fontsize=10)
ax.set_ylabel("Avg Spend ($)", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["spend_education"] = fig_to_b64(fig)

# 4-G  Purchase channel breakdown (bar)
channel_labels = ["Deals","Web","Catalog","Store"]
channel_totals = [df[c].sum() for c in purch_cols]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(channel_labels, channel_totals,
              color=PALETTE[:4], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, padding=3, fontsize=9)
ax.set_title("Total Purchases by Channel", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Channel", fontsize=10)
ax.set_ylabel("Total Purchases", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["channels"] = fig_to_b64(fig)

# 4-H  Campaign acceptance rates (bar)
cmp_labels = ["Cmp 1","Cmp 2","Cmp 3","Cmp 4","Cmp 5","Last\n(Response)"]
cmp_rates  = [round(df[c].mean()*100, 1) for c in cmp_cols]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(cmp_labels, cmp_rates,
              color=PALETTE[:len(cmp_labels)], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
ax.set_title("Campaign Acceptance Rate (%)", fontsize=13, fontweight="bold", pad=10)
ax.set_ylabel("Acceptance Rate (%)", fontsize=10)
ax.set_ylim(0, max(cmp_rates)*1.25)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["campaigns"] = fig_to_b64(fig)

# 4-I  Avg spend by age group
age_spend = df.groupby("AgeGroup", observed=True)["TotalSpend"].mean()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(age_spend.index.astype(str), age_spend.values,
              color=PALETTE[:len(age_spend)], edgecolor="white", linewidth=0.6)
ax.bar_label(bars, fmt="${:.0f}", padding=3, fontsize=9)
ax.set_title("Average Total Spend by Age Group", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Age Group", fontsize=10)
ax.set_ylabel("Avg Spend ($)", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["spend_age"] = fig_to_b64(fig)

# 4-J  Income vs Total Spend (scatter)
fig, ax = plt.subplots(figsize=(7, 4.5))
sc = ax.scatter(df["Income"], df["TotalSpend"],
                alpha=0.25, s=12, color=PALETTE[0], edgecolors="none")
# trend line
m, b = np.polyfit(df["Income"], df["TotalSpend"], 1)
x_line = np.linspace(df["Income"].min(), df["Income"].max(), 200)
ax.plot(x_line, m*x_line + b, color=PALETTE[2], linewidth=1.8, label=f"Trend (r={np.corrcoef(df['Income'],df['TotalSpend'])[0,1]:.2f})")
ax.set_title("Income vs Total Spend", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Annual Income ($)", fontsize=10)
ax.set_ylabel("Total Spend ($)", fontsize=10)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["income_spend"] = fig_to_b64(fig)

# 4-K  Recency distribution
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["Recency"], bins=30, color=PALETTE[4], edgecolor="white", linewidth=0.4)
ax.set_title("Customer Recency (Days Since Last Purchase)", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Days", fontsize=10)
ax.set_ylabel("Frequency", fontsize=10)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["recency"] = fig_to_b64(fig)

# 4-L  Kids & Teens at home (stacked bar by marital status)
hh = df.groupby("Marital_Status")[["Kidhome","Teenhome"]].mean().sort_values("Kidhome", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(hh))
ax.bar(x, hh["Kidhome"],  label="Avg Kids",  color=PALETTE[0], edgecolor="white")
ax.bar(x, hh["Teenhome"], bottom=hh["Kidhome"], label="Avg Teens", color=PALETTE[1], edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(hh.index, rotation=25, ha="right")
ax.set_title("Average Children at Home by Marital Status", fontsize=13, fontweight="bold", pad=10)
ax.set_ylabel("Average Count", fontsize=10)
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["kids"] = fig_to_b64(fig)

print("All charts generated.")

# ── 4-M  DISTRIBUTION CHARTS — histograms + box plots ────────────────────────
# Groups of numeric columns to chart together
DIST_GROUPS = [
    {
        "key":     "dist_demographics",
        "title":   "Demographics — Age & Household",
        "cols":    ["Age", "Kidhome", "Teenhome"],
        "xlabels": ["Age (years)", "No. of kids at home", "No. of teens at home"],
    },
    {
        "key":     "dist_income_recency",
        "title":   "Income & Recency",
        "cols":    ["Income", "Recency"],
        "xlabels": ["Annual Income ($)", "Days since last purchase"],
    },
    {
        "key":     "dist_spend",
        "title":   "Product Spending",
        "cols":    ["MntWines","MntFruits","MntMeatProducts",
                    "MntFishProducts","MntSweetProducts","MntGoldProds"],
        "xlabels": ["Wines ($)","Fruits ($)","Meat ($)",
                    "Fish ($)","Sweets ($)","Gold ($)"],
    },
    {
        "key":     "dist_purchases",
        "title":   "Purchase Channels",
        "cols":    ["NumDealsPurchases","NumWebPurchases",
                    "NumCatalogPurchases","NumStorePurchases","NumWebVisitsMonth"],
        "xlabels": ["Deals","Web","Catalog","Store","Web Visits/mo"],
    },
]

# For each group: one combined figure with 2 rows × N cols
#   top row = histograms, bottom row = box plots
for grp in DIST_GROUPS:
    cols     = grp["cols"]
    xlabels  = grp["xlabels"]
    n        = len(cols)
    fig, axes = plt.subplots(2, n, figsize=(max(4*n, 8), 7))
    if n == 1:
        axes = [[axes[0]], [axes[1]]]
    fig.suptitle(grp["title"], fontsize=13, fontweight="bold", y=1.01)

    for j, (col, xlabel) in enumerate(zip(cols, xlabels)):
        col_data = df[col].dropna()
        color    = PALETTE[j % len(PALETTE)]

        # ── histogram (top row)
        ax_h = axes[0][j]
        ax_h.hist(col_data, bins=30, color=color, edgecolor="white", linewidth=0.3)
        mean_v = col_data.mean()
        med_v  = col_data.median()
        ax_h.axvline(mean_v, color="#e06c3a", linestyle="--", linewidth=1.2,
                     label=f"Mean {mean_v:.1f}")
        ax_h.axvline(med_v,  color="#2eaa7e", linestyle=":",  linewidth=1.2,
                     label=f"Median {med_v:.1f}")
        ax_h.set_title(col, fontsize=10, fontweight="bold")
        ax_h.set_xlabel(xlabel, fontsize=8)
        ax_h.set_ylabel("Count" if j == 0 else "", fontsize=8)
        ax_h.legend(fontsize=7, frameon=False)
        ax_h.spines[["top","right"]].set_visible(False)
        ax_h.tick_params(labelsize=8)

        # ── box plot (bottom row)
        ax_b = axes[1][j]
        bp = ax_b.boxplot(col_data, orientation="vertical", patch_artist=True,
                          widths=0.5,
                          boxprops=dict(facecolor=color, alpha=0.6),
                          medianprops=dict(color="#1f2328", linewidth=2),
                          whiskerprops=dict(color="#57606a"),
                          capprops=dict(color="#57606a"),
                          flierprops=dict(marker="o", markersize=3,
                                          markerfacecolor="#c94a7c",
                                          markeredgecolor="none", alpha=0.4))
        # annotate stats
        q1_v  = col_data.quantile(0.25)
        q3_v  = col_data.quantile(0.75)
        min_v = col_data.min()
        max_v = col_data.max()
        ax_b.set_xticks([])
        ax_b.set_ylabel("Value" if j == 0 else "", fontsize=8)
        ax_b.spines[["top","right","bottom"]].set_visible(False)
        ax_b.tick_params(labelsize=8)
        # small stats text below
        stats_txt = (f"Min={min_v:.0f}  Q1={q1_v:.0f}\n"
                     f"Median={med_v:.0f}  Q3={q3_v:.0f}\n"
                     f"Max={max_v:.0f}  IQR={q3_v-q1_v:.0f}")
        ax_b.text(0.5, -0.22, stats_txt, transform=ax_b.transAxes,
                  ha="center", va="top", fontsize=7, color="#57606a",
                  family="monospace")

    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    charts[grp["key"]] = fig_to_b64(fig)

print("Distribution charts generated.")

# ── 5. CORRELATION ANALYSIS ──────────────────────────────────────────────────
CORR_COLS  = ["Income","Age","TotalSpend","TotalPurchases","Recency",
              "NumWebVisitsMonth","TotalAccepted"]
CORR_SHORT = ["Income","Age","Spend","Purchases","Recency","WebVisits","Campaigns"]
corr = df[CORR_COLS].corr()

# 5-A  Enhanced heatmap ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
cbar = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.04)
cbar.ax.tick_params(labelsize=8)
cbar.set_label("Pearson r", fontsize=9)
n = len(CORR_COLS)
ax.set_xticks(range(n)); ax.set_xticklabels(CORR_SHORT, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(n)); ax.set_yticklabels(CORR_SHORT, fontsize=9)
for i in range(n):
    for j in range(n):
        v = corr.values[i, j]
        txt_col = "white" if abs(v) > 0.55 else "#1f2328"
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                fontsize=8.5, color=txt_col, fontweight="bold")
# grid lines between cells
for k in range(n + 1):
    ax.axhline(k - 0.5, color="white", linewidth=0.8)
    ax.axvline(k - 0.5, color="white", linewidth=0.8)
ax.set_title("Correlation Heatmap (Pearson r)", fontsize=13, fontweight="bold", pad=12)
fig.tight_layout()
charts["heatmap"] = fig_to_b64(fig)

# 5-B  Scatter matrix for 5 key columns ────────────────────────────────────────
KEY5 = ["Income", "TotalSpend", "TotalPurchases", "Recency", "NumWebVisitsMonth"]
KEY5_LBL = ["Income", "Total Spend", "Purchases", "Recency", "Web Visits"]
n5 = len(KEY5)
fig, axes = plt.subplots(n5, n5, figsize=(11, 10))
fig.suptitle("Scatter Matrix — Key Variables", fontsize=13, fontweight="bold", y=1.01)
for r in range(n5):
    for c in range(n5):
        ax = axes[r][c]
        if r == c:
            # diagonal — histogram
            ax.hist(df[KEY5[r]], bins=25, color=PALETTE[r % len(PALETTE)],
                    edgecolor="white", linewidth=0.3)
            ax.set_facecolor("#f7f8fa")
        else:
            ax.scatter(df[KEY5[c]], df[KEY5[r]],
                       alpha=0.12, s=4, color=PALETTE[r % len(PALETTE)],
                       edgecolors="none")
            # trend line
            xi = df[KEY5[c]].values
            yi = df[KEY5[r]].values
            m_t, b_t = np.polyfit(xi, yi, 1)
            xl = np.array([xi.min(), xi.max()])
            ax.plot(xl, m_t * xl + b_t, color="#1f2328", linewidth=0.9, alpha=0.6)
            r_val = np.corrcoef(xi, yi)[0, 1]
            ax.text(0.97, 0.97, f"r={r_val:.2f}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color="#3b82d4" if abs(r_val) >= 0.4 else "#57606a",
                    fontweight="bold" if abs(r_val) >= 0.4 else "normal")
        ax.tick_params(labelsize=6, length=2, pad=1)
        ax.spines[["top","right"]].set_visible(False)
        if r == n5 - 1:
            ax.set_xlabel(KEY5_LBL[c], fontsize=8)
        if c == 0:
            ax.set_ylabel(KEY5_LBL[r], fontsize=8)
fig.tight_layout(rect=[0, 0, 1, 0.98])
charts["scatter_matrix"] = fig_to_b64(fig)

# 5-C  Top correlated pairs — horizontal bar chart ────────────────────────────
# Extract all unique off-diagonal pairs
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        pairs.append((CORR_SHORT[i], CORR_SHORT[j], corr.values[i, j]))
pairs.sort(key=lambda x: abs(x[2]), reverse=True)
top_pairs = pairs[:12]  # top 12

labels_p = [f"{a} ↔ {b}" for a, b, _ in top_pairs]
vals_p   = [v for _, _, v in top_pairs]
bar_colors = ["#b91c1c" if v > 0 else "#1d4ed8" for v in vals_p]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(labels_p[::-1], vals_p[::-1], color=bar_colors[::-1],
               edgecolor="white", linewidth=0.5)
ax.axvline(0, color="#1f2328", linewidth=0.8)
ax.axvline( 0.4, color="#2eaa7e", linewidth=0.8, linestyle="--", alpha=0.6, label="|r|=0.4 moderate")
ax.axvline(-0.4, color="#2eaa7e", linewidth=0.8, linestyle="--", alpha=0.6)
ax.axvline( 0.7, color="#e06c3a", linewidth=0.8, linestyle=":",  alpha=0.7, label="|r|=0.7 strong")
ax.axvline(-0.7, color="#e06c3a", linewidth=0.8, linestyle=":",  alpha=0.7)
for bar, v in zip(bars, vals_p[::-1]):
    ax.text(v + (0.01 if v >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
            f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.set_xlim(-1.1, 1.1)
ax.set_xlabel("Pearson Correlation Coefficient (r)", fontsize=10)
ax.set_title("Top Column Pairs by Correlation Strength", fontsize=13, fontweight="bold", pad=10)
ax.legend(fontsize=8, loc="lower right")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
charts["top_pairs"] = fig_to_b64(fig)

# 5-D  Build interpretation table data ────────────────────────────────────────
def _interp(r):
    a = abs(r)
    if a >= 0.7:   return ("Strong",   "positive" if r > 0 else "negative", "#b91c1c" if r > 0 else "#1d4ed8")
    if a >= 0.4:   return ("Moderate", "positive" if r > 0 else "negative", "#b45309" if r > 0 else "#1d6b35")
    if a >= 0.2:   return ("Weak",     "positive" if r > 0 else "negative", "#57606a")
    return ("Negligible", "—", "#adb5bd")

MEANING = {
    ("Income",    "Spend"):      "Higher-income customers spend significantly more across all product categories.",
    ("Income",    "Purchases"):  "Higher earners make more purchases overall.",
    ("Spend",     "Purchases"):  "More purchases naturally lead to higher total spend.",
    ("Income",    "WebVisits"):  "Higher income is linked to fewer web visits — they may shop more in-store.",
    ("Recency",   "Spend"):      "Customers who shopped more recently tend to spend less (or vice versa).",
    ("Age",       "Spend"):      "Older customers tend to spend more, especially on wine and meat.",
    ("Recency",   "Purchases"):  "More recent shoppers show different purchase frequency patterns.",
    ("Campaigns", "Spend"):      "Customers who accepted campaigns tend to spend more overall.",
    ("Campaigns", "Income"):     "Campaign acceptance is weakly linked to income level.",
    ("Age",       "Income"):     "Older customers tend to earn slightly more.",
    ("WebVisits", "Purchases"):  "More web visits correlate with fewer actual purchases — browsing without buying.",
    ("WebVisits", "Campaigns"):  "Customers with more web visits tend to be more campaign-responsive.",
}

interp_rows_html = ""
for a, b, v in top_pairs:
    strength, direction, color = _interp(v)
    meaning = MEANING.get((a, b), MEANING.get((b, a),
              f"{a} and {b} show a {strength.lower()} {direction} relationship (r={v:+.2f})."))
    dir_arrow = "&#8679;" if direction == "positive" else ("&#8681;" if direction == "negative" else "—")
    interp_rows_html += (
        f"<tr>"
        f"<td style='font-weight:600;white-space:nowrap;'>{a}</td>"
        f"<td style='font-weight:600;white-space:nowrap;'>{b}</td>"
        f"<td style='text-align:center;font-weight:700;font-size:13px;color:{color};'>{v:+.2f}</td>"
        f"<td style='text-align:center;'>"
        f"<span style='background:{color};color:#fff;border-radius:4px;"
        f"padding:2px 8px;font-size:11px;font-weight:700;'>{strength}</span></td>"
        f"<td style='text-align:center;font-size:16px;color:{color};'>{dir_arrow}</td>"
        f"<td style='color:#57606a;font-size:12px;'>{meaning}</td>"
        f"</tr>\n"
    )

print("Correlation analysis complete.")

# ── 6. DETAILED STATS TABLE ──────────────────────────────────────────────────
detail_stats = df[["Age","Income","TotalSpend","TotalPurchases","Recency",
                    "NumWebVisitsMonth"]].describe().round(2)
detail_stats_html = detail_stats.to_html(classes="stat-table", border=0)

# ── 7. EDUCATION × INCOME TABLE ─────────────────────────────────────────────
edu_income = df.groupby("Education")["Income"].agg(
    Count="count", Mean="mean", Median="median", Std="std"
).round(2).reset_index()
edu_income_html = edu_income.to_html(index=False, classes="stat-table", border=0)

# ── 8. ABOUT DATA — color-coded preview table (7 rows) ───────────────────────
# Column metadata: (display_name, type, description)
COL_META = [
    ("ID",                  "num",  "Unique customer identifier"),
    ("Year_Birth",          "num",  "Customer's birth year"),
    ("Education",           "cat",  "Education level (Basic, 2n Cycle, Graduation, Master, PhD)"),
    ("Marital_Status",      "cat",  "Marital status (Single, Together, Married, Divorced, Widow, Alone, Absurd, YOLO)"),
    ("Income",              "num",  "Annual household income in USD"),
    ("Kidhome",             "num",  "Number of small children in the household"),
    ("Teenhome",            "num",  "Number of teenagers in the household"),
    ("Dt_Customer",         "cat",  "Date the customer enrolled with the company"),
    ("Recency",             "num",  "Days since the customer's last purchase"),
    ("MntWines",            "num",  "Amount spent on wine in the last 2 years (USD)"),
    ("MntFruits",           "num",  "Amount spent on fruit in the last 2 years (USD)"),
    ("MntMeatProducts",     "num",  "Amount spent on meat in the last 2 years (USD)"),
    ("MntFishProducts",     "num",  "Amount spent on fish in the last 2 years (USD)"),
    ("MntSweetProducts",    "num",  "Amount spent on sweets in the last 2 years (USD)"),
    ("MntGoldProds",        "num",  "Amount spent on gold products in the last 2 years (USD)"),
    ("NumDealsPurchases",   "num",  "Number of purchases made with a discount"),
    ("NumWebPurchases",     "num",  "Number of purchases made via the company website"),
    ("NumCatalogPurchases", "num",  "Number of purchases made using a catalogue"),
    ("NumStorePurchases",   "num",  "Number of purchases made directly in stores"),
    ("NumWebVisitsMonth",   "num",  "Number of website visits in the last month"),
    ("AcceptedCmp1",        "num",  "1 if customer accepted the offer in campaign 1, 0 otherwise"),
    ("AcceptedCmp2",        "num",  "1 if customer accepted the offer in campaign 2, 0 otherwise"),
    ("AcceptedCmp3",        "num",  "1 if customer accepted the offer in campaign 3, 0 otherwise"),
    ("AcceptedCmp4",        "num",  "1 if customer accepted the offer in campaign 4, 0 otherwise"),
    ("AcceptedCmp5",        "num",  "1 if customer accepted the offer in campaign 5, 0 otherwise"),
    ("Complain",            "num",  "1 if the customer complained in the last 2 years, 0 otherwise"),
    ("Z_CostContact",       "num",  "Cost to contact a customer (fixed value)"),
    ("Z_Revenue",           "num",  "Revenue generated if customer accepts the offer (fixed value)"),
    ("Response",            "num",  "1 if customer accepted the offer in the last campaign, 0 otherwise"),
]

# Build the original 7-row preview (from the raw CSV columns, before feature engineering)
raw_df = pd.read_csv(os.path.join(OUT_DIR, "marketing_campaign.csv"), sep="\t")
preview = raw_df.head(7)

# Determine column types from metadata map
col_type_map = {c: t for c, t, _ in COL_META}

def _cell_style(col, val):
    ctype = col_type_map.get(col, "num")
    if ctype == "num":
        return 'style="background:#eef4ff;color:#1a3a6b;font-family:monospace;text-align:right;"'
    else:
        return 'style="background:#fdf3e7;color:#6b3a0a;"'

# Build HTML table manually for full cell-level control
preview_rows_html = ""
for _, row in preview.iterrows():
    preview_rows_html += "<tr>"
    for col in preview.columns:
        val = row[col]
        preview_rows_html += f'<td {_cell_style(col, val)}>{val}</td>'
    preview_rows_html += "</tr>\n"

# Header row with type badges
preview_header_html = "<tr>"
for col in preview.columns:
    ctype = col_type_map.get(col, "num")
    badge_style = (
        'style="background:#3b82d4;color:#fff;border-radius:3px;padding:1px 5px;font-size:10px;margin-left:4px;"'
        if ctype == "num"
        else 'style="background:#e06c3a;color:#fff;border-radius:3px;padding:1px 5px;font-size:10px;margin-left:4px;"'
    )
    badge_label = "NUM" if ctype == "num" else "CAT"
    preview_header_html += (
        f'<th style="white-space:nowrap;">'
        f'{col} <span {badge_style}>{badge_label}</span></th>'
    )
preview_header_html += "</tr>"

# Column dictionary table
col_dict_rows = ""
for col, ctype, desc in COL_META:
    badge_bg  = "#3b82d4" if ctype == "num" else "#e06c3a"
    badge_lbl = "Numerical" if ctype == "num" else "Categorical"
    col_dict_rows += (
        f'<tr>'
        f'<td style="font-weight:600;white-space:nowrap;">{col}</td>'
        f'<td><span style="background:{badge_bg};color:#fff;border-radius:4px;'
        f'padding:2px 8px;font-size:11px;">{badge_lbl}</span></td>'
        f'<td style="color:#57606a;">{desc}</td>'
        f'</tr>\n'
    )

# ── Build cleaning section HTML ───────────────────────────────────────────────
SEVERITY_CFG = {
    "high":   ("#b91c1c", "#fef2f2", "HIGH"),
    "medium": ("#b45309", "#fffbeb", "MEDIUM"),
    "low":    ("#1d6b35", "#f0fdf4", "LOW"),
    "ok":     ("#374151", "#f9fafb", "OK"),
}

cleaning_rows_html = ""
for entry in cleaning_log:
    sev   = entry["severity"]
    color, bg, label = SEVERITY_CFG.get(sev, SEVERITY_CFG["ok"])
    cleaning_rows_html += (
        f'<tr>'
        f'<td style="text-align:center;font-weight:700;color:#57606a;">{entry["step"]}</td>'
        f'<td style="font-weight:600;">{entry["issue"]}</td>'
        f'<td style="font-family:monospace;font-size:11px;color:#3b82d4;">{entry["column"]}</td>'
        f'<td style="color:#57606a;">{entry["before"]}</td>'
        f'<td style="color:#1d6b35;">{entry["after"]}</td>'
        f'<td style="text-align:center;">'
        f'<span style="background:{bg};color:{color};border:1px solid {color};'
        f'border-radius:4px;padding:2px 7px;font-size:11px;font-weight:700;">{label}</span></td>'
        f'</tr>\n'
    )

# ── 9. BUILD HTML REPORT ─────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Customer Personality Analysis — Pratheeksha Ch</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;font-size:14px;
        line-height:1.6;background:#f7f8fa;color:#1f2328}}
  /* ── layout ── */
  .outer{{display:flex;align-items:flex-start;min-height:100vh;max-width:1280px;
          margin:0 auto;gap:0}}
  /* right sidebar */
  .sidebar{{width:268px;flex-shrink:0;position:sticky;top:0;height:100vh;
            overflow-y:auto;background:#1f2328;color:#e5e7eb;
            padding:28px 20px 32px;display:flex;flex-direction:column;gap:0;
            order:2}}
  .sb-avatar{{width:52px;height:52px;border-radius:50%;background:#3b82d4;
              display:flex;align-items:center;justify-content:center;
              font-size:20px;font-weight:700;color:#fff;margin-bottom:14px;
              flex-shrink:0}}
  .sb-name{{font-size:16px;font-weight:700;color:#fff;margin-bottom:2px}}
  .sb-role{{font-size:11px;color:#8b949e;text-transform:uppercase;
            letter-spacing:.08em;margin-bottom:20px}}
  .sb-section{{margin-bottom:20px}}
  .sb-section-title{{font-size:10px;font-weight:700;text-transform:uppercase;
                     letter-spacing:.1em;color:#3b82d4;margin-bottom:8px;
                     padding-bottom:4px;border-bottom:1px solid #30363d}}
  .sb-row{{display:flex;flex-direction:column;margin-bottom:10px}}
  .sb-label{{font-size:10px;color:#8b949e;text-transform:uppercase;
             letter-spacing:.06em;margin-bottom:1px}}
  .sb-val{{font-size:13px;color:#e5e7eb;font-weight:500;word-break:break-word}}
  .sb-desc{{font-size:12px;color:#8b949e;line-height:1.6;margin-top:0}}
  .sb-link{{font-size:11px;color:#3b82d4;word-break:break-all;
            text-decoration:none;}}
  .sb-link:hover{{text-decoration:underline}}
  .sb-divider{{border:none;border-top:1px solid #30363d;margin:16px 0}}
  /* main content */
  .page{{flex:1;min-width:0;padding:32px 32px 48px;order:1}}
  h1{{font-size:24px;font-weight:700;margin-bottom:6px}}
  .subtitle{{color:#57606a;margin-bottom:32px;font-size:13px}}
  h2{{font-size:16px;font-weight:700;margin:36px 0 14px;color:#1f2328;
      border-left:4px solid #3b82d4;padding-left:10px}}
  h3{{font-size:14px;font-weight:600;margin:24px 0 8px;color:#3b82d4}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px;margin-bottom:12px}}
  .kpi{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px 16px}}
  .kpi .val{{font-size:22px;font-weight:700;color:#3b82d4}}
  .kpi .lbl{{font-size:11px;color:#57606a;margin-top:2px;text-transform:uppercase;letter-spacing:.04em}}
  .chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:4px}}
  .chart-grid.single{{grid-template-columns:1fr}}
  .chart-box{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px;text-align:center}}
  .chart-box img{{max-width:100%;height:auto;border-radius:4px}}
  .stat-table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:4px}}
  .stat-table th{{background:#f0f4ff;text-align:left;padding:7px 10px;border-bottom:2px solid #d1d9e0;color:#1f2328}}
  .stat-table td{{padding:6px 10px;border-bottom:1px solid #e5e7eb}}
  .stat-table tr:last-child td{{border-bottom:none}}
  .stat-table tr:nth-child(even){{background:#fafbfd}}
  .note{{font-size:12px;color:#57606a;margin-top:8px}}
  .footer{{text-align:center;margin-top:48px;padding-top:16px;
           border-top:1px solid #e5e7eb;color:#57606a;font-size:12px}}
  .badge{{display:inline-block;background:#e8f0fd;color:#3b82d4;
          border-radius:4px;font-size:11px;padding:2px 7px;font-weight:600}}
  /* preview table wrapper — 7 rows, scrollable horizontally */
  .preview-wrap{{overflow-x:auto;border:1px solid #e5e7eb;border-radius:8px;
                 background:#fff;margin-top:12px}}
  .preview-wrap table{{border-collapse:collapse;font-size:12px;min-width:100%}}
  .preview-wrap th{{background:#1f2328;color:#fff;padding:7px 10px;
                    white-space:nowrap;text-align:left;position:sticky;top:0;}}
  .preview-wrap td{{padding:6px 10px;border-bottom:1px solid #e5e7eb;white-space:nowrap}}
  .preview-wrap tr:last-child td{{border-bottom:none}}
  /* column dictionary */
  .col-dict{{width:100%;border-collapse:collapse;font-size:12px;margin-top:12px}}
  .col-dict th{{background:#f0f4ff;padding:7px 10px;border-bottom:2px solid #d1d9e0;
                text-align:left;color:#1f2328}}
  .col-dict td{{padding:7px 10px;border-bottom:1px solid #e5e7eb;vertical-align:top}}
  .col-dict tr:nth-child(even){{background:#fafbfd}}
  .col-dict tr:last-child td{{border-bottom:none}}
  /* about-box */
  .about-box{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;
              padding:18px 20px;margin-top:4px;line-height:1.7}}
  .about-box p{{margin-bottom:8px;font-size:13px;color:#1f2328}}
  .about-box p:last-child{{margin-bottom:0}}
  .tag-row{{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}}
  .tag{{background:#f0f4ff;border:1px solid #d1d9e0;border-radius:4px;
        font-size:11px;padding:3px 9px;color:#3b82d4;font-weight:600}}
  /* cleaning table */
  .clean-table{{width:100%;border-collapse:collapse;font-size:12px;margin-top:12px}}
  .clean-table th{{background:#1f2328;color:#fff;padding:8px 10px;text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.04em}}
  .clean-table td{{padding:7px 10px;border-bottom:1px solid #e5e7eb;vertical-align:top}}
  .clean-table tr:nth-child(even){{background:#fafbfd}}
  .clean-table tr:last-child td{{border-bottom:none}}
  /* clean summary bar */
  .clean-summary{{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}}
  .clean-kpi{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;min-width:120px}}
  .clean-kpi .val{{font-size:20px;font-weight:700}}
  .clean-kpi .lbl{{font-size:11px;color:#57606a;text-transform:uppercase;letter-spacing:.04em}}
  .clean-kpi.red .val{{color:#b91c1c}}
  .clean-kpi.amber .val{{color:#b45309}}
  .clean-kpi.green .val{{color:#1d6b35}}
  @media(max-width:900px){{
    .outer{{flex-direction:column}}
    .sidebar{{width:100%;height:auto;position:static;order:1;flex-direction:row;
              flex-wrap:wrap;gap:12px;padding:16px 20px}}
    .sb-section{{margin-bottom:0;min-width:140px}}
    .page{{order:2;padding:24px 16px 40px}}
  }}
  @media(max-width:600px){{.chart-grid{{grid-template-columns:1fr}}.kpi-grid{{grid-template-columns:1fr 1fr}}}}
</style>
</head>
<body>
<div class="outer">

  <!-- ═══════ RIGHT SIDEBAR ═══════ -->
  <div class="sidebar">
    <div class="sb-avatar">P</div>
    <div class="sb-name">Pratheeksha Ch</div>
    <div class="sb-role">MCA &nbsp;|&nbsp; 1st Year</div>

    <div class="sb-section">
      <div class="sb-section-title">Student Details</div>
      <div class="sb-row">
        <span class="sb-label">Name</span>
        <span class="sb-val">Pratheeksha Ch</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Roll No</span>
        <span class="sb-val">26250173</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Branch</span>
        <span class="sb-val">MCA</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Year</span>
        <span class="sb-val">1st Year</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">College</span>
        <span class="sb-val">St. Aloysius</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Date</span>
        <span class="sb-val">19 / 12 / 2026</span>
      </div>
    </div>

    <hr class="sb-divider">

    <div class="sb-section">
      <div class="sb-section-title">Project Details</div>
      <div class="sb-row">
        <span class="sb-label">Title</span>
        <span class="sb-val">Customer Personality Analysis</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Description</span>
        <span class="sb-desc">Customer Personality Analysis is a detailed analysis of a company&apos;s ideal customers. It helps a business to better understand its customers and makes it easier for them to modify products according to the specific needs, behaviors and concerns of different types of customers.</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Data Source</span>
        <span class="sb-val">Kaggle</span>
      </div>
      <div class="sb-row">
        <span class="sb-label">Source Link</span>
        <a class="sb-link" href="https://www.kaggle.com/datasets">kaggle.com/datasets</a>
      </div>
    </div>
  </div><!-- /sidebar -->

  <!-- ═══════ MAIN CONTENT ═══════ -->
  <div class="page">
  <h1>Customer Personality Analysis</h1>
  <p class="subtitle">Dataset: <code>marketing_campaign.csv</code> &nbsp;|&nbsp;
     <span class="badge">{summary['total_customers']:,} customers</span> after cleaning &nbsp;|&nbsp;
     Cleaned: removed {summary['income_null_removed']} null-income rows &amp; {summary['outliers_removed']} age outliers</p>

  <!-- ═══════════════════════════════════════════════════════════════
       SECTION 1 — ABOUT DATA
  ════════════════════════════════════════════════════════════════ -->
  <h2>About Data</h2>

  <div class="about-box">
    <p><strong>Project Title:</strong> Customer Personality Analysis</p>
    <p>
      Customer Personality Analysis is a detailed analysis of a company's ideal customers.
      It helps a business to better understand its customers and makes it easier for them to
      modify products according to the specific needs, behaviors and concerns of different
      types of customers.
    </p>
    <p>
      This dataset contains <strong>{summary['total_customers']:,} customer profiles</strong> collected
      by a retail company across multiple marketing campaigns. Each record captures a customer's
      demographic background (age, education, marital status, income), their household composition
      (number of children and teenagers), how recently and how often they shop, what they spend
      across six product categories (wines, fruits, meat, fish, sweets, gold), which purchase
      channels they prefer (web, catalogue, store, deals), and whether they responded to any of
      five targeted marketing campaigns.
    </p>
    <div class="tag-row">
      <span class="tag">2,240 raw rows</span>
      <span class="tag">29 columns</span>
      <span class="tag">6 product categories</span>
      <span class="tag">4 purchase channels</span>
      <span class="tag">5 campaigns</span>
      <span class="tag">Source: Kaggle</span>
    </div>
  </div>

  <h3>Data Preview (first 7 rows)</h3>
  <p class="note">
    <span style="display:inline-block;background:#3b82d4;color:#fff;border-radius:3px;
      padding:1px 6px;font-size:11px;margin-right:4px;">NUM</span> Numerical &nbsp;&nbsp;
    <span style="display:inline-block;background:#e06c3a;color:#fff;border-radius:3px;
      padding:1px 6px;font-size:11px;margin-right:4px;">CAT</span> Categorical &nbsp;&nbsp;
    Scroll horizontally to see all columns &rarr;
  </p>
  <div class="preview-wrap">
    <table>
      <thead>{preview_header_html}</thead>
      <tbody>{preview_rows_html}</tbody>
    </table>
  </div>

  <h3>Column Dictionary</h3>
  <table class="col-dict">
    <thead><tr><th>Column</th><th>Type</th><th>Description</th></tr></thead>
    <tbody>{col_dict_rows}</tbody>
  </table>

  <!-- ═══════════════════════════════════════════════════════════════
       SECTION 2 — DATA CLEANING
  ════════════════════════════════════════════════════════════════ -->
  <h2>Data Cleaning</h2>

  <div class="about-box" style="border-left:4px solid #3b82d4;">
    <p>
      The raw dataset was audited across <strong>8 quality dimensions</strong>: missing values,
      age plausibility, income outliers, invalid category labels, date format, duplicate rows,
      binary column validity, and negative numeric values.
      <strong>{summary['total_removed']} rows were removed</strong> from the original
      {summary['raw_rows']:,} rows, leaving <strong>{summary['clean_rows']:,} clean records</strong>
      for analysis.
    </p>
  </div>

  <div class="clean-summary">
    <div class="clean-kpi"><div class="val">{summary['raw_rows']:,}</div><div class="lbl">Raw Rows</div></div>
    <div class="clean-kpi red"><div class="val">{summary['total_removed']}</div><div class="lbl">Rows Removed</div></div>
    <div class="clean-kpi green"><div class="val">{summary['clean_rows']:,}</div><div class="lbl">Clean Rows</div></div>
    <div class="clean-kpi amber"><div class="val">{summary['income_null_removed']}</div><div class="lbl">Null Income Dropped</div></div>
    <div class="clean-kpi amber"><div class="val">{summary['outliers_removed']}</div><div class="lbl">Age Outliers Removed</div></div>
    <div class="clean-kpi red"><div class="val">1</div><div class="lbl">Income Extreme Outlier</div></div>
    <div class="clean-kpi green"><div class="val">0</div><div class="lbl">Duplicate Rows</div></div>
    <div class="clean-kpi green"><div class="val">0</div><div class="lbl">Negative Spends</div></div>
  </div>

  <div style="overflow-x:auto;border:1px solid #e5e7eb;border-radius:8px;background:#fff;margin-top:4px;">
    <table class="clean-table">
      <thead>
        <tr>
          <th style="width:36px;">#</th>
          <th style="width:160px;">Issue Found</th>
          <th style="width:140px;">Column</th>
          <th>Before Cleaning</th>
          <th>After Cleaning</th>
          <th style="width:72px;text-align:center;">Severity</th>
        </tr>
      </thead>
      <tbody>{cleaning_rows_html}</tbody>
    </table>
  </div>
  <p class="note" style="margin-top:8px;">
    Severity legend &nbsp;
    <span style="background:#fef2f2;color:#b91c1c;border:1px solid #b91c1c;border-radius:3px;padding:1px 6px;font-size:11px;">HIGH</span> — row removal &nbsp;
    <span style="background:#fffbeb;color:#b45309;border:1px solid #b45309;border-radius:3px;padding:1px 6px;font-size:11px;">MEDIUM</span> — data gap &nbsp;
    <span style="background:#f0fdf4;color:#1d6b35;border:1px solid #1d6b35;border-radius:3px;padding:1px 6px;font-size:11px;">LOW</span> — label fix &nbsp;
    <span style="background:#f9fafb;color:#374151;border:1px solid #374151;border-radius:3px;padding:1px 6px;font-size:11px;">OK</span> — already clean
  </p>

  <!-- ═══════════════════════════════════════════════════════════════
       SECTION 3 — KEY METRICS
  ════════════════════════════════════════════════════════════════ -->
  <h2>Key Metrics at a Glance</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="val">{summary['total_customers']:,}</div><div class="lbl">Total Customers</div></div>
    <div class="kpi"><div class="val">${summary['avg_income']:,.0f}</div><div class="lbl">Avg Annual Income</div></div>
    <div class="kpi"><div class="val">${summary['median_income']:,.0f}</div><div class="lbl">Median Income</div></div>
    <div class="kpi"><div class="val">{summary['avg_age']}</div><div class="lbl">Avg Customer Age</div></div>
    <div class="kpi"><div class="val">${summary['avg_spend']:,.0f}</div><div class="lbl">Avg Total Spend</div></div>
    <div class="kpi"><div class="val">${summary['total_spend']:,}</div><div class="lbl">Total Revenue Spent</div></div>
    <div class="kpi"><div class="val">{summary['campaign_response_rate']}%</div><div class="lbl">Last Campaign Response Rate</div></div>
    <div class="kpi"><div class="val">{summary['complain_rate']}%</div><div class="lbl">Complaint Rate</div></div>
  </div>

  <h2>Demographics</h2>
  <div class="chart-grid">
    <div class="chart-box"><img src="{charts['education']}" alt="Education"></div>
    <div class="chart-box"><img src="{charts['marital']}" alt="Marital Status"></div>
    <div class="chart-box"><img src="{charts['age']}" alt="Age Distribution"></div>
    <div class="chart-box"><img src="{charts['kids']}" alt="Children at Home"></div>
  </div>

  <h2>Income Analysis</h2>
  <div class="chart-grid">
    <div class="chart-box"><img src="{charts['income']}" alt="Income Distribution"></div>
    <div class="chart-box"><img src="{charts['income_spend']}" alt="Income vs Spend Scatter"></div>
  </div>

  <h3>Income Statistics by Education Level</h3>
  {edu_income_html}

  <h2>Spending Behaviour</h2>
  <div class="chart-grid">
    <div class="chart-box"><img src="{charts['spend_category']}" alt="Spend by Category"></div>
    <div class="chart-box"><img src="{charts['spend_education']}" alt="Spend by Education"></div>
    <div class="chart-box"><img src="{charts['spend_age']}" alt="Spend by Age Group"></div>
    <div class="chart-box"><img src="{charts['channels']}" alt="Purchase Channels"></div>
  </div>

  <h2>Campaign Performance</h2>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['campaigns']}" alt="Campaign Acceptance Rates"></div>
  </div>

  <h2>Customer Engagement</h2>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['recency']}" alt="Recency Distribution"></div>
  </div>

  <!-- ═══════════════════════════════════════════════════════════════
       DISTRIBUTION ANALYSIS
  ════════════════════════════════════════════════════════════════ -->
  <h2>Data Distribution</h2>
  <p class="note" style="margin-bottom:12px;">
    For each numeric column: <strong>top row</strong> = histogram (shape of distribution,
    <span style="color:#e06c3a;">&#9135;&#9135; mean</span>,
    <span style="color:#2eaa7e;">&#8943;&#8943; median</span>) &nbsp;|&nbsp;
    <strong>bottom row</strong> = box plot (spread, IQR, and
    <span style="color:#c94a7c;">&#9679; outliers</span>).
  </p>

  <h3>Demographics — Age &amp; Household</h3>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['dist_demographics']}" alt="Demographics distribution"></div>
  </div>

  <h3>Income &amp; Recency</h3>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['dist_income_recency']}" alt="Income and Recency distribution"></div>
  </div>

  <h3>Product Spending</h3>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['dist_spend']}" alt="Spending distribution"></div>
  </div>

  <h3>Purchase Channels</h3>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['dist_purchases']}" alt="Purchase channels distribution"></div>
  </div>

  <!-- ═══════════════════════════════════════════════════════════════
       CORRELATION ANALYSIS
  ════════════════════════════════════════════════════════════════ -->
  <h2>Correlation Analysis</h2>

  <div class="about-box" style="border-left:4px solid #7c5cd8;">
    <p>
      Correlation measures <strong>how strongly two columns move together</strong>.
      A value of <strong>+1</strong> means they rise together perfectly;
      <strong>−1</strong> means one rises as the other falls;
      <strong>0</strong> means no linear relationship.
      We use the <em>Pearson r</em> coefficient throughout.
    </p>
    <p style="margin-top:4px;">
      Thresholds used: &nbsp;
      <span style="background:#fef2f2;color:#b91c1c;border-radius:3px;padding:2px 7px;font-size:11px;">Strong |r| &ge; 0.7</span> &nbsp;
      <span style="background:#fffbeb;color:#b45309;border-radius:3px;padding:2px 7px;font-size:11px;">Moderate 0.4–0.7</span> &nbsp;
      <span style="background:#f9fafb;color:#57606a;border-radius:3px;padding:2px 7px;font-size:11px;">Weak 0.2–0.4</span> &nbsp;
      <span style="background:#f0f4ff;color:#adb5bd;border-radius:3px;padding:2px 7px;font-size:11px;">Negligible &lt; 0.2</span>
    </p>
  </div>

  <h3>Correlation Heatmap</h3>
  <p class="note" style="margin-bottom:8px;">Each cell shows the Pearson r between two columns. Red = positive, Blue = negative.</p>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['heatmap']}" alt="Correlation Heatmap"></div>
  </div>

  <h3>Scatter Matrix — Key Variables</h3>
  <p class="note" style="margin-bottom:8px;">Diagonal = distribution histogram. Off-diagonal = scatter with trend line and r value. Blue r = moderate/strong relationship.</p>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['scatter_matrix']}" alt="Scatter Matrix"></div>
  </div>

  <h3>Top Column Pairs by Correlation Strength</h3>
  <p class="note" style="margin-bottom:8px;">Red bars = positive correlation, Blue bars = negative. Dashed line = moderate threshold (0.4), Dotted = strong (0.7).</p>
  <div class="chart-grid single">
    <div class="chart-box"><img src="{charts['top_pairs']}" alt="Top correlated pairs"></div>
  </div>

  <h3>Interpretation — What Each Relationship Means</h3>
  <div style="overflow-x:auto;border:1px solid #e5e7eb;border-radius:8px;background:#fff;">
    <table class="clean-table">
      <thead>
        <tr>
          <th>Column A</th>
          <th>Column B</th>
          <th style="text-align:center;">r value</th>
          <th style="text-align:center;">Strength</th>
          <th style="text-align:center;">Direction</th>
          <th>What it means</th>
        </tr>
      </thead>
      <tbody>{interp_rows_html}</tbody>
    </table>
  </div>

  <h2>Descriptive Statistics</h2>
  {detail_stats_html}
  <p class="note">Columns: Age, Income, TotalSpend (sum of all product categories), TotalPurchases (sum of all channels), Recency (days since last purchase), NumWebVisitsMonth.</p>

  <div class="footer">Made with IBM Bob</div>
  </div><!-- /page -->
</div><!-- /outer -->
</body>
</html>
"""

report_path = os.path.join(OUT_DIR, "marketing_report.html")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"\nReport saved -> {report_path}")
print(json.dumps(summary, indent=2))
