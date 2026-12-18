"""
Full data quality audit for marketing_campaign.csv
Prints a detailed JSON-ready report covering every cleaning concern.
"""
import pandas as pd
import numpy as np
import json, os

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "marketing_campaign.csv")
df = pd.read_csv(FILE, sep="\t")

print(f"=== RAW SHAPE: {df.shape[0]} rows x {df.shape[1]} columns ===\n")

# ── 1. Missing values ─────────────────────────────────────────────────────────
null_counts = df.isnull().sum()
print("--- NULL COUNTS ---")
print(null_counts[null_counts > 0].to_string())
print()

# ── 2. Duplicate rows ─────────────────────────────────────────────────────────
n_dupes = df.duplicated().sum()
print(f"--- DUPLICATE ROWS: {n_dupes} ---\n")

# ── 3. Duplicate IDs ─────────────────────────────────────────────────────────
n_dup_ids = df["ID"].duplicated().sum()
print(f"--- DUPLICATE IDs: {n_dup_ids} ---\n")

# ── 4. Year_Birth / Age outliers ─────────────────────────────────────────────
print("--- YEAR_BIRTH stats ---")
print(df["Year_Birth"].describe())
extreme_birth = df[df["Year_Birth"] < 1930]
print(f"\nRows with Year_Birth < 1930 (age > 94):\n{extreme_birth[['ID','Year_Birth','Marital_Status','Income']].to_string()}\n")

# ── 5. Income outliers ────────────────────────────────────────────────────────
print("--- INCOME stats ---")
print(df["Income"].describe())
q1  = df["Income"].quantile(0.25)
q3  = df["Income"].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 3 * iqr   # extreme outlier fence (3×IQR)
income_outliers = df[df["Income"] > upper_fence]
print(f"\nIncome extreme outliers (> Q3+3×IQR = {upper_fence:,.0f}): {len(income_outliers)} row(s)")
if not income_outliers.empty:
    print(income_outliers[["ID","Income"]].to_string())
print()

# ── 6. Marital_Status invalid categories ─────────────────────────────────────
print("--- MARITAL_STATUS value counts ---")
print(df["Marital_Status"].value_counts().to_string())
print()

# ── 7. Education invalid categories ──────────────────────────────────────────
print("--- EDUCATION value counts ---")
print(df["Education"].value_counts().to_string())
print()

# ── 8. Binary columns: should only be 0 or 1 ─────────────────────────────────
binary_cols = ["AcceptedCmp1","AcceptedCmp2","AcceptedCmp3","AcceptedCmp4",
               "AcceptedCmp5","Complain","Response"]
print("--- BINARY COLUMN RANGES ---")
for c in binary_cols:
    vals = df[c].unique()
    ok = set(vals).issubset({0,1})
    print(f"  {c}: unique={sorted(vals)}  OK={ok}")
print()

# ── 9. Z_CostContact and Z_Revenue (should be fixed/constant) ─────────────────
print("--- Z_CostContact unique:", df["Z_CostContact"].unique(), "---")
print("--- Z_Revenue unique:",     df["Z_Revenue"].unique(),     "---\n")

# ── 10. Recency range (0–99) ──────────────────────────────────────────────────
print(f"--- RECENCY range: {df['Recency'].min()} – {df['Recency'].max()} ---\n")

# ── 11. Negative values in spend / purchase cols ──────────────────────────────
spend_cols = ["MntWines","MntFruits","MntMeatProducts","MntFishProducts",
              "MntSweetProducts","MntGoldProds",
              "NumDealsPurchases","NumWebPurchases","NumCatalogPurchases","NumStorePurchases"]
print("--- NEGATIVE VALUES IN SPEND/PURCHASE COLS ---")
for c in spend_cols:
    n_neg = (df[c] < 0).sum()
    if n_neg:
        print(f"  {c}: {n_neg} negative")
    else:
        print(f"  {c}: OK (min={df[c].min()})")
print()

# ── 12. Dt_Customer parse check ───────────────────────────────────────────────
try:
    dates = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    bad_dates = dates.isnull().sum()
    print(f"--- DT_CUSTOMER: parsed OK, bad dates={bad_dates}, range={dates.min().date()} to {dates.max().date()} ---\n")
except Exception as e:
    print(f"--- DT_CUSTOMER parse error: {e} ---\n")

# ── 13. NumWebVisitsMonth range ───────────────────────────────────────────────
print(f"--- NUM_WEB_VISITS_MONTH range: {df['NumWebVisitsMonth'].min()} – {df['NumWebVisitsMonth'].max()} ---\n")

# ── 14. Absurd Marital status rows detail ────────────────────────────────────
absurd = df[df["Marital_Status"].isin(["Absurd", "YOLO"])]
print(f"--- ABSURD/YOLO MARITAL STATUS rows: {len(absurd)} ---")
if not absurd.empty:
    print(absurd[["ID","Marital_Status","Education","Income","Year_Birth"]].to_string())
print()

# ── 15. Summary ───────────────────────────────────────────────────────────────
print("=" * 60)
print("SUMMARY")
print("=" * 60)
issues = {
    "missing_income": int(df["Income"].isnull().sum()),
    "missing_other": int(null_counts.drop("Income").sum()),
    "duplicate_rows": int(n_dupes),
    "duplicate_ids": int(n_dup_ids),
    "age_outliers_born_before_1930": int(len(extreme_birth)),
    "income_extreme_outliers_3iqr": int(len(income_outliers)),
    "absurd_yolo_marital_rows": int(len(absurd)),
    "binary_cols_all_valid": all(set(df[c].unique()).issubset({0,1}) for c in binary_cols),
    "z_cost_constant": bool(df["Z_CostContact"].nunique() == 1),
    "z_revenue_constant": bool(df["Z_Revenue"].nunique() == 1),
    "negative_spend_values": int(sum((df[c] < 0).sum() for c in spend_cols)),
}
print(json.dumps(issues, indent=2))
