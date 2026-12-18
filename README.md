# Customer Personality Analysis

> A comprehensive data analysis project on customer behavior and marketing campaign effectiveness.

---

## 📋 Project Details

| Field | Details |
|-------|---------|
| **Name** | Pratheeksha Ch |
| **Roll No** | 26250173 |
| **Branch** | MCA |
| **Year** | 1st Year |
| **College** | St. Aloysius |
| **Date** | 19 / 12 / 2026 |

---

## 📌 Description

**Customer Personality Analysis** is a detailed analysis of a company's ideal customers. It helps a business to better understand its customers and makes it easier for them to modify products according to the specific needs, behaviors and concerns of different types of customers.

This project performs end-to-end data analysis on a marketing campaign dataset — from raw data loading and cleaning, through statistical exploration, distribution analysis, and correlation study — and presents all findings in a fully self-contained interactive HTML report.

---

## 📂 Repository Structure

```
ibm-project/
│
├── marketing_campaign.csv   # Raw dataset (from Kaggle)
├── analyze.py               # Main Python analysis script
├── audit.py                 # Standalone data quality audit script
├── marketing_report.html    # Generated HTML report (open in browser)
└── README.md                # This file
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Source** | [Kaggle — Marketing Campaign Dataset](https://www.kaggle.com/datasets) |
| **Raw Rows** | 2,240 |
| **Columns** | 29 |
| **Clean Rows** | 2,212 (after cleaning) |

### Column Groups

| Group | Columns |
|-------|---------|
| Demographics | `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome` |
| Enrollment | `Dt_Customer`, `Recency` |
| Spending (2 years) | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` |
| Purchase Channels | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases` |
| Web Activity | `NumWebVisitsMonth` |
| Campaigns | `AcceptedCmp1–5`, `Response` |
| Other | `Complain`, `Z_CostContact`, `Z_Revenue` |

---

## 🛠️ How It Works

The entire analysis is driven by **`analyze.py`**. It:

1. **Loads** the raw CSV
2. **Cleans** the data (8 quality checks — see below)
3. **Generates** 15+ charts using `matplotlib`
4. **Embeds** all charts as base64 PNG into a single self-contained HTML file
5. **Writes** `marketing_report.html` — open it in any browser, no server needed

---

## 🧹 Data Cleaning Steps

| # | Issue | Column | Action |
|---|-------|--------|--------|
| 1 | Missing values | `Income` | Dropped 24 rows with null Income |
| 2 | Implausible age outliers | `Year_Birth` | Removed 3 customers born before 1930 (age > 94) |
| 3 | Extreme income outlier | `Income` | Removed 1 record with Income = $666,666 (beyond Q3+3×IQR) |
| 4 | Invalid category labels | `Marital_Status` | Re-labelled `Absurd`, `YOLO`, `Alone` → `Single` |
| 5 | Date stored as string | `Dt_Customer` | Parsed to `datetime` (DD-MM-YYYY format) |
| 6 | Duplicate rows | All | Checked — none found |
| 7 | Binary column validity | Campaign columns | Checked — all values are 0 or 1 |
| 8 | Negative values | Spend / purchase cols | Checked — no negatives found |

**Net result:** 2,240 raw rows → **2,212 clean rows** (28 removed)

---

## 📈 Report Sections

The generated `marketing_report.html` contains:

1. **About Data** — Project description, 7-row color-coded data preview, column dictionary
2. **Data Cleaning** — Before/after table for all 8 quality checks with severity badges
3. **Key Metrics** — 8 KPI cards (avg income, avg spend, response rate, etc.)
4. **Demographics** — Education, marital status, age distribution, children at home
5. **Income Analysis** — Income histogram, income vs. spend scatter with trend line
6. **Spending Behaviour** — Spend by product category, education, age group
7. **Campaign Performance** — Acceptance rates across all 5 campaigns
8. **Customer Engagement** — Recency distribution
9. **Data Distribution** — Histograms + box plots for every numeric column
10. **Correlation Analysis** — Heatmap, 5×5 scatter matrix, top-pairs ranked bar chart, interpretation table
11. **Descriptive Statistics** — Full describe() output

---

## ⚙️ Setup & Usage

### Prerequisites

- Python 3.8+
- pip

### Install dependencies

```bash
pip install pandas numpy matplotlib
```

### Run the analysis

```bash
python analyze.py
```

This generates `marketing_report.html` in the same folder.

### Run the data audit only

```bash
python audit.py
```

Prints a detailed quality report to the console (no HTML generated).

### View the report

Open `marketing_report.html` in any web browser — **no server or internet connection required**.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `pandas` | Data loading, cleaning, aggregation |
| `numpy` | Numerical operations, correlation, trend lines |
| `matplotlib` | All chart generation (histograms, box plots, scatter, bar, pie, heatmap) |

All charts are rendered server-side by Python and embedded as base64 images — the HTML report has **zero external dependencies**.

---

## 🔑 Key Findings

- **Income strongly drives spending** (r = +0.79) — higher-income customers spend significantly more
- **Wines dominate spending** — the largest product category by total revenue
- **Store purchases are most popular** — ahead of web, catalog, and deals
- **Campaign 1 had the highest acceptance rate** among all 5 campaigns
- **Age distribution** is roughly normal, centered around 55 years
- **Income is right-skewed** — a small number of high earners pull the mean above the median

---

## 📄 License

This project is submitted as an academic assignment.  
Dataset sourced from [Kaggle](https://www.kaggle.com/datasets) for educational purposes.

---

*Made with ❤️ and IBM Bob*
