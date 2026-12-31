# -*- coding: utf-8 -*-
"""
Task B - Exploratory Data Analysis (Week 3)
============================================
Loads the cleaned Parquet datasets and produces:
  - summary statistics  -> reports/week3_eda_summary.txt
  - charts              -> output/eda_charts/*.png

Favorita and Walmart are analysed COMPLETELY SEPARATELY.
All numbers in the report are computed from the real data - nothing is
invented. Correlation is described as correlation only (not causation).

Run from the project root:
    python scripts/04_eda_analysis.py
"""

import os
import matplotlib
matplotlib.use("Agg")  # headless backend - no display needed
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PARQ = {
    "favorita": os.path.join(PROJECT_ROOT, "output", "favorita_clean.parquet"),
    "walmart": os.path.join(PROJECT_ROOT, "output", "walmart_clean.parquet"),
}
CHART_DIR = os.path.join(PROJECT_ROOT, "output", "eda_charts")
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "week3_eda_summary.txt")

LINES = []


def log(msg=""):
    print(msg, flush=True)
    LINES.append(msg)


def chart(name, title, xlabel, ylabel):
    """Standard chart formatting: title + labelled axes."""
    plt.title(title, fontsize=13)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, name), dpi=150)
    plt.close()
    log(f"  chart -> output/eda_charts/{name}")


# =============================================================================
# FAVORITA EDA
# =============================================================================
def eda_favorita():
    log("\n" + "#" * 78)
    log("FAVORITA - EXPLORATORY DATA ANALYSIS")
    log("#" * 78)

    df = pd.read_parquet(OUT_PARQ["favorita"])
    df["date"] = pd.to_datetime(df["date"])
    log(f"Rows loaded: {len(df):,}")
    log(f"Columns    : {', '.join(df.columns)}")
    log(f"Date range : {df['date'].min().date()} -> {df['date'].max().date()}")

    # ---- overall sales ----
    total_sales = df["sales"].sum()
    log(f"\nTotal sales (all stores/families/days): {total_sales:,.0f}")
    log(f"Mean daily sales : {df.groupby('date')['sales'].sum().mean():,.0f}")
    log(f"Median daily sales: {df.groupby('date')['sales'].sum().median():,.0f}")

    daily = df.groupby("date")["sales"].sum().rename("daily_sales")

    # 1. daily trend
    plt.figure(figsize=(12, 4))
    daily.plot()
    chart("fav_01_daily_sales_trend.png",
          "Favorita - Total Daily Sales (all stores & families)",
          "Date", "Total sales")

    # 2. monthly totals - highest / lowest periods
    monthly = daily.resample("MS").sum()
    plt.figure(figsize=(12, 4))
    monthly.plot(kind="bar")
    chart("fav_02_monthly_sales.png",
          "Favorita - Total Monthly Sales", "Month", "Total sales")

    best_m = monthly.idxmax().strftime("%Y-%m")
    worst_m = monthly.idxmin().strftime("%Y-%m")
    log(f"Highest-sales month : {best_m} ({monthly.max():,.0f})")
    log(f"Lowest-sales month  : {worst_m} ({monthly.min():,.0f})")

    top5_days = daily.nlargest(5)
    bot5_days = daily.nsmallest(5)
    log("Top 5 sales days   : " +
        ", ".join(f"{d.date()}={v:,.0f}" for d, v in top5_days.items()))
    log("Bottom 5 sales days: " +
        ", ".join(f"{d.date()}={v:,.0f}" for d, v in bot5_days.items()))

    # 3. sales by store
    by_store = df.groupby("store_nbr")["sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    by_store.head(15).plot(kind="bar")
    chart("fav_03_sales_by_store.png",
          "Favorita - Total Sales by Store (top 15)",
          "store_nbr", "Total sales")
    log(f"Best store  : {by_store.idxmax()} ({by_store.max():,.0f})")
    log(f"Worst store : {by_store.idxmin()} ({by_store.min():,.0f})")

    # 4. sales by family
    by_family = df.groupby("family")["sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    by_family.head(12).plot(kind="barh")
    plt.gca().invert_yaxis()
    chart("fav_04_sales_by_family.png",
          "Favorita - Total Sales by Product Family (top 12)",
          "Total sales", "Product family")
    log(f"Top family    : {by_family.index[0]} ({by_family.iloc[0]:,.0f})")
    log(f"Lowest family : {by_family.index[-1]} ({by_family.iloc[-1]:,.0f})")

    # 5. holiday vs non-holiday (daily totals)
    hol = daily.groupby(df.groupby("date")["is_holiday"].first()).mean()
    log(f"\nHoliday analysis (avg daily total sales):")
    log(f"  Holiday days    : {int(df.groupby('date')['is_holiday'].first().sum())} days, "
        f"avg {hol.get(1, float('nan')):,.0f}")
    log(f"  Non-holiday days: avg {hol.get(0, float('nan')):,.0f}")
    plt.figure(figsize=(6, 4))
    pd.Series({"Holiday": hol.get(1, 0), "Non-holiday": hol.get(0, 0)}).plot(kind="bar")
    chart("fav_05_holiday_vs_normal.png",
          "Favorita - Avg Daily Sales: Holiday vs Non-Holiday",
          "Day type", "Avg daily sales")

    # 6. promotion effect
    promo = df.groupby("onpromotion")["sales"].mean()
    log(f"\nPromotion (avg sales per store-family-day):")
    log(f"  onpromotion=1 : {promo.get(1, float('nan')):,.2f}")
    log(f"  onpromotion=0 : {promo.get(0, float('nan')):,.2f}")
    plt.figure(figsize=(6, 4))
    promo.plot(kind="bar")
    chart("fav_06_promotion_effect.png",
          "Favorita - Avg Sales: On Promotion vs Not",
          "onpromotion", "Avg sales")

    # 7. day-of-week pattern
    dow = df.groupby("day_of_week")["sales"].mean()
    names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    dow.index = [names[i - 1] for i in dow.index]
    plt.figure(figsize=(8, 4))
    dow.plot(kind="bar")
    chart("fav_07_day_of_week.png",
          "Favorita - Avg Sales by Day of Week",
          "Day of week", "Avg sales")
    log("\nAvg sales by day of week: " +
        ", ".join(f"{d}={v:,.0f}" for d, v in dow.items()))

    # 8. oil price vs sales (daily aggregates, correlation only)
    oil_daily = (df.groupby("date")
                 .agg(sales=("sales", "sum"), oil=("dcoilwtico", "first"))
                 .dropna())
    corr = oil_daily["sales"].corr(oil_daily["oil"])
    log(f"\nOil price vs daily sales: Pearson correlation = {corr:.4f} "
        f"(correlation only - NOT proof of causation)")
    plt.figure(figsize=(8, 5))
    plt.scatter(oil_daily["oil"], oil_daily["sales"], s=8, alpha=0.4)
    chart("fav_08_oil_vs_sales.png",
          f"Favorita - Daily Sales vs Oil Price (r={corr:.3f})",
          "Oil price (dcoilwtico)", "Total daily sales")

    # 9. transactions vs sales
    tr = df.dropna(subset=["transactions"])
    tr_daily = tr.groupby("date").agg(sales=("sales", "sum"),
                                      transactions=("transactions", "sum"))
    corr_t = tr_daily["sales"].corr(tr_daily["transactions"])
    log(f"Transactions vs daily sales: Pearson correlation = {corr_t:.4f} "
        f"(note: transactions data covers only part of the period/stores)")
    plt.figure(figsize=(8, 5))
    plt.scatter(tr_daily["transactions"], tr_daily["sales"], s=8, alpha=0.4)
    chart("fav_09_transactions_vs_sales.png",
          f"Favorita - Daily Sales vs Transactions (r={corr_t:.3f})",
          "Transactions", "Total daily sales")

    # 10. store types
    type_sales = df.groupby("type")["sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(6, 4))
    type_sales.plot(kind="bar")
    chart("fav_10_sales_by_store_type.png",
          "Favorita - Total Sales by Store Type",
          "Store type", "Total sales")
    log("\nSales by store type: " +
        ", ".join(f"{t}={v:,.0f}" for t, v in type_sales.items()))

    log(f"\nFAVORITA DONE - {len(df):,} rows analysed.")


# =============================================================================
# WALMART EDA
# =============================================================================
def eda_walmart():
    log("\n" + "#" * 78)
    log("WALMART - EXPLORATORY DATA ANALYSIS")
    log("#" * 78)

    df = pd.read_parquet(OUT_PARQ["walmart"])
    df["Date"] = pd.to_datetime(df["Date"])
    log(f"Rows loaded: {len(df):,}")
    log(f"Columns    : {', '.join(df.columns)}")
    log(f"Date range : {df['Date'].min().date()} -> {df['Date'].max().date()}")

    total_sales = df["Weekly_Sales"].sum()
    log(f"\nTotal weekly sales (all stores/depts): {total_sales:,.0f}")

    weekly = df.groupby("Date")["Weekly_Sales"].sum().rename("weekly_sales")

    # 1. weekly trend
    plt.figure(figsize=(12, 4))
    weekly.plot()
    chart("wal_01_weekly_sales_trend.png",
          "Walmart - Total Weekly Sales (all stores & departments)",
          "Week", "Total weekly sales")

    # 2. monthly totals
    monthly = weekly.resample("MS").sum()
    plt.figure(figsize=(12, 4))
    monthly.plot(kind="bar")
    chart("wal_02_monthly_sales.png",
          "Walmart - Total Monthly Sales", "Month", "Total sales")
    log(f"Highest-sales month : {monthly.idxmax().strftime('%Y-%m')} ({monthly.max():,.0f})")
    log(f"Lowest-sales month  : {monthly.idxmin().strftime('%Y-%m')} ({monthly.min():,.0f})")
    top5 = weekly.nlargest(5)
    bot5 = weekly.nsmallest(5)
    log("Top 5 weeks   : " +", ".join(f"{d.date()}={v:,.0f}" for d, v in top5.items()))
    log("Bottom 5 weeks: " + ", ".join(f"{d.date()}={v:,.0f}" for d, v in bot5.items()))

    # 3. sales by store
    by_store = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    by_store.head(15).plot(kind="bar")
    chart("wal_03_sales_by_store.png",
          "Walmart - Total Sales by Store (top 15)",
          "Store", "Total sales")
    log(f"Best store  : {by_store.idxmax()} ({by_store.max():,.0f})")
    log(f"Worst store : {by_store.idxmin()} ({by_store.min():,.0f})")

    # 4. sales by department
    by_dept = df.groupby("Dept")["Weekly_Sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    by_dept.head(15).plot(kind="barh")
    plt.gca().invert_yaxis()
    chart("wal_04_sales_by_dept.png",
          "Walmart - Total Sales by Department (top 15)",
          "Total sales", "Department")
    log(f"Top department    : Dept {by_dept.index[0]} ({by_dept.iloc[0]:,.0f})")
    log(f"Lowest department : Dept {by_dept.index[-1]} ({by_dept.iloc[-1]:,.0f})")

    # 5. holiday vs non-holiday
    hol_flag = df.groupby("Date")["IsHoliday"].first()
    hol_avg = weekly.groupby(hol_flag).mean()
    log(f"\nHoliday analysis (avg weekly total sales):")
    log(f"  Holiday weeks    : {int(hol_flag.sum())} weeks, avg {hol_avg.get(True, float('nan')):,.0f}")
    log(f"  Non-holiday weeks: avg {hol_avg.get(False, float('nan')):,.0f}")
    plt.figure(figsize=(6, 4))
    pd.Series({"Holiday": hol_avg.get(True, 0),
               "Non-holiday": hol_avg.get(False, 0)}).plot(kind="bar")
    chart("wal_05_holiday_vs_normal.png",
          "Walmart - Avg Weekly Sales: Holiday vs Non-Holiday",
          "Week type", "Avg weekly sales")

    # 6. markdown effect: weeks where ANY markdown > 0 vs none
    md_any = (df.assign(has_md=df[["MarkDown1", "MarkDown2", "MarkDown3",
                                   "MarkDown4", "MarkDown5"]]
                        .notna().any(axis=1))
              .groupby("Date")["has_md"].first())
    md_avg = weekly.groupby(md_any).mean()
    log(f"\nMarkdown weeks (any MarkDown > 0):")
    log(f"  With markdown    : {int(md_any.sum())} weeks, avg {md_avg.get(True, float('nan')):,.0f}")
    log(f"  Without markdown : avg {md_avg.get(False, float('nan')):,.0f}")
    plt.figure(figsize=(6, 4))
    pd.Series({"With markdown": md_avg.get(True, 0),
               "No markdown": md_avg.get(False, 0)}).plot(kind="bar")
    chart("wal_06_markdown_effect.png",
          "Walmart - Avg Weekly Sales: Markdown vs No Markdown",
          "Markdown", "Avg weekly sales")

    # 7. external features vs sales - correlation only
    ext = df.groupby("Date").agg(
        sales=("Weekly_Sales", "sum"),
        temp=("Temperature", "mean"),
        fuel=("Fuel_Price", "mean"),
        cpi=("CPI", "mean"),
        unemp=("Unemployment", "mean"))
    log("\nCorrelation of weekly total sales with external features "
        "(Pearson - correlation only, NOT causation):")
    cors = {}
    for col in ["temp", "fuel", "cpi", "unemp"]:
        cors[col] = ext["sales"].corr(ext[col])
        log(f"  {col:<6}: {cors[col]:+.4f}")
    pd.Series(cors).plot(kind="bar")
    chart("wal_07_external_correlations.png",
          "Walmart - Correlation: Weekly Sales vs External Features",
          "Feature", "Pearson correlation")

    # 8. markdown magnitude: avg weekly sales by total markdown amount.
    # Only ~51 of 143 weeks have any markdown, so quintiles are computed
    # over the markdown-positive weeks only (zero-markdown weeks would
    # collapse the bin edges).
    df["md_total"] = df[["MarkDown1", "MarkDown2", "MarkDown3",
                         "MarkDown4", "MarkDown5"]].sum(axis=1, min_count=1)
    md_weekly = df.groupby("Date").agg(sales=("Weekly_Sales", "sum"),
                                       md=("md_total", "sum"))
    md_pos = md_weekly[md_weekly["md"] > 0]
    md_pos = md_pos.copy()
    md_pos["md_bin"] = pd.qcut(md_pos["md"], 4,
                                labels=["Q1(low)", "Q2", "Q3", "Q4(high)"])
    md_bin_avg = md_pos.groupby("md_bin", observed=True)["sales"].mean()
    plt.figure(figsize=(8, 4))
    md_bin_avg.plot(kind="bar")
    chart("wal_08_sales_by_markdown_level.png",
          "Walmart - Avg Weekly Sales by Markdown Spend Quintile",
          "Markdown spend level", "Avg weekly sales")
    log(f"Markdown-positive weeks analysed: {len(md_pos)}")
    log("Avg weekly sales by markdown quartile (markdown weeks only): " +
        ", ".join(f"{k}={v:,.0f}" for k, v in md_bin_avg.items()))

    # 9. seasonality: average sales by week of year
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    seas = df.groupby("week_of_year")["Weekly_Sales"].mean()
    plt.figure(figsize=(12, 4))
    seas.plot()
    chart("wal_09_weekly_seasonality.png",
          "Walmart - Avg Sales by Week of Year (seasonality)",
          "Week of year", "Avg weekly sales")

    log(f"\nWALMART DONE - {len(df):,} rows analysed.")


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    eda_favorita()
    eda_walmart()

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES))
    print(f"\nEDA summary saved to: {REPORT_PATH}")
    print(f"Charts saved to: {CHART_DIR}")


if __name__ == "__main__":
    main()
