# -*- coding: utf-8 -*-
"""
Task C - BI-Ready Data Export (Week 3)
=======================================
Exports clean, aggregated tables for Power BI into output/bi_ready/.
Favorita and Walmart are exported SEPARATELY (never combined).

Outputs:
  output/bi_ready/favorita/*.csv
  output/bi_ready/walmart/*.csv
  reports/week3_bi_draft_notes.txt  (findings + dashboard layout notes)

Run from the project root:
    python scripts/05_prepare_bi_data.py
"""

import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = {
    "favorita": os.path.join(PROJECT_ROOT, "output", "favorita_clean.parquet"),
    "walmart": os.path.join(PROJECT_ROOT, "output", "walmart_clean.parquet"),
}
BI_DIR = os.path.join(PROJECT_ROOT, "output", "bi_ready")
NOTES_PATH = os.path.join(PROJECT_ROOT, "reports", "week3_bi_draft_notes.txt")

NOTES = []


def note(msg=""):
    print(msg, flush=True)
    NOTES.append(msg)


def save(df, dataset, name):
    path = os.path.join(BI_DIR, dataset, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    note(f"  wrote {path}  ({len(df):,} rows)")


# =============================================================================
def export_favorita():
    note("\n=== FAVORITA BI EXPORT ===")
    df = pd.read_parquet(OUT["favorita"])
    df["date"] = pd.to_datetime(df["date"])

    # 1. Daily sales trend (one row per date)
    daily = (df.groupby("date")
             .agg(total_sales=("sales", "sum"),
                  avg_transactions=("transactions", "mean"),
                  is_holiday=("is_holiday", "first"),
                  holiday_count=("holiday_count", "first"),
                  oil_price=("dcoilwtico", "first"),
                  promo_rows=("onpromotion", "sum"))
             .reset_index())
    daily["month"] = daily["date"].dt.to_period("M").astype(str)
    save(daily, "favorita", "fav_daily_sales.csv")

    # 2. Sales by store
    stores = (df.groupby(["store_nbr", "city", "state", "type", "cluster"],
                         as_index=False)
              .agg(total_sales=("sales", "sum"),
                   avg_daily_sales=("sales", "mean"),
                   total_transactions=("transactions", "sum"))
              .sort_values("total_sales", ascending=False))
    save(stores, "favorita", "fav_sales_by_store.csv")

    # 3. Sales by product family
    fam = (df.groupby("family", as_index=False)
           .agg(total_sales=("sales", "sum"),
                promo_sales=("sales", lambda s: s[df.loc[s.index, "onpromotion"] == 1].sum()),
                rows=("sales", "count"))
           .sort_values("total_sales", ascending=False))
    fam["share_pct"] = (fam["total_sales"] / fam["total_sales"].sum() * 100).round(2)
    save(fam, "favorita", "fav_sales_by_family.csv")

    # 4. Holiday / promotion comparison summary
    hol = (df.groupby("is_holiday")["sales"].agg(["sum", "mean", "count"])
           .rename(columns={"sum": "total_sales", "mean": "avg_sales",
                            "count": "row_count"}).reset_index())
    promo = (df.groupby("onpromotion")["sales"].agg(["sum", "mean", "count"])
             .rename(columns={"sum": "total_sales", "mean": "avg_sales",
                              "count": "row_count"}).reset_index())
    hol.to_csv(os.path.join(BI_DIR, "favorita", "fav_holiday_summary.csv"), index=False)
    promo.to_csv(os.path.join(BI_DIR, "favorita", "fav_promotion_summary.csv"), index=False)
    note("  wrote fav_holiday_summary.csv, fav_promotion_summary.csv")

    # 5. Monthly trend
    monthly = (df.groupby(df["date"].dt.to_period("M").astype(str), as_index=False)
               .agg(total_sales=("sales", "sum")))
    monthly = monthly.rename(columns={"date": "month"})
    save(monthly, "favorita", "fav_monthly_sales.csv")


# =============================================================================
def export_walmart():
    note("\n=== WALMART BI EXPORT ===")
    df = pd.read_parquet(OUT["walmart"])
    df["Date"] = pd.to_datetime(df["Date"])

    # 1. Weekly sales trend
    weekly = (df.groupby("Date")
              .agg(total_sales=("Weekly_Sales", "sum"),
                   is_holiday=("IsHoliday", "first"),
                   avg_temperature=("Temperature", "mean"),
                   avg_fuel_price=("Fuel_Price", "mean"),
                   avg_cpi=("CPI", "mean"),
                   avg_unemployment=("Unemployment", "mean"))
              .reset_index())
    weekly["week"] = weekly["Date"].dt.strftime("%Y-W%U")
    save(weekly, "walmart", "wal_weekly_sales.csv")

    # 2. Sales by store
    stores = (df.groupby(["Store", "Type", "Size"], as_index=False)
              .agg(total_sales=("Weekly_Sales", "sum"),
                   avg_weekly_sales=("Weekly_Sales", "mean"))
              .sort_values("total_sales", ascending=False))
    save(stores, "walmart", "wal_sales_by_store.csv")

    # 3. Sales by department
    dept = (df.groupby("Dept", as_index=False)
            .agg(total_sales=("Weekly_Sales", "sum"),
                 avg_weekly_sales=("Weekly_Sales", "mean"))
            .sort_values("total_sales", ascending=False))
    save(dept, "walmart", "wal_sales_by_dept.csv")

    # 4. Holiday / markdown summary
    hol = (df.groupby("IsHoliday")["Weekly_Sales"].agg(["sum", "mean", "count"])
           .rename(columns={"sum": "total_sales", "mean": "avg_sales",
                            "count": "row_count"}).reset_index())
    df["has_md"] = df[["MarkDown1", "MarkDown2", "MarkDown3",
                       "MarkDown4", "MarkDown5"]].notna().any(axis=1)
    md = (df.groupby("has_md")["Weekly_Sales"].agg(["sum", "mean", "count"])
          .rename(columns={"sum": "total_sales", "mean": "avg_sales",
                           "count": "row_count"}).reset_index())
    hol.to_csv(os.path.join(BI_DIR, "walmart", "wal_holiday_summary.csv"), index=False)
    md.to_csv(os.path.join(BI_DIR, "walmart", "wal_markdown_summary.csv"), index=False)
    note("  wrote wal_holiday_summary.csv, wal_markdown_summary.csv")

    # 5. Monthly trend
    monthly = (df.groupby(df["Date"].dt.to_period("M").astype(str), as_index=False)
               .agg(total_sales=("Weekly_Sales", "sum")))
    monthly = monthly.rename(columns={"Date": "month"})
    save(monthly, "walmart", "wal_monthly_sales.csv")


# =============================================================================
def write_notes():
    note("\n" + "#" * 78)
    note("WEEK 3 - BI DRAFT NOTES (Dashboard v1)")
    note("#" * 78)
    note("BI-ready CSV files were exported to output/bi_ready/{favorita,walmart}/.")
    note("All numbers below were computed from the real cleaned datasets.")
    note("")
    note("FINDINGS (from reports/week3_eda_summary.txt):")
    note("- Favorita: ~1.07B total sales, 2013-01-01 -> 2017-08-15.")
    note("  Best month 2016-12; promotions average ~3x non-promo sales;")
    note("  Sunday is the strongest day; store #44 leads, #52 trails.")
    note("- Walmart: ~6.74B total weekly sales, 2010-02-05 -> 2012-10-26.")
    note("  Holiday weeks average higher sales; markdown weeks exist only")
    note("  from mid-2011; Dept 92 leads, external features correlate weakly.")
    note("")
    note("SUGGESTED DASHBOARD v1 LAYOUT (Power BI):")
    note("Page 1 - Executive KPIs:")
    note("  * KPI cards: Total Sales, Avg Daily/Weekly Sales, # Stores, Date range")
    note("  * Line chart: sales trend over time (daily for Favorita, weekly for Walmart)")
    note("  * Bar chart: sales by store (top 15)")
    note("  * Bar chart: sales by family (Favorita) / department (Walmart)")
    note("Page 2 - Drivers:")
    note("  * Holiday vs non-holiday comparison (bar)")
    note("  * Promotion / markdown summary")
    note("  * Favorita: oil price vs sales scatter; Walmart: markdown level vs sales")
    note("Slicers/filters: store, family/department, month, holiday flag.")
    note("")
    note("LIMITATIONS:")
    note("- Walmart markdowns are missing (null) before mid-2011 by design.")
    note("- Favorita transactions cover only part of stores/dates.")
    note("- Favorita oil price is a forward-filled estimate on a daily spine.")
    note("- These are SALES/demand data, not actual stock-on-hand inventory.")

    with open(NOTES_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(NOTES))
    print(f"\nBI notes saved to: {NOTES_PATH}")


def main():
    export_favorita()
    export_walmart()
    write_notes()


if __name__ == "__main__":
    main()
