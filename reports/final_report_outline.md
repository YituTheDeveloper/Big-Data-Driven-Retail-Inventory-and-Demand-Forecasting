# Final Report Outline — Big Data Driven Retail Inventory and Demand Forecasting
Group F, Section B, Arba Minch University

Maps each report week to the exact artifacts in this repository.
Status legend: DONE / PARTIAL / MISSING.

---

## Week 1 — Proposal & Project Setup — DONE
- Proposal doc: `week 1/Group_F_Retail_Inventory_and_Demand_Forecasting_Roman_front_pages.pdf`
- Repo scaffolding: `favorita/`, `walmart/` raw data; `spark_test.py`, `spark_rdd.py` (Spark connectivity smoke tests)

## Week 2 — Data Engineering Pipeline — DONE
- Script: `scripts/01_ingest_and_profile.py`, `scripts/02_etl_clean_transform.py`, `scripts/03_validate_and_save_parquet.py`
- Outputs: `output/favorita_clean.parquet` (3,000,888 rows), `output/walmart_clean.parquet` (421,570 rows), `output/intermediate/`, `output/etl_stats.json`
- Report: `reports/week2_data_profiling.txt`, `reports/week2_validation_report.txt`
- Docs/screenshots: `week 2/Data_Engineering_Pipeline_Document_Group_F.pdf`, `week 2/Data Engineering Pipeline.txt`, `screenshots/Data Engineering Pipeline/`

## Week 3 — Exploratory Data Analysis & BI — DONE
- Scripts: `scripts/04_eda_analysis.py`, `scripts/05_prepare_bi_data.py`
- Outputs: `output/eda_charts/`, `output/bi_ready/favorita/`, `output/bi_ready/walmart/`
- Report: `reports/week3_eda_summary.txt`, `reports/week3_bi_draft_notes.txt`
- Docs/screenshots: `week 3/Exploratory_BI_Report_and_Dashboard.pdf`, `week 3/Exploratory BI Report and Dashboard.txt`, `screenshots/Exploratory BI Report and Dashboard/`
- **MISSING:** lab-desktop Power BI "Report view" screenshot (only draft notes + BI-ready exports exist locally)

## Week 4 — ML Model Phase 1 — DONE
- Script: `scripts/06_modeling_phase1.py`
- Models: `models/favorita_ridge.joblib`, `models/favorita_hgb.joblib`, `models/walmart_ridge.joblib`, `models/walmart_hgb.joblib`
- Metrics/report: `reports/week4_metrics.json`, `reports/week4_modeling_report.txt`
- Charts: `output/ml_charts/` (4 PNGs)
- Evidence screenshots: `screenshots/Machine learning/`

## Week 5 — ML Model Phase 2 — DONE
- Script: `scripts/07_modeling_phase2.py`
- Models: `models/{favorita,walmart}_phase2_{ridge,hgb,hgb_l1,extratrees}.joblib` (8 artifacts)
- Metrics/report: `reports/week5_metrics.json`, `reports/week5_modeling_report.txt`
- Charts: `output/ml_charts_phase2/` (4 PNGs)
- Includes: leakage-safe entity stats, TimeSeriesSplit(4) CV, tuned Ridge/HGB, ExtraTrees, Phase1-vs-Phase2 comparison

## Week 6 — Final Report & Presentation — PARTIAL / IN PROGRESS
- This outline: `reports/final_report_outline.md`
- **TODO before submission:**
  - Consolidate Weeks 1–5 into the final combined report document
  - Week 6 script/demo (e.g., `scripts/08_...` inference demo or dashboard refresh) if required
  - Presentation slides
  - **MISSING inputs:**
    - Favorita weather semi-structured JSON/JSONL file (never received — weather features intentionally omitted, not fabricated)
    - Lab Power BI Report-view screenshot (Week 3 evidence gap)
    - Stock-on-hand / replenishment data (not available in either dataset — out of scope, stated honestly)

---

## Known Limitations (carry into final report)
- Walmart `Weekly_Sales` contains 1,285 negative rows → RMSLE reported as n/a.
- Favorita `dcoilwtico` is a forward/backward-filled external estimate; `transactions` has 245,784 nulls (handled via indicator + sentinel).
- Walmart `MarkDown1–5` structural nulls → zero-fill + `has_markdown` indicator.
- HistGB/ExtraTrees trained on capped uniform subsamples (documented per run).
- High-cardinality IDs (store_nbr, Dept, city/state) excluded from Phase 1/2 features; entity behaviour captured via smoothed train-only statistics instead.
