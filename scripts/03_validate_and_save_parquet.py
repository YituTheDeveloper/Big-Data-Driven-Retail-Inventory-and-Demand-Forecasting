# -*- coding: utf-8 -*-
"""
Stage 5 - Data Validation & Parquet + HDFS Storage
===================================================
Reads the intermediate merged datasets produced by 02_etl_clean_transform.py,
runs validation checks, writes the FINAL analysis-ready Parquet datasets to:

  Local : output/favorita_clean.parquet
          output/walmart_clean.parquet
  HDFS  : /retail_project/processed/favorita/
          /retail_project/processed/walmart/

Then reads both Parquet outputs back to prove they load cleanly.

Validation report -> reports/week2_validation_report.txt
Run from the project root:
    python scripts/03_validate_and_save_parquet.py
"""

import os
import sys
import json
import datetime

# --- Environment setup (must happen BEFORE importing pyspark) ---------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
os.environ.setdefault("HADOOP_CONF_DIR", r"C:\hadoop\etc\hadoop")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "output", "intermediate")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
STATS_PATH = os.path.join(PROJECT_ROOT, "output", "etl_stats.json")
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "week2_validation_report.txt")

HDFS_PROCESSED = "hdfs://localhost:9000/retail_project/processed"


def log(msg, lines):
    print(msg, flush=True)
    lines.append(msg)


def local_uri(path):
    return "file:///" + path.replace("\\", "/")


def validate_and_save(spark, name, intermediate_name, raw_rows, lines):
    """Validate one cleaned dataset, save Parquet locally + HDFS, read back."""
    log("=" * 78, lines)
    log(f"DATASET: {name.upper()}", lines)
    log("=" * 78, lines)

    df = spark.read.parquet(local_uri(os.path.join(INTERMEDIATE_DIR, intermediate_name)))

    n_rows = df.count()
    log(f"Rows after cleaning/merging : {n_rows:,}", lines)
    log(f"Rows before (raw train.csv) : {raw_rows:,}", lines)
    log(f"Row count change             : {n_rows - raw_rows:+,} "
        f"({'OK - no rows lost or added' if n_rows == raw_rows else 'CHECK!'})", lines)

    # duplicates on the natural business key
    if name == "favorita":
        keys = ["date", "store_nbr", "family"]
    else:
        keys = ["Store", "Dept", "Date"]
    dup = (df.groupBy(*keys).count().filter(F.col("count") > 1).count())
    log(f"Duplicate business keys ({', '.join(keys)}) : {dup}", lines)

    # null counts on the most important columns
    if name == "favorita":
        check_cols = ["sales", "onpromotion", "transactions", "dcoilwtico",
                      "is_holiday", "city", "state", "type", "cluster"]
        date_col = "date"
    else:
        check_cols = ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI",
                      "Unemployment", "MarkDown1", "MarkDown2", "MarkDown3",
                      "MarkDown4", "MarkDown5", "Type", "Size"]
        date_col = "Date"
    nulls = (df.select(
        *[F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
          for c in check_cols]).collect()[0])
    log("Remaining NULL counts in key columns:", lines)
    for c in check_cols:
        log(f"    {c:<15} {int(nulls[c]):>10,}", lines)

    # schema + date range
    log("Final schema:", lines)
    for f in df.schema.fields:
        log(f"    {f.name:<22} {f.dataType}", lines)
    dmin, dmax = (df.select(F.min(date_col).alias("mn"),
                            F.max(date_col).alias("mx")).collect()[0])
    log(f"Date range ({date_col}): {dmin} -> {dmax}", lines)

    # ---- write Parquet: local ----
    local_out = os.path.join(OUTPUT_DIR, f"{name}_clean.parquet")
    df.write.mode("overwrite").parquet(local_uri(local_out))
    log(f"Wrote local Parquet : {local_out}", lines)

    # ---- write Parquet: HDFS ----
    hdfs_out = f"{HDFS_PROCESSED}/{name}"
    df.write.mode("overwrite").parquet(hdfs_out)
    log(f"Wrote HDFS Parquet  : {hdfs_out}", lines)

    # ---- read-back verification (both copies) ----
    back_local = spark.read.parquet(local_uri(local_out))
    back_hdfs = spark.read.parquet(hdfs_out)
    ok_local = back_local.count() == n_rows
    ok_hdfs = back_hdfs.count() == n_rows
    log(f"Read-back local rows: {back_local.count():,} "
        f"({'MATCH' if ok_local else 'MISMATCH!'})", lines)
    log(f"Read-back HDFS  rows: {back_hdfs.count():,} "
        f"({'MATCH' if ok_hdfs else 'MISMATCH!'})", lines)
    log("Sample rows (read back from HDFS Parquet):", lines)
    back_hdfs.show(5, truncate=False)
    log("", lines)
    return ok_local and ok_hdfs


def main():
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("Week2_Validate_Save_Parquet")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    with open(STATS_PATH, encoding="utf-8") as fh:
        stats = json.load(fh)

    lines = []
    log("#" * 78, lines)
    log("WEEK 2 - DATA VALIDATION & PARQUET STORAGE REPORT", lines)
    log(f"Generated : {datetime.datetime.now().isoformat(timespec='seconds')}", lines)
    log("#" * 78, lines)
    log("", lines)
    log("ETL decisions carried over from 02_etl_clean_transform.py:", lines)
    for note in stats.get("notes", []):
        log(f"  - {note}", lines)
    log("", lines)

    ok_fav = validate_and_save(
        spark, "favorita", "favorita_merged.parquet",
        stats["favorita"]["raw_train_rows"], lines)
    ok_wal = validate_and_save(
        spark, "walmart", "walmart_merged.parquet",
        stats["walmart"]["raw_train_rows"], lines)

    spark.stop()

    log("=" * 78, lines)
    log(f"OVERALL: favorita={'PASS' if ok_fav else 'FAIL'} | "
        f"walmart={'PASS' if ok_wal else 'FAIL'}", lines)
    log("=" * 78, lines)

    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\nValidation report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
