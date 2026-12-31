# -*- coding: utf-8 -*-
"""
Stage 3 - Dataset Inspection & PySpark Ingestion
=================================================
Reads every CSV of both datasets (Favorita and Walmart) from HDFS
(/retail_project/raw/...) with a LOCAL FALLBACK, profiles each file, and
writes a human-readable report to reports/week2_data_profiling.txt.

IMPORTANT: Favorita and Walmart are processed completely SEPARATELY.
Original CSV files are never modified.

Run from the project root:
    python scripts/01_ingest_and_profile.py
"""

import os
import sys
import datetime

# --- Environment setup (must happen BEFORE importing pyspark) ---------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HADOOP_HOME", r"C:\hadoop")
os.environ.setdefault("HADOOP_CONF_DIR", r"C:\hadoop\etc\hadoop")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType, BooleanType,
)

# --- Configuration ------------------------------------------------------------
HDFS_BASE = "hdfs://localhost:9000/retail_project/raw"
LOCAL_BASE = {
    "favorita": os.path.join(PROJECT_ROOT, "favorita"),
    "walmart": os.path.join(PROJECT_ROOT, "walmart"),
}
REPORT_PATH = os.path.join(PROJECT_ROOT, "reports", "week2_data_profiling.txt")

FAVORITA_FILES = [
    "train.csv", "test.csv", "stores.csv", "oil.csv",
    "holidays_events.csv", "transactions.csv", "sample_submission.csv",
]
WALMART_FILES = [
    "train.csv", "test.csv", "stores.csv", "features.csv", "sampleSubmission.csv",
]

# Columns that hold dates, per file (verified by inspecting the headers).
DATE_COLS = {
    ("favorita", "train.csv"): ["date"],
    ("favorita", "test.csv"): ["date"],
    ("favorita", "oil.csv"): ["date"],
    ("favorita", "holidays_events.csv"): ["date"],
    ("favorita", "transactions.csv"): ["date"],
    ("walmart", "train.csv"): ["Date"],
    ("walmart", "test.csv"): ["Date"],
    ("walmart", "features.csv"): ["Date"],
}


def log(msg, report_lines):
    """Print to console AND append to the report file."""
    print(msg)
    report_lines.append(msg)


def read_csv(spark, dataset, filename):
    """
    Read a CSV preferring HDFS, falling back to the local copy.
    Returns (dataframe, path_used).
    """
    hdfs_path = f"{HDFS_BASE}/{dataset}/{filename}"
    # Spark needs a file:/// URI for local Windows paths, otherwise it
    # interprets "C:\..." as an HDFS path.
    local_path = "file:///" + os.path.join(LOCAL_BASE[dataset], filename).replace("\\", "/")

    # walmart/stores.csv uses classic-Mac CR ('\r') line endings, which the
    # Spark CSV reader does not split on. Read it as text and split manually.
    if dataset == "walmart" and filename == "stores.csv":
        for path, is_hdfs in ((hdfs_path, True), (local_path, False)):
            try:
                raw = spark.read.text(path)
                # spark.read.text yields Rows; the text itself is in field "value".
                lines = (raw.rdd
                         .flatMap(lambda row: row.value.split("\r"))
                         .filter(lambda l: l.strip() != ""))
                rows = lines.map(lambda l: l.split(",")).collect()
                header, data = rows[0], rows[1:]
                schema = StructType([
                    StructField("Store", IntegerType(), True),
                    StructField("Type", StringType(), True),
                    StructField("Size", IntegerType(), True),
                ])
                df = spark.createDataFrame(
                    [(int(r[0]), r[1], int(r[2])) for r in data], schema=schema)
                # rename header position -> already correct via schema order
                return df, path
            except Exception as e:  # noqa: BLE001 - fallback is intentional
                last_err = e
        raise RuntimeError(f"Could not read {filename}: {last_err}")

    for path, is_hdfs in ((hdfs_path, True), (local_path, False)):
        try:
            df = (spark.read
                  .option("header", "true")
                  .option("inferSchema", "true")
                  .option("multiLine", "true")
                  .csv(path))
            # cheap connectivity check: force a count on a tiny file only;
            # for big files the profile step will surface real errors anyway.
            return df, path
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Could not read {filename}: {last_err}")


def profile_file(spark, dataset, filename, report_lines):
    """Profile one CSV and append the results to the report."""
    key = (dataset, filename)
    df, path_used = read_csv(spark, dataset, filename)
    is_hdfs = path_used.startswith("hdfs")

    log("=" * 78, report_lines)
    log(f"FILE       : {dataset}/{filename}", report_lines)
    log(f"PATH USED  : {path_used}  ({'HDFS' if is_hdfs else 'LOCAL FALLBACK'})", report_lines)

    # Schema
    schema = df.schema
    log(f"COLUMNS    : {len(schema.fields)}", report_lines)
    for field in schema.fields:
        log(f"    {field.name:<22} {field.dataType}", report_lines)

    # Counts
    n_rows = df.count()
    log(f"ROW COUNT  : {n_rows:,}", report_lines)

    # Missing values per column
    null_counts = df.select(
        *[F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in df.columns]
    ).collect()[0]
    total_nulls = 0
    for c in df.columns:
        v = null_counts[c]
        if v:
            total_nulls += v
            log(f"    NULLS  {c:<22} {v:,}", report_lines)
    if total_nulls == 0:
        log("    NULLS  none", report_lines)

    # Duplicate rows
    n_distinct = df.dropDuplicates().count()
    log(f"DUPLICATE ROWS : {n_rows - n_distinct:,}", report_lines)

    # Date ranges for known date columns
    for dc in DATE_COLS.get(key, []):
        if dc in df.columns:
            stats = df.select(
                F.min(dc).alias("min_d"), F.max(dc).alias("max_d")
            ).collect()[0]
            log(f"DATE RANGE ({dc}): {stats['min_d']}  ->  {stats['max_d']}", report_lines)

    # Sample rows (captured into the report as well as shown on console)
    log("SAMPLE ROWS (5):", report_lines)
    df.show(5, truncate=False)
    try:
        sample_txt = df.limit(5).toPandas().to_string(index=False)
        report_lines.extend("    " + line for line in sample_txt.splitlines())
    except Exception:  # noqa: BLE001
        report_lines.append("    (sample rows shown on console only)")
    log("", report_lines)

    return df


def main():
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("Week2_Ingest_Profile")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    report_lines = []
    log("#" * 78, report_lines)
    log("WEEK 2 - DATA PROFILING REPORT", report_lines)
    log(f"Generated : {datetime.datetime.now().isoformat(timespec='seconds')}", report_lines)
    log("Datasets  : favorita (grocery sales) and walmart (store sales) - kept SEPARATE",
        report_lines)
    log("#" * 78, report_lines)

    for dataset, files in (("favorita", FAVORITA_FILES), ("walmart", WALMART_FILES)):
        log("", report_lines)
        log("#" * 78, report_lines)
        log(f"DATASET: {dataset.upper()}", report_lines)
        log("#" * 78, report_lines)
        for fname in files:
            try:
                profile_file(spark, dataset, fname, report_lines)
            except Exception as e:  # noqa: BLE001
                log(f"ERROR profiling {dataset}/{fname}: {e}", report_lines)

    spark.stop()

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report_lines))
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
