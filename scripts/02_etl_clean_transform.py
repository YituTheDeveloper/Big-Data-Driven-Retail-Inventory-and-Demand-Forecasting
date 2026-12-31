# -*- coding: utf-8 -*-
"""
Stage 4 - ETL: Cleaning, Feature Engineering & Table Merging
==============================================================
Processes Favorita and Walmart SEPARATELY (they are never combined).

Verified join keys used:
  Favorita : train.store_nbr -> stores.store_nbr
             train.date       -> oil.date  (after daily reindex + ffill)
             train.date       -> holidays aggregated to ONE ROW PER DATE
             train.(date,store_nbr) -> transactions (verified unique)
  Walmart  : train.(Store,Date) -> features.(Store,Date)
             train.Store       -> stores.Store

Outputs (intermediate, consumed by 03_validate_and_save_parquet.py):
  output/intermediate/favorita_merged.parquet
  output/intermediate/walmart_merged.parquet
  output/etl_stats.json   (before/after counts used by the validation report)

Run from the project root:
    python scripts/02_etl_clean_transform.py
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

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType,
)

# --- Configuration ------------------------------------------------------------
HDFS_BASE = "hdfs://localhost:9000/retail_project/raw"
LOCAL_BASE = {
    "favorita": os.path.join(PROJECT_ROOT, "favorita"),
    "walmart": os.path.join(PROJECT_ROOT, "walmart"),
}
INTERMEDIATE_DIR = os.path.join(PROJECT_ROOT, "output", "intermediate")
STATS_PATH = os.path.join(PROJECT_ROOT, "output", "etl_stats.json")


def log(msg):
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def spark_path(dataset, filename):
    """Return (hdfs_path, local_file_uri)."""
    hdfs = f"{HDFS_BASE}/{dataset}/{filename}"
    local = "file:///" + os.path.join(LOCAL_BASE[dataset], filename).replace("\\", "/")
    return hdfs, local


def read_csv(spark, dataset, filename, **options):
    """Read CSV preferring HDFS, falling back to the local copy."""
    hdfs, local = spark_path(dataset, filename)
    opts = {"header": "true", "inferSchema": "true"}
    opts.update(options)
    reader = spark.read
    for k, v in opts.items():
        reader = reader.option(k, v)
    for path in (hdfs, local):
        try:
            df = reader.csv(path)
            df.limit(1).count()  # force connectivity check on small probe
            return df
        except Exception as e:  # noqa: BLE001 - intentional fallback
            last_err = e
    raise RuntimeError(f"Cannot read {dataset}/{filename}: {last_err}")


def read_walmart_stores(spark):
    """
    walmart/stores.csv uses classic-Mac CR ('\\r') line endings, which the
    Spark CSV reader does not split on. Read it as text and split manually.
    """
    hdfs, local = spark_path("walmart", "stores.csv")
    schema = StructType([
        StructField("Store", IntegerType(), True),
        StructField("Type", StringType(), True),
        StructField("Size", IntegerType(), True),
    ])
    for path in (hdfs, local):
        try:
            raw = spark.read.text(path)
            lines = (raw.rdd
                     .flatMap(lambda row: row.value.split("\r"))
                     .filter(lambda l: l.strip() != ""))
            rows = lines.map(lambda l: l.split(",")).collect()
            data = [(int(r[0]), r[1], int(r[2])) for r in rows[1:]]
            return spark.createDataFrame(data, schema=schema)
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Cannot read walmart/stores.csv: {last_err}")


def add_calendar_features(df, date_col, prefix=""):
    """Add year/month/day/day_of_week/is_weekend (Favorita: daily data)."""
    return (df
            .withColumn(f"{prefix}year", F.year(date_col))
            .withColumn(f"{prefix}month", F.month(date_col))
            .withColumn(f"{prefix}day", F.dayofmonth(date_col))
            .withColumn(f"{prefix}day_of_week", F.dayofweek(date_col))  # 1=Sunday
            .withColumn(f"{prefix}is_weekend",
                        F.dayofweek(date_col).isin([1, 7]).cast("int")))


# =============================================================================
# FAVORITA
# =============================================================================
def process_favorita(spark, stats):
    log("=" * 70)
    log("FAVORITA - cleaning & merging")
    log("=" * 70)

    train = read_csv(spark, "favorita", "train.csv")
    stats["favorita"] = {"raw_train_rows": train.count()}
    log(f"train.csv rows: {stats['favorita']['raw_train_rows']:,}")

    # --- stores dimension (verified key: store_nbr) ---
    stores = read_csv(spark, "favorita", "stores.csv")
    log(f"stores.csv rows: {stores.count()}")

    # --- oil prices ---------------------------------------------------------
    # oil.csv only has prices on SOME dates (1,218 rows over ~5.6 years) and
    # contains 43 empty dcoilwtico values. Method (documented): build a
    # complete daily date spine covering the training period, left-join the
    # observed prices, then FORWARD-FILL dcoilwtico in date order inside the
    # spine (a price stays valid until the next observation; empty cells and
    # missing dates both become "previous known price"). The spine starts at
    # the first training date which equals the first oil date, so there is no
    # leading gap. This is an estimated daily price series, not raw data.
    oil = (read_csv(spark, "favorita", "oil.csv")
           .select("date", "dcoilwtico")
           .dropDuplicates(["date"]))

    # complete daily spine across the train date range
    bounds = train.agg(F.min("date").alias("mn"), F.max("date").alias("mx")).first()
    n_days = (bounds["mx"] - bounds["mn"]).days + 1
    spine = (spark.range(n_days)
             .select(F.date_add(F.lit(bounds["mn"]), F.col("id").cast("int")).alias("date")))
    oil_daily = (spine.join(oil, "date", "left")
                 .orderBy("date")
                 .withColumn("dcoilwtico",
                             F.last("dcoilwtico", ignorenulls=True)
                              .over(Window.orderBy("date")))
                 .select("date", "dcoilwtico"))
    # Back-fill any leading dates before the first observed price with the
    # earliest known price (oil.csv starts with empty cells in Jan 2013).
    first_price = oil_daily.agg(
        F.first("dcoilwtico", ignorenulls=True)).first()[0]
    oil_daily = oil_daily.fillna({"dcoilwtico": first_price})
    log(f"oil daily series built: {oil_daily.count():,} dates "
        f"({bounds['mn']} -> {bounds['mx']}), ffill+bfill applied")

    # --- holidays: aggregate to ONE ROW PER DATE (avoids row explosion) -----
    # holidays_events.csv has 350 rows but only 312 unique dates and 6 types.
    # We collapse to per-date flags:
    #   is_holiday        = at least one row of type 'Holiday'
    #   holiday_count     = number of holiday-type rows that day
    #   is_event          = at least one 'Event'/'Additional'/'Bridge' row
    #   is_transferred    = at least one 'Transfer' or transferred=true row
    holidays = read_csv(spark, "favorita", "holidays_events.csv")
    holiday_flags = (holidays
                     .groupBy("date")
                     .agg(
                         F.max(F.when(F.col("type") == "Holiday", 1).otherwise(0))
                          .alias("is_holiday"),
                         F.sum(F.when(F.col("type") == "Holiday", 1).otherwise(0))
                          .alias("holiday_count"),
                         F.max(F.when(F.col("type").isin(["Event", "Additional", "Bridge"]), 1)
                                .otherwise(0)).alias("is_event"),
                         F.max(F.when((F.col("type") == "Transfer") | F.col("transferred"), 1)
                                .otherwise(0)).alias("is_transferred"),
                     ))
    log(f"holiday flags: {holiday_flags.count()} unique dates "
        f"(from {holidays.count()} raw rows)")

    # --- transactions (verified unique on date+store_nbr) -------------------
    transactions = read_csv(spark, "favorita", "transactions.csv")
    dup_keys = (transactions.groupBy("date", "store_nbr").count()
                .filter(F.col("count") > 1).count())
    log(f"transactions.csv rows: {transactions.count():,}; duplicate "
        f"(date,store_nbr) keys: {dup_keys}")
    stats["favorita"]["transactions_dup_keys"] = dup_keys

    # --- merge (all LEFT joins -> train row count is preserved) -------------
    merged = (train
              .join(stores, "store_nbr", "left")
              .join(oil_daily, "date", "left")
              .join(holiday_flags, "date", "left")
              .join(transactions, ["date", "store_nbr"], "left")
              .fillna({"is_holiday": 0, "holiday_count": 0,
                       "is_event": 0, "is_transferred": 0}))

    # calendar features
    merged = add_calendar_features(merged, "date")

    n_merged = merged.count()
    stats["favorita"]["merged_rows"] = n_merged
    log(f"merged rows: {n_merged:,} (raw train: "
        f"{stats['favorita']['raw_train_rows']:,})")

    # post-merge null report for key columns
    key_cols = ["sales", "onpromotion", "transactions", "dcoilwtico",
                "city", "state", "type", "cluster"]
    nulls = (merged.select(
        *[F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
          for c in key_cols]).collect()[0])
    stats["favorita"]["nulls_after_merge"] = {c: int(nulls[c]) for c in key_cols}
    for c in key_cols:
        log(f"    nulls {c:<15}: {int(nulls[c]):,}")

    # duplicate check on natural key (id is unique per row; check date+store+family)
    n_distinct_keys = merged.select("date", "store_nbr", "family").distinct().count()
    stats["favorita"]["distinct_date_store_family"] = n_distinct_keys
    log(f"distinct (date,store_nbr,family) keys: {n_distinct_keys:,}")

    # type verification
    log("schema check: " + ", ".join(
        f"{f.name}:{f.dataType.simpleString()}" for f in merged.schema.fields))

    merged.write.mode("overwrite").parquet(
        "file:///" + os.path.join(INTERMEDIATE_DIR, "favorita_merged.parquet")
        .replace("\\", "/"))
    log("saved output/intermediate/favorita_merged.parquet")
    return merged


# =============================================================================
# WALMART
# =============================================================================
def process_walmart(spark, stats):
    log("=" * 70)
    log("WALMART - cleaning & merging")
    log("=" * 70)

    train = read_csv(spark, "walmart", "train.csv")
    stats["walmart"] = {"raw_train_rows": train.count()}
    log(f"train.csv rows: {stats['walmart']['raw_train_rows']:,}")

    # duplicate key check on (Store, Dept, Date) BEFORE merging
    dup_keys = (train.groupBy("Store", "Dept", "Date").count()
                .filter(F.col("count") > 1).count())
    stats["walmart"]["train_dup_keys"] = dup_keys
    log(f"duplicate (Store,Dept,Date) keys in train: {dup_keys}")

    stores = read_walmart_stores(spark)
    log(f"stores.csv rows: {stores.count()}")

    # --- features ------------------------------------------------------------
    # inferSchema reads MarkDown1-5, CPI, Unemployment as STRING because the
    # file uses the literal text "NA". Replace "NA" with real nulls, then cast.
    features = read_csv(spark, "walmart", "features.csv")
    na_cols = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
               "CPI", "Unemployment"]
    for c in na_cols:
        features = features.withColumn(
            c, F.when(F.col(c) == "NA", F.lit(None).cast("double"))
               .otherwise(F.col(c).cast("double")))
    # features.IsHoliday duplicates train.IsHoliday -> drop it to avoid
    # ambiguous duplicate columns after the join (verified: same meaning,
    # train's flag marks the sale week itself).
    features = features.drop("IsHoliday")

    # calendar features (weekly data)
    features = (features
                .withColumn("year", F.year("Date"))
                .withColumn("month", F.month("Date"))
                .withColumn("week_of_year", F.weekofyear("Date")))

    merged = (train
              .join(stores, "Store", "left")
              .join(features, ["Store", "Date"], "left")
              .withColumn("year", F.year("Date"))
              .withColumn("month", F.month("Date"))
              .withColumn("week_of_year", F.weekofyear("Date")))

    n_merged = merged.count()
    stats["walmart"]["merged_rows"] = n_merged
    log(f"merged rows: {n_merged:,} (raw train: "
        f"{stats['walmart']['raw_train_rows']:,})")

    key_cols = ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI",
                "Unemployment", "MarkDown1", "MarkDown2", "MarkDown3",
                "MarkDown4", "MarkDown5", "Type", "Size"]
    nulls = (merged.select(
        *[F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
          for c in key_cols]).collect()[0])
    stats["walmart"]["nulls_after_merge"] = {c: int(nulls[c]) for c in key_cols}
    for c in key_cols:
        log(f"    nulls {c:<15}: {int(nulls[c]):,}")

    n_distinct_keys = merged.select("Store", "Dept", "Date").distinct().count()
    stats["walmart"]["distinct_store_dept_date"] = n_distinct_keys
    log(f"distinct (Store,Dept,Date) keys: {n_distinct_keys:,}")

    log("schema check: " + ", ".join(
        f"{f.name}:{f.dataType.simpleString()}" for f in merged.schema.fields))

    merged.write.mode("overwrite").parquet(
        "file:///" + os.path.join(INTERMEDIATE_DIR, "walmart_merged.parquet")
        .replace("\\", "/"))
    log("saved output/intermediate/walmart_merged.parquet")
    return merged


def main():
    spark = (SparkSession.builder
             .master("local[*]")
             .appName("Week2_ETL_Clean_Transform")
             .config("spark.sql.shuffle.partitions", "8")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)
    stats = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
             "notes": [
                 "Favorita and Walmart are processed separately - never combined.",
                 "Favorita oil prices: daily spine + forward-fill (documented estimate).",
                 "Favorita holidays: aggregated to one row per date (6 raw types -> flags).",
                 "Walmart features: 'NA' strings -> null, markdowns/CPI/unemployment -> double.",
                 "No separate weather JSON/JSONL file exists - weather marked pending/optional;",
                 "Walmart external features come from features.csv.",
             ]}

    process_favorita(spark, stats)
    process_walmart(spark, stats)

    spark.stop()

    with open(STATS_PATH, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(f"\nETL stats saved to: {STATS_PATH}")


if __name__ == "__main__":
    main()
