# -*- coding: utf-8 -*-
"""
Week 4 - Machine Learning Model, Phase 1
=========================================
Reads the validated local Parquet outputs and trains simple, reproducible
baselines + ML models for Favorita (daily) and Walmart (weekly) SEPARATELY.

  Inputs :
    output/favorita_clean.parquet  (daily grain: date, store_nbr, family)
    output/walmart_clean.parquet   (weekly grain: Date, Store, Dept)

  Outputs :
    models/favorita_{ridge,hgb}.joblib, models/walmart_{ridge,hgb}.joblib
    reports/week4_metrics.json
    reports/week4_modeling_report.txt
    output/ml_charts/*.png

Leakage rules:
  * Chronological train/val/test splits ONLY (no shuffling).
  * All lag / rolling features are shifted so they use strictly past values.
  * dcoilwtico is an externally forward/backward-filled estimate (documented).
  * Walmart MarkDown1-5 structural nulls -> filled 0 for modelling PLUS an
    explicit has_markdown missingness indicator (missingness preserved).
  * No weather features: no semi-structured weather JSON/JSONL source exists.

Run from the project root:
    python scripts/06_modeling_phase1.py
"""

import json
import os
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FAV = os.path.join(PROJECT_ROOT, "output", "favorita_clean.parquet")
OUT_WAL = os.path.join(PROJECT_ROOT, "output", "walmart_clean.parquet")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
CHART_DIR = os.path.join(PROJECT_ROOT, "output", "ml_charts")
METRICS_JSON = os.path.join(REPORTS_DIR, "week4_metrics.json")
REPORT_TXT = os.path.join(REPORTS_DIR, "week4_modeling_report.txt")

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test = remainder
RANDOM_STATE = 42
HGB_MAX_TRAIN_ROWS = 300_000  # memory-safe cap for HistGradientBoosting

REPORT_LINES = []


def note(msg=""):
    print(msg, flush=True)
    REPORT_LINES.append(msg)


def package_versions():
    import sklearn

    return {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
    }


# ---------------------------------------------------------------- metrics
def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def rmsle(y_true, y_pred):
    """RMSLE is only defined for non-negative targets; returns None otherwise."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    if yt.min() < 0:
        return None
    yt = np.clip(yt, 0, None)
    return float(np.sqrt(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2)))


def eval_block(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    out = {"mae": mae(yt, yp), "rmse": rmse(yt, yp), "n": int(len(yt))}
    neg = int((yt < 0).sum())
    if neg:
        out["negative_targets"] = neg
        out["rmsle"] = None
        out["rmsle_note"] = (
            f"RMSLE undefined: {neg} negative target values in this split"
        )
    else:
        out["rmsle"] = rmsle(yt, yp)
    return out


# ------------------------------------------------------------- features
def add_lag_roll(df, entity_cols, target, date_col, spec, prefix):
    """Cutoff-safe lag/rolling features within each entity.

    spec: list of (kind, window) where kind in {'lag','roll'}.
    Rolling means use min_periods=window and are shifted by 1 so the
    current row's target is never included.
    """
    g = df.groupby(entity_cols, sort=False)[target]
    for entry in spec:
        kind, w = entry[0], entry[1]
        minp = entry[2] if len(entry) > 2 else w
        col = f"{prefix}_{kind}{w}"
        if kind == "lag":
            df[col] = g.shift(w)
        else:
            df[col] = g.transform(
                lambda s, w=w, minp=minp: s.rolling(w, min_periods=minp).mean()
            )
            df[col] = df.groupby(entity_cols, sort=False)[col].shift(1)
    return df


def chronological_split(df, date_col):
    """Return df with 'split' in {train,val,test} by unique-date quantiles."""
    dates = np.array(sorted(df[date_col].unique()))
    n = len(dates)
    i1 = int(np.floor(n * TRAIN_FRAC))
    i2 = int(np.floor(n * (TRAIN_FRAC + VAL_FRAC)))
    d_train_end, d_val_end = dates[i1 - 1], dates[i2 - 1]
    df = df.copy()
    df["split"] = np.select(
        [df[date_col] <= d_train_end, df[date_col] <= d_val_end],
        ["train", "val"],
        default="test",
    )
    meta = {
        "n_unique_dates": int(n),
        "train_end": str(pd.Timestamp(d_train_end).date()),
        "val_end": str(pd.Timestamp(d_val_end).date()),
        "test_start": str(pd.Timestamp(dates[i2]).date()),
        "test_end": str(pd.Timestamp(dates[-1]).date()),
        "method": "chronological unique-date quantiles 70/15/15, no shuffling",
    }
    return df, meta


# ------------------------------------------------------- favorita build
def build_favorita():
    note("=" * 72)
    note("FAVORITA (daily) - loading & feature engineering")
    note("=" * 72)
    cols = [
        "date", "store_nbr", "family", "sales", "onpromotion",
        "type", "cluster", "dcoilwtico", "is_holiday", "holiday_count",
        "is_event", "is_transferred", "transactions",
        "day_of_week", "month", "day", "is_weekend",
    ]
    df = pd.read_parquet(OUT_FAV, columns=cols)
    note(f"loaded {len(df):,} rows, {df['date'].nunique()} unique dates")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_nbr", "family", "date"], kind="mergesort")
    ent = ["store_nbr", "family"]

    # target + baseline lag columns (kept raw for seasonal-naive)
    df["y"] = df["sales"].astype("float64")
    g = df.groupby(ent, sort=False)["y"]
    df["y_lag1"] = g.shift(1)
    df["y_lag7"] = g.shift(7)
    df["y_lag14"] = g.shift(14)

    # model lag/rolling features (past-only)
    spec = [("lag", 1), ("lag", 7), ("lag", 14),
            ("roll", 7), ("roll", 28)]
    df = add_lag_roll(df, ent, "y", "date", spec, "fav")

    # transactions: 245,784 structural nulls -> indicator + -1 fill (past-only
    # values only enter via entity-level stats computed on train later;
    # here we keep NaN->-1 sentinel which is leakage-free).
    df["transactions_missing"] = df["transactions"].isna().astype("int8")
    df["transactions"] = df["transactions"].fillna(-1.0)

    # store type -> ordinal code (high-cardinality city/state excluded)
    df["store_type_code"] = df["type"].astype("category").cat.codes.astype("int8")

    feature_cols = [
        "day_of_week", "month", "day", "is_weekend",
        "onpromotion", "is_holiday", "holiday_count", "is_event",
        "is_transferred", "cluster", "store_type_code",
        "dcoilwtico", "transactions", "transactions_missing",
        "fav_lag1", "fav_lag7", "fav_lag14", "fav_roll7", "fav_roll28",
    ]
    df["entity"] = (
        df["store_nbr"].astype(str) + "|" + df["family"].astype(str)
    )
    return df, ent, feature_cols, "y_lag1", "y_lag7", "date"


# -------------------------------------------------------- walmart build
def build_walmart():
    note("=" * 72)
    note("WALMART (weekly) - loading & feature engineering")
    note("=" * 72)
    cols = [
        "Date", "Store", "Dept", "Weekly_Sales", "IsHoliday", "Type",
        "Size", "Temperature", "Fuel_Price", "MarkDown1", "MarkDown2",
        "MarkDown3", "MarkDown4", "MarkDown5", "CPI", "Unemployment",
        "week_of_year", "month",
    ]
    df = pd.read_parquet(OUT_WAL, columns=cols)
    note(f"loaded {len(df):,} rows, {df['Date'].nunique()} unique dates")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Dept", "Date"], kind="mergesort")
    ent = ["Store", "Dept"]

    df["y"] = df["Weekly_Sales"].astype("float64")
    g = df.groupby(ent, sort=False)["y"]
    for k in (1, 4, 8, 52):
        df[f"y_lag{k}"] = g.shift(k)

    # model lag/rolling features (past-only). lag52 falls back to lag4 where
    # history is shorter than 52 weeks (documented, still past-only).
    # min_periods=13 on the 52-week roll keeps early history usable while
    # still using only past values (documented partial-window mean).
    spec = [("lag", 1), ("lag", 4), ("lag", 8), ("lag", 52),
            ("roll", 4), ("roll", 13), ("roll", 52, 13)]
    df = add_lag_roll(df, ent, "y", "Date", spec, "wal")
    df["wal_lag52"] = df["wal_lag52"].fillna(df["wal_lag4"])

    # MarkDown1-5: structural nulls -> 0 fill + explicit missingness indicator
    md_cols = [f"MarkDown{i}" for i in range(1, 6)]
    df["has_markdown"] = df[md_cols].notna().any(axis=1).astype("int8")
    for c in md_cols:
        df[c] = df[c].fillna(0.0)

    df["IsHoliday"] = df["IsHoliday"].astype("int8")
    df["store_type_code"] = df["Type"].astype("category").cat.codes.astype("int8")

    feature_cols = [
        "week_of_year", "month", "IsHoliday", "store_type_code", "Size",
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        "has_markdown",
        "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
        "wal_lag1", "wal_lag4", "wal_lag8", "wal_lag52",
        "wal_roll4", "wal_roll13", "wal_roll52",
    ]
    df["entity"] = (
        df["Store"].astype(str) + "|" + df["Dept"].astype(str)
    )
    return df, ent, feature_cols, "y_lag1", "y_lag52", "Date", md_cols


# ------------------------------------------------------------- modelling
def seasonal_naive_pred(df, primary_col, fallback_col=None):
    """Seasonal-naive: primary lag, optional fallback lag where primary is NaN.

    Favorita -> 7-day naive (y_lag7). Walmart -> 52-week naive with a
    4-week fallback when a series has < 52 weeks of history.
    """
    primary = df[primary_col].to_numpy(dtype="float64")
    if fallback_col is None:
        return primary
    fallback = df[fallback_col].to_numpy(dtype="float64")
    return np.where(np.isnan(primary), fallback, primary)


def run_dataset(name, df, ent_cols, feature_cols, date_col,
                pers_col, seas_col, seas_lag4_col=None, md_cols=None):
    note("")
    note("#" * 72)
    note(f"{name.upper()} PIPELINE")
    note("#" * 72)

    df, split_meta = chronological_split(df, date_col)
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        note(
            f"  {s:5s}: {len(sub):>9,} rows | "
            f"{sub[date_col].min().date()} -> {sub[date_col].max().date()}"
        )
    note(f"  split meta: {json.dumps(split_meta)}")

    # drop rows with NaN model features (first windows of each entity)
    feat_df = df.dropna(subset=feature_cols)
    note(
        f"  rows dropped for NaN features (series warm-up): "
        f"{len(df) - len(feat_df):,} ({100*(len(df)-len(feat_df))/len(df):.2f}%)"
    )
    for s in ("train", "val", "test"):
        sub = feat_df[feat_df["split"] == s]
        note(f"    usable {s:5s}: {len(sub):>9,} rows")

    X_all = feat_df[feature_cols].astype("float32")
    y_all = feat_df["y"].to_numpy(dtype="float64")
    split_arr = feat_df["split"].to_numpy()
    # slim frame kept for plots/metrics only (drops bulky raw string cols)
    slim_df = feat_df[[date_col, "entity", "y", "split"]].copy()
    tr = split_arr == "train"
    va = split_arr == "val"
    te = split_arr == "test"

    # ------------------------------------------------ baselines
    note("")
    note("  Baselines (computed on val/test):")
    results = {}
    baseline_specs = {
        "persistence": feat_df[pers_col].to_numpy(dtype="float64"),
        "seasonal_naive": seasonal_naive_pred(
            feat_df, seas_col, seas_lag4_col
        ).astype("float64"),
    }
    for bname, pred_all in baseline_specs.items():
        results[bname] = {}
        for sname, mask in (("val", va), ("test", te)):
            m = mask & ~np.isnan(pred_all)
            yt, yp = y_all[m], pred_all[m]
            results[bname][sname] = eval_block(yt, yp)
            note(
                f"    {bname:15s} {sname:4s}: MAE={results[bname][sname]['mae']:>12,.2f} "
                f"RMSE={results[bname][sname]['rmse']:>12,.2f} "
                f"RMSLE={results[bname][sname]['rmsle']}"
            )

    # ------------------------------------------------ ML models
    models = {}
    Xtr, ytr = X_all[tr], y_all[tr]

    # Ridge on the full training set (linear solve is cheap even at 3M rows)
    note("")
    note(f"  Training Ridge on {len(Xtr):,} train rows x {Xtr.shape[1]} features")
    t0 = time.time()
    ridge = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=1.0, random_state=RANDOM_STATE),
    )
    ridge.fit(Xtr, ytr)
    note(f"    fit in {time.time()-t0:.1f}s")
    models["ridge"] = ridge

    # HistGradientBoosting: memory-safe cap via uniform subsample of train
    rng = np.random.default_rng(RANDOM_STATE)
    if len(Xtr) > HGB_MAX_TRAIN_ROWS:
        idx = np.sort(rng.choice(len(Xtr), HGB_MAX_TRAIN_ROWS, replace=False))
        Xtr_h, ytr_h = Xtr.iloc[idx], ytr[idx]
        note(
            f"  Training HistGradientBoosting on SUBSAMPLE of "
            f"{len(Xtr_h):,}/{len(Xtr):,} train rows "
            f"(uniform random, seed={RANDOM_STATE}; cap={HGB_MAX_TRAIN_ROWS:,})"
        )
    else:
        Xtr_h, ytr_h = Xtr, ytr
        note(f"  Training HistGradientBoosting on all {len(Xtr_h):,} train rows")
    t0 = time.time()
    hgb = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )
    hgb.fit(Xtr_h, ytr_h)
    note(
        f"    fit in {time.time()-t0:.1f}s "
        f"(n_iter={getattr(hgb, 'n_iter_', '?')})"
    )
    models["hgb"] = hgb

    # predict in chunks to bound memory on the ~1M+ row eval sets
    def predict_chunked(model, X, chunk=200_000):
        parts = []
        for i in range(0, len(X), chunk):
            parts.append(model.predict(X.iloc[i:i + chunk]))
        return np.concatenate(parts)

    note("")
    note("  Model evaluation:")
    preds = {}
    for mname, model in models.items():
        preds[mname] = predict_chunked(model, X_all)
        results[mname] = {}
        for sname, mask in (("val", va), ("test", te)):
            yt, yp = y_all[mask], preds[mname][mask]
            results[mname][sname] = eval_block(yt, yp)
            r = results[mname][sname]
            note(
                f"    {mname:6s} {sname:4s}: MAE={r['mae']:>12,.2f} "
                f"RMSE={r['rmse']:>12,.2f} "
                f"RMSLE={r['rmsle']}"
            )

    # persist artifacts + a compact per-row test prediction file for plots
    os.makedirs(MODELS_DIR, exist_ok=True)
    for mname, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}_{mname}.joblib")
        joblib.dump({"model": model, "features": feature_cols}, path)
        note(f"  saved {path}")

    return {
        "split_meta": split_meta,
        "feature_cols": feature_cols,
        "n_rows_total": int(len(df)),
        "n_rows_usable": int(len(feat_df)),
        "rows_dropped_warmup": int(len(df) - len(feat_df)),
        "results": results,
        "df": slim_df,
        "y_all": y_all,
        "split_arr": split_arr,
        "preds": preds,
        "date_col": date_col,
    }


# ----------------------------------------------------------------- plots
def make_plots(name, bundle, target_col_label):
    os.makedirs(CHART_DIR, exist_ok=True)
    df = bundle["df"]
    date_col = bundle["date_col"]
    te = bundle["split_arr"] == "test"
    test_df = df.loc[te, [date_col, "entity", "y"]].copy()
    test_df["date"] = pd.to_datetime(test_df[date_col])

    # aggregate to per-date totals for a readable actual-vs-pred chart
    freq = "D" if name == "favorita" else "W"
    agg = test_df.groupby("date")["y"].sum()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(agg.index, agg.values, label="Actual", linewidth=1.6)
    for mname, pred_all in bundle["preds"].items():
        tmp = test_df.copy()
        tmp["pred"] = pred_all[te]
        p = tmp.groupby("date")["pred"].sum()
        ax.plot(p.index, p.values, label=f"{mname} pred", linewidth=1.2,
                alpha=0.85)
    ax.set_title(f"{name.title()} - test-window totals: actual vs predicted")
    ax.set_xlabel("date"); ax.set_ylabel("total sales")
    ax.legend(); fig.tight_layout()
    p1 = os.path.join(CHART_DIR, f"{name}_actual_vs_pred.png")
    fig.savefig(p1, dpi=120); plt.close(fig)

    # metric comparison bar chart (test split)
    res = bundle["results"]
    methods = list(res.keys())
    mae_v = [res[m]["test"]["mae"] for m in methods]
    rmse_v = [res[m]["test"]["rmse"] for m in methods]
    x = np.arange(len(methods)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, mae_v, w, label="MAE")
    ax.bar(x + w / 2, rmse_v, w, label="RMSE")
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_title(f"{name.title()} - test-set error comparison")
    ax.set_ylabel(target_col_label); ax.legend(); fig.tight_layout()
    p2 = os.path.join(CHART_DIR, f"{name}_model_comparison.png")
    fig.savefig(p2, dpi=120); plt.close(fig)

    note(f"  chart: {p1}")
    note(f"  chart: {p2}")


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)

    note("Week 4 - ML Model Phase 1")
    note(f"Run timestamp: {pd.Timestamp.now()}")
    note(f"Versions: {json.dumps(package_versions())}")
    note(
        "Inputs: output/favorita_clean.parquet, output/walmart_clean.parquet "
        "(local parquet; no HDFS)"
    )
    note(
        "NOTE: no semi-structured weather JSON/JSONL file exists for Favorita; "
        "weather features/comparisons intentionally omitted (not fabricated)."
    )
    note(
        "NOTE: stock-on-hand is not available in either dataset; inventory "
        "constraints are out of scope for Phase 1."
    )

    fav_df, fav_ent, fav_feats, fav_pers, fav_seas, fav_date = build_favorita()
    fav = run_dataset(
        "favorita", fav_df, fav_ent, fav_feats, fav_date,
        fav_pers, fav_seas,
    )
    del fav_df

    wal_df, wal_ent, wal_feats, wal_pers, wal_seas, wal_date, wal_md = (
        build_walmart()
    )
    wal = run_dataset(
        "walmart", wal_df, wal_ent, wal_feats, wal_date,
        "y_lag1", wal_seas, seas_lag4_col="y_lag4",
    )
    del wal_df

    make_plots("favorita", fav, "sales")
    make_plots("walmart", wal, "weekly sales")

    # ------------------------------------------------------------- outputs
    metrics = {
        "run_timestamp": str(pd.Timestamp.now()),
        "versions": package_versions(),
        "config": {
            "train_frac": TRAIN_FRAC,
            "val_frac": VAL_FRAC,
            "random_state": RANDOM_STATE,
            "hgb_max_train_rows": HGB_MAX_TRAIN_ROWS,
            "split_method": "chronological unique-date quantiles, no shuffle",
        },
        "datasets": {},
        "limitations": [
            "No weather JSON/JSONL source exists; weather features omitted.",
            "Stock-on-hand unavailable; inventory constraints not modelled.",
            "Favorita dcoilwtico is a forward/backward-filled external estimate.",
            "Favorita transactions has 245,784 nulls -> -1 sentinel + indicator.",
            "Walmart MarkDown1-5 structural nulls -> 0 fill + has_markdown flag.",
            "Walmart Weekly_Sales contains negative values; RMSLE reported as "
            "null where negatives occur.",
            "HistGradientBoosting trained on a uniform subsample when the "
            "training set exceeds the row cap (see per-dataset notes).",
            "Walmart wal_lag52 falls back to wal_lag4 where <52wk history; "
            "wal_roll52 uses min_periods=13 (partial windows, past-only).",
            "High-cardinality IDs (store_nbr, Dept, city/state) excluded from "
            "features; entity fixed effects deferred to a later phase.",
        ],
    }

    for key, bundle, ent_cols in (
        ("favorita", fav, ["store_nbr", "family"]),
        ("walmart", wal, ["Store", "Dept"]),
    ):
        metrics["datasets"][key] = {
            "entity_columns": ent_cols,
            "grain": "daily" if key == "favorita" else "weekly",
            "split": bundle["split_meta"],
            "n_rows_total": bundle["n_rows_total"],
            "n_rows_usable": bundle["n_rows_usable"],
            "rows_dropped_warmup": bundle["rows_dropped_warmup"],
            "feature_columns": bundle["feature_cols"],
            "results": bundle["results"],
        }

    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    note(f"wrote {METRICS_JSON}")

    header = [
        "Week 4 - Machine Learning Model Phase 1 - Summary Report",
        "=" * 72,
    ]
    with open(REPORT_TXT, "w") as f:
        f.write("\n".join(header + REPORT_LINES) + "\n")
    note(f"wrote {REPORT_TXT}")
    note(f"total runtime {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
