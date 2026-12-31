# -*- coding: utf-8 -*-
"""
Week 5 - Machine Learning Model, Phase 2
=========================================
Builds on Phase 1 (scripts/06_modeling_phase1.py) WITHOUT modifying it.
Reuses its leakage-safe feature engineering and the identical chronological
70/15/15 unique-date split, then adds:

  * Leakage-safe entity-aware features: smoothed train-only entity target
    mean/std, entity row count, and entity promo/holiday rates.
  * TimeSeriesSplit cross-validation on the training window.
  * Tuned Ridge (alpha grid), tuned HistGradientBoosting (3 configs,
    600K-row budget for Favorita vs Phase 1's 300K), HistGB absolute_error,
    and ExtraTreesRegressor as the additional model family.
  * Phase 1 vs Phase 2 comparison metrics.

Outputs (nothing from Week 4 is overwritten):
  models/{favorita,walmart}_phase2_*.joblib
  reports/week5_metrics.json
  reports/week5_modeling_report.txt
  output/ml_charts_phase2/*.png

Run from the project root:
    python scripts/07_modeling_phase2.py
"""

import importlib.util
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
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
CHART_DIR = os.path.join(PROJECT_ROOT, "output", "ml_charts_phase2")
METRICS_JSON = os.path.join(REPORTS_DIR, "week5_metrics.json")
REPORT_TXT = os.path.join(REPORTS_DIR, "week5_modeling_report.txt")
PHASE1_METRICS = os.path.join(REPORTS_DIR, "week4_metrics.json")

RANDOM_STATE = 42
HGB_BUDGET = 600_000        # Phase 2 Favorita budget (Phase 1 used 300K)
ET_MAX_TRAIN_ROWS = 200_000 # ExtraTrees memory-safe cap
SMOOTH_K = 20               # entity-stat smoothing prior strength
TSS_SPLITS = 4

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


# ------------------------------------------------- load phase 1 module
def load_phase1():
    path = os.path.join(SCRIPTS_DIR, "06_modeling_phase1.py")
    spec = importlib.util.spec_from_file_location("phase1_modeling", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P1 = load_phase1()
mae, rmse, rmsle = P1.mae, P1.rmse, P1.rmsle
eval_block = P1.eval_block


# ------------------------------------------------- entity stat helpers
def entity_stat_maps(train_df, entity_col, target, rate_cols, k=SMOOTH_K):
    """Smoothed train-only per-entity statistics.

    Returns (maps_dict, globals_dict). Every statistic is computed ONLY on
    the provided training rows, so mapping them onto val/test/fold rows is
    leakage-free.
    """
    glob = {"y_mean": float(train_df[target].mean()),
            "y_std": float(train_df[target].std()),
            "rates": {}}
    agg = train_df.groupby(entity_col)[target].agg(["sum", "count", "std"])
    cnt = agg["count"]
    maps = {
        "ent_y_mean": ((agg["sum"] + k * glob["y_mean"]) / (cnt + k)),
        "ent_y_std": agg["std"].fillna(glob["y_std"]),
        "ent_count": cnt.astype("float64"),
    }
    for c in rate_cols:
        r = train_df.groupby(entity_col)[c].mean()
        g_rate = float(train_df[c].mean())
        glob["rates"][c] = g_rate
        maps[f"ent_{c}_rate"] = (r * cnt + k * g_rate) / (cnt + k)
    return maps, glob


def apply_entity_maps(df, maps, glob, entity_col, feature_names):
    """Add entity-stat columns to df via map (no merge; fast)."""
    for name in feature_names:
        if name == "ent_y_mean":
            df[name] = df[entity_col].map(maps["ent_y_mean"]).fillna(glob["y_mean"])
        elif name == "ent_y_std":
            df[name] = df[entity_col].map(maps["ent_y_std"]).fillna(glob["y_std"])
        elif name == "ent_count":
            df[name] = df[entity_col].map(maps["ent_count"]).fillna(0.0)
        else:
            key = name[len("ent_"):-len("_rate")]
            glob_rate = glob.get("rates", {}).get(key, 0.0)
            df[name] = (
                df[entity_col].map(maps[name]).fillna(glob_rate)
            )
    return df


def entity_feature_names(rate_cols):
    return ["ent_y_mean", "ent_y_std", "ent_count"] + [
        f"ent_{c}_rate" for c in rate_cols
    ]


# ------------------------------------------------------------- modelling
def predict_chunked(model, X, chunk=200_000):
    parts = []
    for i in range(0, len(X), chunk):
        parts.append(model.predict(X.iloc[i:i + chunk]))
    return np.concatenate(parts)


def fit_ridge(Xtr, ytr, alpha):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha, random_state=RANDOM_STATE),
    ).fit(Xtr, ytr)


def fit_hgb(Xtr, ytr, cfg, seed=RANDOM_STATE):
    return HistGradientBoostingRegressor(random_state=seed, **cfg).fit(Xtr, ytr)


def fit_extratrees(Xtr, ytr):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesRegressor(
            n_estimators=150,
            max_features="sqrt",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    ).fit(Xtr, ytr)


def subsample_idx(n, cap, seed=RANDOM_STATE):
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, cap, replace=False))


HGB_CONFIGS = {
    "hgb_balanced": dict(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1,
    ),
    "hgb_deep": dict(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
        min_samples_leaf=20, l2_regularization=0.5,
        early_stopping=True, validation_fraction=0.1,
    ),
    "hgb_regularized": dict(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=5.0,
        early_stopping=True, validation_fraction=0.1,
    ),
}

HGB_L1_CONFIG = dict(
    loss="absolute_error", max_iter=300, learning_rate=0.06,
    max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
    early_stopping=True, validation_fraction=0.1,
)


# ------------------------------------------------------------- pipeline
def run_phase2(name, df, feature_cols_p1, date_col, pers_col, seas_col,
               seas_lag4_col, rate_cols):
    note("")
    note("#" * 72)
    note(f"{name.upper()} PHASE 2")
    note("#" * 72)

    # identical chronological split as Phase 1
    df, split_meta = P1.chronological_split(df, date_col)
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        note(
            f"  {s:5s}: {len(sub):>9,} rows | "
            f"{sub[date_col].min().date()} -> {sub[date_col].max().date()}"
        )
    note("  split identical to Phase 1 (70/15/15 chronological, no shuffle)")

    feat_df = df.dropna(subset=feature_cols_p1).copy()
    note(
        f"  rows dropped for Phase-1-feature warm-up NaN: "
        f"{len(df) - len(feat_df):,} ({100*(len(df)-len(feat_df))/len(df):.2f}%)"
    )

    # ---- leakage-safe entity stats from TRAIN rows only
    ent_names = entity_feature_names(rate_cols)
    tr_mask = (feat_df["split"] == "train").to_numpy()
    maps, glob = entity_stat_maps(
        feat_df[feat_df["split"] == "train"], "entity", "y", rate_cols
    )
    feat_df = apply_entity_maps(
        feat_df, maps, glob, "entity", ent_names
    )
    feature_cols = feature_cols_p1 + ent_names
    note(f"  entity features added (train-only, smoothed k={SMOOTH_K}): "
         f"{ent_names}")

    X_all = feat_df[feature_cols].astype("float32")
    y_all = feat_df["y"].to_numpy(dtype="float64")
    split_arr = feat_df["split"].to_numpy()
    tr, va, te = split_arr == "train", split_arr == "val", split_arr == "test"
    Xtr, ytr = X_all[tr], y_all[tr]
    Xva, yva = X_all[va], y_all[va]
    Xte, yte = X_all[te], y_all[te]
    note(f"  usable rows -> train {len(Xtr):,} | val {len(Xva):,} | "
         f"test {len(Xte):,}; features {X_all.shape[1]}")

    results = {}
    preds = {}
    models = {}

    # ---- baselines (same as Phase 1 for apples-to-apples)
    note("")
    note("  Baselines (unchanged from Phase 1):")
    base_preds = {
        "persistence": feat_df[pers_col].to_numpy(dtype="float64"),
        "seasonal_naive": P1.seasonal_naive_pred(
            feat_df, seas_col, seas_lag4_col
        ).astype("float64"),
    }
    for bname, pall in base_preds.items():
        results[bname] = {}
        for sname, mask, yy in (("val", va, yva), ("test", te, yte)):
            m = mask & ~np.isnan(pall)
            results[bname][sname] = eval_block(y_all[m], pall[m])
            r = results[bname][sname]
            note(f"    {bname:15s} {sname:4s}: MAE={r['mae']:>12,.2f} "
                 f"RMSE={r['rmse']:>12,.2f} RMSLE={r['rmsle']}")

    # ---- Ridge alpha tuning on validation
    note("")
    note("  Ridge alpha tuning (val MAE):")
    alpha_results = {}
    best_alpha, best_mae = None, np.inf
    for alpha in (0.1, 1.0, 10.0, 100.0):
        m = fit_ridge(Xtr, ytr, alpha)
        pv = predict_chunked(m, Xva)
        r = eval_block(yva, pv)
        alpha_results[str(alpha)] = {"val": r}
        note(f"    alpha={alpha:<6} val MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f}")
        if r["mae"] < best_mae:
            best_mae, best_alpha = r["mae"], alpha
    note(f"    -> selected alpha={best_alpha}")
    ridge = fit_ridge(Xtr, ytr, best_alpha)
    models["ridge"] = ridge
    results["ridge"] = {}
    for sname, XX, yy in (("val", Xva, yva), ("test", Xte, yte)):
        pv = predict_chunked(ridge, XX)
        preds[f"ridge_{sname}"] = pv
        results["ridge"][sname] = eval_block(yy, pv)
        r = results["ridge"][sname]
        note(f"    ridge   {sname:4s}: MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f} RMSLE={r['rmsle']}")

    # ---- HistGB config tuning on validation (600K budget)
    note("")
    note(f"  HistGB tuning ({HGB_BUDGET:,}-row budget, val MAE):")
    idx_h = subsample_idx(len(Xtr), HGB_BUDGET)
    Xtr_h, ytr_h = Xtr.iloc[idx_h], ytr[idx_h]
    hgb_results = {}
    best_cfg, best_hgb_mae = None, np.inf
    best_hgb = None
    for cfg_name, cfg in HGB_CONFIGS.items():
        t0 = time.time()
        m = fit_hgb(Xtr_h, ytr_h, cfg)
        pv = predict_chunked(m, Xva)
        r = eval_block(yva, pv)
        hgb_results[cfg_name] = {"val": r,
                                 "fit_seconds": round(time.time() - t0, 1)}
        note(f"    {cfg_name:18s} val MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f} ({time.time()-t0:.1f}s)")
        if r["mae"] < best_hgb_mae:
            best_hgb_mae, best_cfg, best_hgb = r["mae"], cfg_name, m
    note(f"    -> selected {best_cfg}")
    models["hgb"] = best_hgb
    results["hgb"] = {}
    for sname, XX, yy in (("val", Xva, yva), ("test", Xte, yte)):
        pv = predict_chunked(best_hgb, XX)
        preds[f"hgb_{sname}"] = pv
        results["hgb"][sname] = eval_block(yy, pv)
        r = results["hgb"][sname]
        note(f"    hgb     {sname:4s}: MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f} RMSLE={r['rmsle']}")

    # ---- HistGB absolute_error (MAE-aligned loss)
    note("")
    note("  HistGB loss='absolute_error' (same budget):")
    t0 = time.time()
    hgb_l1 = fit_hgb(Xtr_h, ytr_h, HGB_L1_CONFIG)
    models["hgb_l1"] = hgb_l1
    results["hgb_l1"] = {}
    for sname, XX, yy in (("val", Xva, yva), ("test", Xte, yte)):
        pv = predict_chunked(hgb_l1, XX)
        preds[f"hgb_l1_{sname}"] = pv
        results["hgb_l1"][sname] = eval_block(yy, pv)
        r = results["hgb_l1"][sname]
        note(f"    hgb_l1  {sname:4s}: MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f} RMSLE={r['rmsle']}")
    note(f"    fit in {time.time()-t0:.1f}s")

    # ---- ExtraTrees (additional model family, capped subsample)
    note("")
    note(f"  ExtraTreesRegressor (n=150, subsample cap {ET_MAX_TRAIN_ROWS:,}):")
    idx_et = subsample_idx(len(Xtr), ET_MAX_TRAIN_ROWS)
    t0 = time.time()
    et = fit_extratrees(Xtr.iloc[idx_et], ytr[idx_et])
    models["extratrees"] = et
    note(f"    fit in {time.time()-t0:.1f}s on {len(idx_et):,} rows")
    results["extratrees"] = {}
    for sname, XX, yy in (("val", Xva, yva), ("test", Xte, yte)):
        pv = predict_chunked(et, XX)
        preds[f"extratrees_{sname}"] = pv
        results["extratrees"][sname] = eval_block(yy, pv)
        r = results["extratrees"][sname]
        note(f"    et      {sname:4s}: MAE={r['mae']:>12,.2f} "
             f"RMSE={r['rmse']:>12,.2f} RMSLE={r['rmsle']}")

    # ---- TimeSeriesSplit CV on the training window
    note("")
    note(f"  TimeSeriesSplit({TSS_SPLITS}) on training window "
         f"(entity stats recomputed per fold):")
    cv_df = feat_df[feat_df["split"] == "train"].sort_values(date_col)
    cv_X = cv_df[feature_cols]
    cv_y = cv_df["y"].to_numpy(dtype="float64")
    cv_entity = cv_df["entity"]
    cv_results = {"ridge": [], "hgb": []}
    tss = TimeSeriesSplit(n_splits=TSS_SPLITS)
    for fold, (fit_idx, val_idx) in enumerate(tss.split(cv_X)):
        fold_note = f"    fold {fold}: train={len(fit_idx):,} val={len(val_idx):,}"
        # entity stats strictly from fold-train rows
        fmaps, fglob = entity_stat_maps(
            cv_df.iloc[fit_idx], "entity", "y", rate_cols
        )
        Xfv = apply_entity_maps(
            cv_df.iloc[val_idx].copy(), fmaps, fglob, "entity", ent_names
        )[feature_cols].astype("float32")
        Xft = apply_entity_maps(
            cv_df.iloc[fit_idx].copy(), fmaps, fglob, "entity", ent_names
        )[feature_cols].astype("float32")
        yfv = cv_y[val_idx]
        # ridge on full fold-train (linear solve is cheap)
        mr = fit_ridge(Xft, cv_y[fit_idx], best_alpha)
        pr = predict_chunked(mr, Xfv)
        rr = eval_block(yfv, pr)
        cv_results["ridge"].append(rr)
        # hgb on capped subsample of fold-train
        hidx = subsample_idx(len(Xft), HGB_BUDGET)
        mh = fit_hgb(Xft.iloc[hidx], cv_y[fit_idx][hidx],
                     HGB_CONFIGS[best_cfg])
        ph = predict_chunked(mh, Xfv)
        rh = eval_block(yfv, ph)
        cv_results["hgb"].append(rh)
        note(f"{fold_note} | ridge MAE={rr['mae']:,.2f} "
             f"RMSE={rr['rmse']:,.2f} | hgb MAE={rh['mae']:,.2f} "
             f"RMSE={rh['rmse']:,.2f}")
    cv_summary = {
        m: {
            "mae_mean": float(np.mean([f["mae"] for f in folds])),
            "mae_std": float(np.std([f["mae"] for f in folds])),
            "rmse_mean": float(np.mean([f["rmse"] for f in folds])),
            "rmse_std": float(np.std([f["rmse"] for f in folds])),
            "folds": folds,
        }
        for m, folds in cv_results.items()
    }
    for m, s in cv_summary.items():
        note(f"    {m} CV: MAE={s['mae_mean']:,.2f}+-{s['mae_std']:,.2f} "
             f"RMSE={s['rmse_mean']:,.2f}+-{s['rmse_std']:,.2f}")

    # ---- persist
    os.makedirs(MODELS_DIR, exist_ok=True)
    for mname, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}_phase2_{mname}.joblib")
        joblib.dump({"model": model, "features": feature_cols,
                     "phase": 2, "selected": {
                         "ridge_alpha": best_alpha,
                         "hgb_config": best_cfg,
                     }}, path)
        note(f"  saved {path}")

    slim_df = feat_df[[date_col, "entity", "y", "split"]].copy()

    return {
        "split_meta": split_meta,
        "feature_cols": feature_cols,
        "entity_features": ent_names,
        "n_rows_total": int(len(df)),
        "n_rows_usable": int(len(feat_df)),
        "rows_dropped_warmup": int(len(df) - len(feat_df)),
        "results": results,
        "ridge_alpha_selection": {"best": best_alpha, "all": alpha_results},
        "hgb_config_selection": {"best": best_cfg, "all": hgb_results},
        "timeseries_cv": cv_summary,
        "df": slim_df,
        "split_arr": split_arr,
        "date_col": date_col,
        "test_preds": {k: v for k, v in preds.items() if k.endswith("_test")},
        "val_preds": {k: v for k, v in preds.items() if k.endswith("_val")},
        "te_mask": te,
        "va_mask": va,
        "y_all": y_all,
    }


# ----------------------------------------------------------------- plots
def make_plots(name, bundle):
    os.makedirs(CHART_DIR, exist_ok=True)
    df = bundle["df"]
    date_col = bundle["date_col"]
    te = bundle["te_mask"]
    test_df = df.loc[te, [date_col, "entity", "y"]].copy()
    test_df["date"] = pd.to_datetime(test_df[date_col])
    freq = "D" if name == "favorita" else "W"

    fig, ax = plt.subplots(figsize=(10, 4))
    agg = test_df.groupby("date")["y"].sum()
    ax.plot(agg.index, agg.values, label="Actual", linewidth=1.6)
    for mname, pred in bundle["test_preds"].items():
        tmp = test_df.copy()
        tmp["pred"] = pred
        p = tmp.groupby("date")["pred"].sum()
        ax.plot(p.index, p.values, label=mname.replace("_test", ""),
                linewidth=1.1, alpha=0.85)
    ax.set_title(f"{name.title()} Phase 2 - test-window totals: "
                 f"actual vs predicted")
    ax.set_xlabel("date"); ax.set_ylabel("total sales")
    ax.legend(); fig.tight_layout()
    p1 = os.path.join(CHART_DIR, f"{name}_phase2_actual_vs_pred.png")
    fig.savefig(p1, dpi=120); plt.close(fig)

    res = bundle["results"]
    methods = list(res.keys())
    mae_v = [res[m]["test"]["mae"] for m in methods]
    rmse_v = [res[m]["test"]["rmse"] for m in methods]
    x = np.arange(len(methods)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, mae_v, w, label="MAE")
    ax.bar(x + w / 2, rmse_v, w, label="RMSE")
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_title(f"{name.title()} Phase 2 - test-set error comparison")
    ax.set_ylabel("sales"); ax.legend(); fig.tight_layout()
    p2 = os.path.join(CHART_DIR, f"{name}_phase2_comparison.png")
    fig.savefig(p2, dpi=120); plt.close(fig)

    note(f"  chart: {p1}")
    note(f"  chart: {p2}")


# ------------------------------------------------------- phase1 compare
def load_phase1_results():
    if not os.path.exists(PHASE1_METRICS):
        return {}
    with open(PHASE1_METRICS) as f:
        d = json.load(f)
    out = {}
    for ds, body in d.get("datasets", {}).items():
        out[ds] = body.get("results", {})
    return out


def delta_table(p1res, p2res):
    """Phase1 vs Phase2 test metrics for shared method names."""
    rows = []
    for m in p2res:
        if m in p1res and "test" in p1res[m] and "test" in p2res[m]:
            for metric in ("mae", "rmse", "rmsle"):
                a = p1res[m]["test"].get(metric)
                b = p2res[m]["test"].get(metric)
                if a is None or b is None:
                    continue
                rows.append((m, metric, a, b, b - a))
    return rows


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(CHART_DIR, exist_ok=True)

    note("Week 5 - ML Model Phase 2")
    note(f"Run timestamp: {pd.Timestamp.now()}")
    note(f"Versions: {json.dumps(package_versions())}")
    note("Phase 1 artifacts preserved untouched "
         "(scripts/06, models/* non-phase2, reports/week4_*, "
         "output/ml_charts/*).")
    note("NOTE: no weather JSON/JSONL source exists; weather features "
         "remain omitted. Stock-on-hand unavailable - not claimed.")
    note("NOTE: Walmart RMSLE stays n/a (negative Weekly_Sales rows).")

    # ---------------- favorita
    fav_df, fav_ent, fav_feats, fav_pers, fav_seas, fav_date = (
        P1.build_favorita()
    )
    fav = run_phase2(
        "favorita", fav_df, fav_feats, fav_date,
        fav_pers, fav_seas, None,
        rate_cols=["onpromotion"],
    )
    del fav_df
    make_plots("favorita", fav)

    # ---------------- walmart
    (wal_df, wal_ent, wal_feats, wal_pers, wal_seas, wal_date,
     wal_md) = P1.build_walmart()
    wal = run_phase2(
        "walmart", wal_df, wal_feats, wal_date,
        "y_lag1", wal_seas, "y_lag4",
        rate_cols=["IsHoliday"],
    )
    del wal_df
    make_plots("walmart", wal)

    # ---------------- metrics json
    p1res = load_phase1_results()
    metrics = {
        "run_timestamp": str(pd.Timestamp.now()),
        "versions": package_versions(),
        "runtime_seconds": round(time.time() - t_start, 1),
        "config": {
            "split": "chronological 70/15/15 unique-date (same as Phase 1)",
            "random_state": RANDOM_STATE,
            "hgb_budget_rows": HGB_BUDGET,
            "extratrees_max_train_rows": ET_MAX_TRAIN_ROWS,
            "entity_smoothing_k": SMOOTH_K,
            "timeseries_split_folds": TSS_SPLITS,
        },
        "datasets": {},
        "phase1_vs_phase2_test": {},
        "limitations": [
            "No weather JSON/JSONL source exists; weather features omitted.",
            "Stock-on-hand unavailable; no replenishment optimisation claimed.",
            "Walmart Weekly_Sales has negative rows -> RMSLE null/n/a.",
            "Favorita dcoilwtico is a forward/backward-filled estimate.",
            "Favorita transactions nulls -> -1 sentinel + indicator.",
            "Walmart MarkDown1-5 structural nulls -> 0 fill + has_markdown.",
            "Entity stats are smoothed train/fold-train means - no leakage, "
            "but they encode average entity behaviour, not per-row demand.",
            "HistGB/ExtraTrees trained on capped uniform subsamples "
            f"(HGB {HGB_BUDGET:,}, ET {ET_MAX_TRAIN_ROWS:,} rows).",
            "High-cardinality IDs and city/state still excluded.",
        ],
    }

    for key, bundle in (("favorita", fav), ("walmart", wal)):
        metrics["datasets"][key] = {
            "grain": "daily" if key == "favorita" else "weekly",
            "split": bundle["split_meta"],
            "n_rows_total": bundle["n_rows_total"],
            "n_rows_usable": bundle["n_rows_usable"],
            "rows_dropped_warmup": bundle["rows_dropped_warmup"],
            "feature_columns": bundle["feature_cols"],
            "entity_features": bundle["entity_features"],
            "ridge_alpha_selection": bundle["ridge_alpha_selection"],
            "hgb_config_selection": bundle["hgb_config_selection"],
            "timeseries_cv": bundle["timeseries_cv"],
            "results": bundle["results"],
        }
        p2test = {m: v["test"] for m, v in bundle["results"].items()}
        p1test = p1res.get(key, {})
        comp = {}
        for m, p2m in p2test.items():
            p1m = p1test.get(m)
            if p1m is None:
                # map phase-2 model names back to phase-1 where sensible
                alias = {"hgb": "hgb", "ridge": "ridge"}.get(m)
                p1m = p1test.get(alias) if alias else None
            comp[m] = {
                "phase2_test": p2m,
                "phase1_test": p1m,
                "delta": (
                    {k: p2m[k] - p1m[k] for k in ("mae", "rmse")
                     if k in p2m and k in p1m and p1m.get(k) is not None
                     and p2m.get(k) is not None}
                    if p1m else None
                ),
            }
        metrics["phase1_vs_phase2_test"][key] = comp

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    note(f"wrote {METRICS_JSON}")

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join([
            "Week 5 - Machine Learning Model Phase 2 - Summary Report",
            "=" * 72,
        ] + REPORT_LINES) + "\n")
    note(f"wrote {REPORT_TXT}")
    note(f"total runtime {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
