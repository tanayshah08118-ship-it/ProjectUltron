import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def clip_prob(p, eps=1e-15):
    return np.clip(p, eps, 1.0 - eps)


def main():
    parser = argparse.ArgumentParser(description="Axios v6: Optuna + 10-Fold CV")
    parser.add_argument("--skip-tune", action="store_true", help="Load cached v6_best_params.json instead of tuning")
    parser.add_argument("--xgb-trials", type=int, default=30)
    parser.add_argument("--lgb-trials", type=int, default=30)
    parser.add_argument("--lgb-unm-trials", type=int, default=25)
    parser.add_argument("--cb-trials", type=int, default=16)
    args = parser.parse_args()

    t_start = time.time()

    # 1: DYNAMIC PATHS & LOAD DATA
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR
    SUB_DIR = BASE_DIR / "submissions"
    PARAMS_PATH = DATA_DIR / "v6_best_params.json"

    train = pd.read_csv(DATA_DIR / "train(1).csv")
    test = pd.read_csv(DATA_DIR / "test(1).csv")
    sample_sub = pd.read_csv(SUB_DIR / "sample_submission.csv")
    y = train["y"].values

    print(f"Train: {train.shape} | Test: {test.shape} | Pos rate: {y.mean():.4f}", flush=True)

    # 2: CAMPAIGN DATES, MULTI-HOP ENTITY GRAPH (g1) & WAVE CONTEXT (g4)
    full = pd.concat([
        train.drop(columns=["y"]).assign(is_tr=1, orig_idx=np.arange(len(train))),
        test.assign(is_tr=0, orig_idx=np.arange(len(test)))
    ], ignore_index=True).sort_values("id").reset_index(drop=True)

    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }
    full["month_num"] = full["month"].map(month_map)
    full["month_sin"] = np.sin(2 * np.pi * full["month_num"] / 12)
    full["month_cos"] = np.cos(2 * np.pi * full["month_num"] / 12)

    full["wave_id"] = (full["month_num"] != full["month_num"].shift(1)).astype(int).cumsum()
    full["wave_size"] = full.groupby("wave_id")["id"].transform("count")
    full["wave_pos_pct"] = full.groupby("wave_id").cumcount() / full["wave_size"]

    day_change = (full["day"] != full["day"].shift(1)) | (full["wave_id"] != full["wave_id"].shift(1))
    full["day_wave_id"] = day_change.astype(int).cumsum()
    full["day_wave_size"] = full.groupby("day_wave_id")["id"].transform("count")
    full["day_pos_pct"] = full.groupby("day_wave_id").cumcount() / full["day_wave_size"]

    full["year_idx"] = (full["month_num"] < full["month_num"].shift(1)).fillna(False).astype(int).cumsum()
    full["year"] = 2008 + full["year_idx"]
    full["date"] = pd.to_datetime(full[["year", "month_num", "day"]].rename(columns={"month_num": "month"}))
    full["dow"] = full["date"].dt.day_of_week
    full["days_since_start"] = (full["date"] - full["date"].min()).dt.days
    full["prev_date"] = full["date"] - pd.to_timedelta(full["pdays"].where(full["pdays"] > 0), unit="D")

    # 2a. Exact forward client entity linkage (earlier.date == later.prev_date)
    base_key = ["job", "marital", "education", "default", "balance", "housing", "loan"]
    fut_in = full[full["pdays"] > 0][
        base_key + ["id", "age", "year", "date", "prev_date", "poutcome", "previous"]
    ].rename(columns={
        "id": "fut_id", "age": "fut_age", "year": "fut_year",
        "date": "fut_date", "prev_date": "date",
        "poutcome": "fut_poutcome", "previous": "fut_previous"
    })
    m = full[["id", "age", "year", "date", "previous", "poutcome"] + base_key].merge(
        fut_in, on=base_key + ["date"], how="inner"
    )
    m["ad"] = m["fut_age"] - m["age"]
    m["yd"] = m["fut_year"] - m["year"]
    ms = m[
        (m["id"] != m["fut_id"])
        & (m["ad"] >= m["yd"] - 1)
        & (m["ad"] <= m["yd"] + 1)
        & (m["ad"] >= 0)
        & (m["fut_previous"] >= m["previous"])
    ].copy()

    prio = {"success": 0, "failure": 0, "other": 1, "unknown": 2}
    ms["prio"] = ms["fut_poutcome"].map(prio)
    ms["age_err"] = (ms["ad"] - ms["yd"]).abs()
    ms = ms.sort_values(["id", "prio", "age_err", "fut_date"])
    link_map = ms.drop_duplicates("id").set_index("id")["fut_poutcome"].to_dict()

    tr_link = train["id"].map(link_map)
    te_link = test["id"].map(link_map)
    unm_mask = tr_link.isna().values
    print(f"Entity links -> Train matched: {(~unm_mask).sum()} | Test matched: {te_link.notna().sum()}", flush=True)

    full["has_fut_strict"] = full["id"].isin(link_map).astype(int)

    # 2b. [g1] Backward multi-hop ancestor history (100% leak-free!)
    bwd = ms.sort_values(["fut_id", "age_err", "date"]).drop_duplicates("fut_id").set_index("fut_id")
    parent_id_map = bwd["id"].to_dict()
    pout_map = full.set_index("id")["poutcome"].to_dict()
    full["prev_row_poutcome"] = full["id"].map(bwd["poutcome"]).fillna("none")

    anc_succ = []
    for rid in full["id"].values:
        cur = rid
        hops = 0
        ps = 0
        seen = {rid}
        while cur in parent_id_map and hops < 10:
            par = parent_id_map[cur]
            if par in seen:
                break
            seen.add(par)
            hops += 1
            if pout_map[par] == "success":
                ps += 1
            cur = par
        anc_succ.append(ps)
    full["strict_anc_prev_succ"] = anc_succ

    # 2c. Target-free future-profile existence flag
    all_c = full[["id", "age", "year", "date"] + base_key]
    mc = all_c.merge(
        all_c.rename(columns={"id": "fid", "age": "fage", "year": "fyear", "date": "fdate"}),
        on=base_key, how="inner"
    )
    mc = mc[
        (mc["id"] != mc["fid"])
        & (mc["fdate"] >= mc["date"])
        & (mc["fage"] - mc["age"] >= mc["fyear"] - mc["year"] - 1)
        & (mc["fage"] - mc["age"] <= mc["fyear"] - mc["year"])
    ]
    full["has_any_future_profile"] = full["id"].isin(set(mc["id"])).astype(int)

    # 2d. Day-wave & campaign-wave context features (v4 + [g4])
    dw_sizes = full.groupby("day_wave_id")["id"].count()
    full["prev_day_wave_size"] = (full["day_wave_id"] - 1).map(dw_sizes).fillna(full["day_wave_size"])
    full["next_day_wave_size"] = (full["day_wave_id"] + 1).map(dw_sizes).fillna(full["day_wave_size"])
    full["dw_pct_cellular"] = (full["contact"] == "cellular").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_pout_succ"] = (full["poutcome"] == "success").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_housing"] = (full["housing"] == "yes").groupby(full["day_wave_id"]).transform("mean")
    full["dw_age_mean"] = full.groupby("day_wave_id")["age"].transform("mean")
    full["dw_balance_median"] = full.groupby("day_wave_id")["balance"].transform("median")
    full["dw_campaign_mean"] = full.groupby("day_wave_id")["campaign"].transform("mean")

    # [g4] Campaign-wave audience & balance ratios
    full["age_bal_ratio"] = full["balance"] / (full["age"] + 1)
    full["dw_pct_pout_fail"] = (full["poutcome"] == "failure").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_pout_other"] = (full["poutcome"] == "other").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pdays_pos_pct"] = (full["pdays"] > 0).groupby(full["day_wave_id"]).transform("mean")
    full["dw_prev_mean"] = full.groupby("day_wave_id")["previous"].transform("mean")
    full["w_pct_cellular"] = (full["contact"] == "cellular").groupby(full["wave_id"]).transform("mean")
    full["w_pct_pout_succ"] = (full["poutcome"] == "success").groupby(full["wave_id"]).transform("mean")
    full["w_age_mean"] = full.groupby("wave_id")["age"].transform("mean")
    full["w_bal_median"] = full.groupby("wave_id")["balance"].transform("median")

    # 2e. Customer ratios & categorical interactions
    full["was_contacted"] = (full["pdays"] != -1).astype(int)
    full["pdays_clean"] = full["pdays"].replace(-1, np.nan)
    full["balance_log"] = np.sign(full["balance"]) * np.log1p(np.abs(full["balance"]))
    full["negative_balance"] = (full["balance"] < 0).astype(int)
    full["total_loans"] = (
        (full["housing"] == "yes").astype(int)
        + (full["loan"] == "yes").astype(int)
        + (full["default"] == "yes").astype(int)
    )
    full["contact_ratio"] = full["campaign"] / (full["previous"] + 1)
    full["pdays_prev_ratio"] = full["pdays_clean"] / (full["previous"] + 1)

    full["poutcome_contact"] = full["poutcome"].astype(str) + "_" + full["contact"].astype(str)
    full["housing_loan"] = full["housing"].astype(str) + "_" + full["loan"].astype(str)
    full["job_education"] = full["job"].astype(str) + "_" + full["education"].astype(str)
    full["month_poutcome"] = full["month"].astype(str) + "_" + full["poutcome"].astype(str)
    full["wave_id_cat"] = full["wave_id"].astype(str)
    full["day_wave_id_cat"] = full["day_wave_id"].astype(str)

    # Build aligned model matrices
    base_cols = [c for c in full.columns if c not in ["is_tr", "orig_idx", "date", "prev_date"]]
    all_cat_cols = [
        "job", "marital", "education", "default", "housing", "loan",
        "contact", "month", "poutcome", "prev_row_poutcome",
        "poutcome_contact", "housing_loan", "job_education", "month_poutcome",
        "wave_id_cat", "day_wave_id_cat"
    ]
    low_cat_cols = [c for c in all_cat_cols if c != "day_wave_id_cat"]
    num_cols = [c for c in base_cols if c not in all_cat_cols]
    low_cols = num_cols + low_cat_cols

    X_raw = full[full["is_tr"] == 1].sort_values("orig_idx")[base_cols].reset_index(drop=True)
    X_test_raw = full[full["is_tr"] == 0].sort_values("orig_idx")[base_cols].reset_index(drop=True)

    # CatBoost matrix (keeps day_wave_id_cat as string)
    X_cb = X_raw.copy()
    X_test_cb = X_test_raw.copy()
    for c in all_cat_cols:
        X_cb[c] = X_cb[c].astype(str)
        X_test_cb[c] = X_test_cb[c].astype(str)

    # XGB / LGB matrix (excludes high-cardinality day_wave_id_cat)
    X_low = X_raw[low_cols].copy()
    X_test_low = X_test_raw[low_cols].copy()
    for c in low_cat_cols:
        X_low[c] = X_low[c].astype("category")
        X_test_low[c] = pd.Categorical(X_test_low[c], categories=X_low[c].cat.categories)

    # Unmatched-only LGB matrix (drops constant has_fut_strict=0)
    unm_cols = [c for c in low_cols if c != "has_fut_strict"]
    X_unm = X_low[unm_cols]
    X_test_unm = X_test_low[unm_cols]

    # RF / ET numeric-only matrix (identical category codes)
    X_num = X_low.copy()
    X_test_num = X_test_low.copy()
    for c in low_cat_cols:
        X_num[c] = X_num[c].cat.codes
        X_test_num[c] = X_test_num[c].cat.codes
    X_num["pdays_clean"] = X_num["pdays_clean"].fillna(-1)
    X_test_num["pdays_clean"] = X_test_num["pdays_clean"].fillna(-1)
    X_num["pdays_prev_ratio"] = X_num["pdays_prev_ratio"].fillna(-1)
    X_test_num["pdays_prev_ratio"] = X_test_num["pdays_prev_ratio"].fillna(-1)

    print(f"Features -> XGB/LGB/RF/ET: {len(low_cols)} | LGB_unm: {len(unm_cols)} | CB: {len(base_cols)}", flush=True)

    # 3: OPTUNA HYPERPARAMETER TUNING (OBJECTIVE: UNMATCHED LOG-LOSS)
    if args.skip_tune and PARAMS_PATH.exists():
        with open(PARAMS_PATH, "r", encoding="utf-8") as f:
            best_params = json.load(f)
        print(f"\nLoaded cached Optuna params from {PARAMS_PATH}", flush=True)
    else:
        tune_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tune_splits = list(tune_skf.split(X_raw, y))
        best_params = {}

        print("\n" + "=" * 76, flush=True)
        print("OPTUNA TUNING (3-FOLD INNER CV, OBJECTIVE = UNMATCHED LOG-LOSS)", flush=True)
        print("=" * 76, flush=True)

        # 3a. Tune XGBoost
        def obj_xgb(trial):
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 50.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 2.0),
                "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 2, 8),
                "max_cat_threshold": trial.suggest_int("max_cat_threshold", 16, 64),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(tune_splits):
                xm = xgb.XGBClassifier(
                    n_estimators=2000, learning_rate=0.035,
                    tree_method="hist", device="cuda",
                    enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=50,
                    random_state=42 + f_i, **params
                )
                xm.fit(X_low.iloc[tr_i], y[tr_i], eval_set=[(X_low.iloc[va_i], y[va_i])], verbose=False)
                oof_in[va_i] = xm.predict_proba(X_low.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study_xgb.optimize(obj_xgb, n_trials=args.xgb_trials)
        best_params["xgb"] = study_xgb.best_params
        print(f"XGB ({args.xgb_trials} trials, {time.time()-t0:.0f}s) | Best UnmLL: {study_xgb.best_value:.5f} | {best_params['xgb']}", flush=True)

        # 3b. Tune LightGBM (Full)
        def obj_lgb(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 60.0),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.3),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(tune_splits):
                lm = lgb.LGBMClassifier(
                    n_estimators=2000, learning_rate=0.035, subsample_freq=1,
                    n_jobs=-1, random_state=42 + f_i, verbose=-1, **params
                )
                lm.fit(
                    X_low.iloc[tr_i], y[tr_i],
                    eval_X=X_low.iloc[va_i], eval_y=y[va_i],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(50, verbose=False)]
                )
                oof_in[va_i] = lm.predict_proba(X_low.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        study_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=43))
        study_lgb.optimize(obj_lgb, n_trials=args.lgb_trials)
        best_params["lgb"] = study_lgb.best_params
        print(f"LGB ({args.lgb_trials} trials, {time.time()-t0:.0f}s) | Best UnmLL: {study_lgb.best_value:.5f} | {best_params['lgb']}", flush=True)

        # 3c. Tune LightGBM (Unmatched-Only Specialist)
        def obj_lgb_unm(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.85),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 5.0, 60.0),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.3),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(tune_splits):
                tr_u = tr_i[unm_mask[tr_i]]
                va_u = va_i[unm_mask[va_i]]
                lu = lgb.LGBMClassifier(
                    n_estimators=2000, learning_rate=0.035, subsample_freq=1,
                    n_jobs=-1, random_state=142 + f_i, verbose=-1, **params
                )
                lu.fit(
                    X_unm.iloc[tr_u], y[tr_u],
                    eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(50, verbose=False)]
                )
                oof_in[va_u] = lu.predict_proba(X_unm.iloc[va_u])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        study_lgb_u = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=44))
        study_lgb_u.optimize(obj_lgb_unm, n_trials=args.lgb_unm_trials)
        best_params["lgb_unm"] = study_lgb_u.best_params
        print(f"LGB_unm ({args.lgb_unm_trials} trials, {time.time()-t0:.0f}s) | Best UnmLL: {study_lgb_u.best_value:.5f} | {best_params['lgb_unm']}", flush=True)

        # 3d. Tune CatBoost (Full, with day_wave_id_cat)
        def obj_cb(trial):
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.2, 3.0),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 2),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 50),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(tune_splits):
                cb = CatBoostClassifier(
                    iterations=1600, learning_rate=0.05,
                    bootstrap_type="Bernoulli", eval_metric="Logloss",
                    cat_features=all_cat_cols, task_type="GPU",
                    random_seed=42 + f_i, verbose=0, **params
                )
                cb.fit(
                    X_cb.iloc[tr_i], y[tr_i],
                    eval_set=(X_cb.iloc[va_i], y[va_i]),
                    early_stopping_rounds=50, use_best_model=True
                )
                oof_in[va_i] = cb.predict_proba(X_cb.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        study_cb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=45))
        study_cb.optimize(obj_cb, n_trials=args.cb_trials)
        best_params["cb"] = study_cb.best_params
        print(f"CB ({args.cb_trials} trials, {time.time()-t0:.0f}s) | Best UnmLL: {study_cb.best_value:.5f} | {best_params['cb']}", flush=True)

        with open(PARAMS_PATH, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=2)
        print(f"Saved tuned parameters to {PARAMS_PATH}", flush=True)

    # 4: FULL 10-FOLD STRATIFIED CV (LOWER LR + 2 SEEDS PER GBDT)
    N_FOLDS = 10
    SEEDS = [42, 2026]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    model_names = ["xgb", "lgb", "lgb_unm", "cb", "rf", "et"]
    oof = {k: np.zeros(len(y)) for k in model_names}
    preds = {k: np.zeros(len(X_test_raw)) for k in model_names}

    print("\n" + "=" * 76, flush=True)
    print(f"TRAINING {N_FOLDS}-FOLD CV WITH OPTUNA-TUNED PARAMS (6 MODELS, 2 SEEDS/GBDT)", flush=True)
    print("=" * 76, flush=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y), 1):
        y_tr, y_val = y[tr_idx], y[val_idx]
        tr_u = tr_idx[unm_mask[tr_idx]]
        va_u = val_idx[unm_mask[val_idx]]

        for seed in SEEDS:
            # 1. XGBoost (Optuna-tuned)
            xm = xgb.XGBClassifier(
                n_estimators=3500, learning_rate=0.02,
                tree_method="hist", device="cuda",
                enable_categorical=True, eval_metric="logloss",
                early_stopping_rounds=80,
                random_state=seed + fold, **best_params["xgb"]
            )
            xm.fit(X_low.iloc[tr_idx], y_tr, eval_set=[(X_low.iloc[val_idx], y_val)], verbose=False)
            oof["xgb"][val_idx] += xm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["xgb"] += xm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            # 2. LightGBM Full (Optuna-tuned)
            lm = lgb.LGBMClassifier(
                n_estimators=3500, learning_rate=0.02, subsample_freq=1,
                n_jobs=-1, random_state=seed + fold, verbose=-1, **best_params["lgb"]
            )
            lm.fit(
                X_low.iloc[tr_idx], y_tr,
                eval_X=X_low.iloc[val_idx], eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(80, verbose=False)]
            )
            oof["lgb"][val_idx] += lm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb"] += lm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            # 3. LightGBM Unmatched-Only Specialist (Optuna-tuned)
            lu = lgb.LGBMClassifier(
                n_estimators=3500, learning_rate=0.02, subsample_freq=1,
                n_jobs=-1, random_state=seed + 100 + fold, verbose=-1, **best_params["lgb_unm"]
            )
            lu.fit(
                X_unm.iloc[tr_u], y[tr_u],
                eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(80, verbose=False)]
            )
            oof["lgb_unm"][val_idx] += lu.predict_proba(X_unm.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb_unm"] += lu.predict_proba(X_test_unm)[:, 1] / (N_FOLDS * len(SEEDS))

            # 4. CatBoost (Optuna-tuned, 2 seeds, day_wave_id_cat)
            cb_params = {k: v for k, v in best_params["cb"].items() if k != "rsm"}
            cb = CatBoostClassifier(
                iterations=2800, learning_rate=0.03,
                bootstrap_type="Bernoulli", eval_metric="Logloss",
                cat_features=all_cat_cols, task_type="GPU",
                random_seed=seed + fold, verbose=0, **cb_params
            )
            cb.fit(
                X_cb.iloc[tr_idx], y_tr,
                eval_set=(X_cb.iloc[val_idx], y_val),
                early_stopping_rounds=90, use_best_model=True
            )
            oof["cb"][val_idx] += cb.predict_proba(X_cb.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["cb"] += cb.predict_proba(X_test_cb)[:, 1] / (N_FOLDS * len(SEEDS))

        # 5. Random Forest (Bagging)
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=16, min_samples_leaf=6,
            max_features="sqrt", n_jobs=-1, random_state=42 + fold
        )
        rf.fit(X_num.iloc[tr_idx], y_tr)
        oof["rf"][val_idx] = rf.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["rf"] += rf.predict_proba(X_test_num)[:, 1] / N_FOLDS

        # 6. Extra Trees (Bagging)
        et = ExtraTreesClassifier(
            n_estimators=500, max_depth=18, min_samples_leaf=6,
            n_jobs=-1, random_state=42 + fold
        )
        et.fit(X_num.iloc[tr_idx], y_tr)
        oof["et"][val_idx] = et.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["et"] += et.predict_proba(X_test_num)[:, 1] / N_FOLDS

        print(
            f"Fold {fold:2d}/{N_FOLDS} ({time.time()-t_start:.0f}s) | UnmAUC -> "
            + " | ".join(f"{k}:{roc_auc_score(y[va_u], oof[k][va_u]):.4f}" for k in model_names),
            flush=True
        )

    # Sanity guard: catches any missing += or encoding mismatch instantly!
    print("\n=== SOLO MODEL SANITY CHECK (OOF vs TEST MEAN) ===", flush=True)
    for k in model_names:
        u_auc = roc_auc_score(y[unm_mask], oof[k][unm_mask])
        u_ll = log_loss(y[unm_mask], clip_prob(oof[k][unm_mask]))
        print(
            f"  {k:8s} | UnmAUC: {u_auc:.4f} | UnmLL: {u_ll:.5f} | "
            f"OOF mean: {oof[k].mean():.5f} | Test mean: {preds[k].mean():.5f}",
            flush=True
        )
        assert abs(preds[k].mean() - oof[k].mean()) < 0.02, f"Mean mismatch in {k}!"

    # 5: COMPARE LINEAR vs LOGIT BLEND, LINK OVERRIDE & NESTED 10-FOLD F1
    P_oof = np.column_stack([oof[k] for k in model_names])
    P_test = np.column_stack([preds[k] for k in model_names])
    L_oof = logit(clip_prob(P_oof, 1e-6))
    L_test = logit(clip_prob(P_test, 1e-6))

    x0 = np.ones(len(model_names)) / len(model_names)
    bnds = [(0.0, 1.0)] * len(model_names)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res_lin = minimize(
        lambda w: log_loss(y[unm_mask], clip_prob(P_oof[unm_mask] @ (w / np.sum(w)))),
        x0=x0, bounds=bnds, constraints=cons, options={"ftol": 1e-12}
    )
    w_lin = res_lin.x / np.sum(res_lin.x)
    ll_lin = log_loss(y[unm_mask], clip_prob(P_oof[unm_mask] @ w_lin))

    res_log = minimize(
        lambda w: log_loss(y[unm_mask], clip_prob(expit(L_oof[unm_mask] @ (w / np.sum(w))))),
        x0=x0, bounds=bnds, constraints=cons, options={"ftol": 1e-12}
    )
    w_log = res_log.x / np.sum(res_log.x)
    ll_log = log_loss(y[unm_mask], clip_prob(expit(L_oof[unm_mask] @ w_log)))

    print("\n" + "=" * 76, flush=True)
    print(f"BLEND COMPARISON ON UNMATCHED LOG-LOSS -> Linear: {ll_lin:.5f} | Logit: {ll_log:.5f}", flush=True)
    print("=" * 76, flush=True)

    if ll_log < ll_lin:
        blend_mode = "logit"
        w_opt = w_log
        oof_blend = expit(L_oof @ w_opt)
        test_blend = expit(L_test @ w_opt)
    else:
        blend_mode = "linear"
        w_opt = w_lin
        oof_blend = P_oof @ w_opt
        test_blend = P_test @ w_opt

    print(f"Selected mode: {blend_mode.upper()}", flush=True)
    for k, w in zip(model_names, w_opt):
        print(f"  {k:8s}: {w:.3f}", flush=True)

    # Apply exact entity-link override after blending
    oof_final = oof_blend.copy()
    oof_final[tr_link == "success"] = 1.0
    oof_final[tr_link.isin(["failure", "other"])] = 0.0

    test_final = test_blend.copy()
    test_final[te_link == "success"] = 1.0
    test_final[te_link.isin(["failure", "other"])] = 0.0

    print(
        f"\nBefore Override -> Base AUC: {roc_auc_score(y, oof_blend):.4f} | "
        f"Unm AUC: {roc_auc_score(y[unm_mask], oof_blend[unm_mask]):.4f} | "
        f"Unm LL: {log_loss(y[unm_mask], clip_prob(oof_blend[unm_mask])):.5f}",
        flush=True
    )
    print(
        f"After Override  -> Comb AUC: {roc_auc_score(y, oof_final):.4f} | "
        f"Comb LL: {log_loss(y, clip_prob(oof_final)):.5f}",
        flush=True
    )

    # Nested 10-fold smoothed F1 threshold search (zero threshold overfitting)
    grid = np.linspace(0.24, 0.36, 25)
    nested_preds = np.zeros(len(y), dtype=int)
    fold_ts = []
    for _, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y)):
        scores = np.array([f1_score(y[tr_idx], (oof_final[tr_idx] >= t).astype(int)) for t in grid])
        smooth = np.convolve(scores, np.ones(5) / 5.0, mode="same")
        t_fold = float(grid[int(np.argmax(smooth))])
        fold_ts.append(t_fold)
        nested_preds[val_idx] = (oof_final[val_idx] >= t_fold).astype(int)

    nested_f1 = f1_score(y, nested_preds)
    final_t = float(np.median(fold_ts))

    print("\nThreshold Plateau (Combined OOF):", flush=True)
    for t in [0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.34]:
        pt = (oof_final >= t).astype(int)
        print(f"  t={t:.2f} -> F1: {f1_score(y, pt):.4f} | Pos%: {pt.mean()*100:.1f}%", flush=True)

    print(f"\nFold thresholds: {[round(x, 3) for x in fold_ts]}", flush=True)
    print(f"Median robust threshold: {final_t:.3f} (exact Bayes F1/2 ≈ {nested_f1/2:.3f})", flush=True)
    print(f"HONEST Nested 10-Fold OOF F1: {nested_f1:.4f}", flush=True)

    # 6: SAVE CACHE, EXPORT SUBMISSION_V6.CSV & COMPARE VS V4 / V5
    np.savez(
        DATA_DIR / "v6_probs_cache.npz",
        y=y,
        oof_blend=oof_blend,
        test_blend=test_blend,
        oof_final=oof_final,
        test_final=test_final,
        weights=w_opt,
        blend_mode=blend_mode,
        final_t=final_t,
        **{f"oof_{k}": oof[k] for k in model_names},
        **{f"test_{k}": preds[k] for k in model_names},
    )

    sub_v6 = pd.DataFrame({
        "id": test["id"],
        "y": (test_final >= final_t).astype(int)
    })
    out_path = SUB_DIR / "submission_v6.csv"
    sub_v6.to_csv(out_path, index=False)

    assert list(sub_v6.columns) == list(sample_sub.columns), "Wrong column names!"
    assert len(sub_v6) == len(sample_sub) == 9043, "Wrong row count!"
    assert (sub_v6["id"] == sample_sub["id"]).all(), "ID order mismatch!"
    assert not sub_v6.isnull().any().any(), "Found NaN predictions!"
    assert set(sub_v6["y"].unique()).issubset({0, 1}), "Predictions must be 0 or 1!"

    print(f"\nSaved {out_path}! All Kaggle format checks passed.", flush=True)
    print(f"Predicted positives (1s): {sub_v6['y'].sum()} ({sub_v6['y'].mean()*100:.1f}%)", flush=True)
    print(f"  From exact linked 'success': {(te_link == 'success').sum()}", flush=True)
    print(f"  From 6-model blend (unmatched): {int(((te_link.isna()) & (test_final >= final_t)).sum())}", flush=True)

    for tag in ["submission_v4.csv", "submission_v5.csv"]:
        p = SUB_DIR / tag
        if p.exists():
            prev = pd.read_csv(p)
            flips = (sub_v6["y"] != prev["y"]).sum()
            print(f"Predictions changed vs {tag}: {flips} / {len(sub_v6)} ({flips/len(sub_v6)*100:.2f}%)", flush=True)

    print(f"Total runtime: {time.time() - t_start:.1f}s", flush=True)
    print(sub_v6.head(5), flush=True)


if __name__ == "__main__":
    main()
