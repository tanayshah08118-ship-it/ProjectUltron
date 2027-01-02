import argparse
import json
import sys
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_axios_v7 import build_features, clip_prob

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def expected_f1_threshold(probs):
    order = np.argsort(-probs)
    ps = probs[order]
    cum_tp = np.cumsum(ps)
    k = np.arange(1, len(ps) + 1)
    ef1 = 2.0 * cum_tp / (k + ps.sum())
    best_k = int(np.argmax(ef1))
    return float(ps[best_k]), float(ef1[best_k]), best_k + 1


def build_chain_flags(train, test):
    full = pd.concat([
        train.drop(columns=["y"]).assign(is_tr=1, orig_idx=np.arange(len(train))),
        test.assign(is_tr=0, orig_idx=np.arange(len(test)))
    ], ignore_index=True).sort_values("id").reset_index(drop=True)

    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }
    full["month_num"] = full["month"].map(month_map)
    full["year_idx"] = (full["month_num"] < full["month_num"].shift(1)).fillna(False).astype(int).cumsum()
    full["year"] = 2008 + full["year_idx"]
    full["date"] = pd.to_datetime(full[["year", "month_num", "day"]].rename(columns={"month_num": "month"}))
    full["prev_date"] = full["date"] - pd.to_timedelta(full["pdays"].where(full["pdays"] > 0), unit="D")

    base_key = ["job", "marital", "education", "default", "balance", "housing", "loan"]
    fut_in = full[full["pdays"] > 0][
        base_key + ["id", "age", "year", "date", "prev_date", "poutcome", "previous"]
    ].rename(columns={
        "id": "fut_id", "age": "fut_age", "year": "fut_year",
        "date": "fut_date", "prev_date": "date",
        "poutcome": "fut_poutcome", "previous": "fut_previous"
    })
    m = full[["id", "age", "year", "date", "previous"] + base_key].merge(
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
    link_map = ms.sort_values(["id", "prio", "age_err", "fut_date"]).drop_duplicates("id").set_index("id")["fut_poutcome"].to_dict()

    all_rows = full[["id", "age", "year", "date", "previous"] + base_key]
    fut_rows = full[["id", "age", "year", "date", "previous", "poutcome", "prev_date"] + base_key].rename(
        columns={
            "id": "fid", "age": "fage", "year": "fyear", "date": "fdate",
            "previous": "fprev", "poutcome": "fpout", "prev_date": "fprev_date"
        }
    )
    mc = all_rows.merge(fut_rows, on=base_key, how="inner")
    mc["ad"] = mc["fage"] - mc["age"]
    mc["yd"] = mc["fyear"] - mc["year"]
    mc = mc[
        (mc["id"] != mc["fid"])
        & (mc["fdate"] > mc["date"])
        & (mc["ad"] >= mc["yd"] - 1)
        & (mc["ad"] <= mc["yd"] + 1)
        & (mc["ad"] >= 0)
        & (mc["balance"] != 0)
    ].copy()
    mc["dd_neg"] = (mc["date"] < mc["fprev_date"]).astype(int)

    ids_other = set(mc[(mc["fpout"] == "other") & (mc["dd_neg"] == 1) & (~mc["id"].isin(link_map))]["id"])
    ids_succ = set(mc[(mc["fpout"] == "success") & (~mc["id"].isin(link_map))]["id"])
    ids_fail = set(mc[(mc["fpout"] == "failure") & (~mc["id"].isin(link_map))]["id"])

    def flags_for(df):
        return np.column_stack([
            df["id"].isin(ids_other).astype(float).values,
            df["id"].isin(ids_succ).astype(float).values,
            df["id"].isin(ids_fail).astype(float).values,
        ])

    return flags_for(train), flags_for(test)


def main():
    parser = argparse.ArgumentParser(description="Axios v7.2: Wall-broken round-2 Optuna tuning + 8-model 10-fold CV")
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--xgb-trials", type=int, default=32)
    parser.add_argument("--xgb-unm-trials", type=int, default=24)
    parser.add_argument("--lgb-trials", type=int, default=32)
    parser.add_argument("--lgb-et-trials", type=int, default=24)
    parser.add_argument("--lgb-unm-trials", type=int, default=24)
    parser.add_argument("--rf-trials", type=int, default=14)
    parser.add_argument("--et-trials", type=int, default=14)
    parser.add_argument("--cb-trials", type=int, default=8)
    args = parser.parse_args()

    t_start = time.time()
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR
    SUB_DIR = BASE_DIR / "submissions"
    V6_PARAMS = DATA_DIR / "v6_best_params.json"
    V7_PARAMS = DATA_DIR / "v7_best_params.json"
    OUT_PARAMS = DATA_DIR / "v7_2_best_params.json"
    V6_CACHE = DATA_DIR / "v6_probs_cache.npz"
    V7_CACHE = DATA_DIR / "v7_probs_cache.npz"

    train = pd.read_csv(DATA_DIR / "train(1).csv")
    test = pd.read_csv(DATA_DIR / "test(1).csv")
    sample_sub = pd.read_csv(SUB_DIR / "sample_submission.csv")
    y = train["y"].values

    with open(V6_PARAMS, "r", encoding="utf-8") as f:
        v6p = json.load(f)
    with open(V7_PARAMS, "r", encoding="utf-8") as f:
        v7p = json.load(f)["params"]

    print(f"Train: {train.shape} | Test: {test.shape} | Pos rate: {y.mean():.4f}", flush=True)
    data = build_features(train, test)
    X_low, X_test_low = data["X_low"], data["X_test_low"]
    X_unm, X_test_unm = data["X_unm"], data["X_test_unm"]
    X_cb, X_test_cb = data["X_cb"], data["X_test_cb"]
    X_num, X_test_num = data["X_num"], data["X_test_num"]
    all_cat_cols = data["all_cat_cols"]
    tr_link, te_link, unm_mask = data["tr_link"], data["te_link"], data["unm_mask"]
    F_tr, F_te = build_chain_flags(train, test)

    print(
        f"Entity links -> Train: {(~unm_mask).sum()} | Test: {te_link.notna().sum()} | "
        f"Features: {X_low.shape[1]} (LGB_unm/XGB_unm: {X_unm.shape[1]}, CB: {X_cb.shape[1]})",
        flush=True
    )

    # -----------------------------------------------------------------------
    # PHASE 1: ROUND-2 WALL-BROKEN OPTUNA TUNING (TRIAL 0 = V7 / V6_CB_D8!)
    # -----------------------------------------------------------------------
    if args.skip_tune and OUT_PARAMS.exists():
        with open(OUT_PARAMS, "r", encoding="utf-8") as f:
            best_params = json.load(f)["params"]
        print(f"Loaded cached v7.2 params from {OUT_PARAMS}", flush=True)
    else:
        tune_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(tune_skf.split(X_low, y))
        best_params = {}
        scores = {}

        print("\n" + "=" * 80, flush=True)
        print("V7.2 ROUND-2 OPTUNA TUNING (ALL 8 MODELS, WALLS EXPANDED BEYOND V7)", flush=True)
        print("=" * 80, flush=True)

        # 1. XGBoost (unlock max_cat_threshold [2,10], max_cat_to_onehot [6,20], gamma [0.5,3.5], reg_alpha [1e-5,1])
        def obj_xgb(trial):
            params = {
                "max_depth": trial.suggest_int("max_depth", 5, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.70, 0.96),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.22, 0.50),
                "colsample_bynode": trial.suggest_float("colsample_bynode", 0.55, 1.00),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.3, 3.5),
                "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 5, 20),
                "max_cat_threshold": trial.suggest_int("max_cat_threshold", 2, 12),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                xm = xgb.XGBClassifier(
                    n_estimators=2800, learning_rate=0.025,
                    tree_method="hist", device="cuda",
                    enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=65,
                    random_state=42 + f_i, **params
                )
                xm.fit(X_low.iloc[tr_i], y[tr_i], eval_set=[(X_low.iloc[va_i], y[va_i])], verbose=False)
                oof_in[va_i] = xm.predict_proba(X_low.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=201, multivariate=True))
        st.enqueue_trial(dict(v7p["xgb"]))
        st.optimize(obj_xgb, n_trials=args.xgb_trials)
        best_params["xgb"] = st.best_params
        scores["xgb"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"XGB ({args.xgb_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 2. XGBoost Unmatched-Only Specialist (NEW!)
        def obj_xgb_unm(trial):
            params = {
                "max_depth": trial.suggest_int("max_depth", 4, 8),
                "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.70, 0.96),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.20, 0.50),
                "colsample_bynode": trial.suggest_float("colsample_bynode", 0.55, 1.00),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.3, 3.5),
                "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 5, 20),
                "max_cat_threshold": trial.suggest_int("max_cat_threshold", 2, 12),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                tr_u = tr_i[unm_mask[tr_i]]
                va_u = va_i[unm_mask[va_i]]
                xm = xgb.XGBClassifier(
                    n_estimators=2800, learning_rate=0.025,
                    tree_method="hist", device="cuda",
                    enable_categorical=True, eval_metric="logloss",
                    early_stopping_rounds=65,
                    random_state=142 + f_i, **params
                )
                xm.fit(X_unm.iloc[tr_u], y[tr_u], eval_set=[(X_unm.iloc[va_u], y[va_u])], verbose=False)
                oof_in[va_u] = xm.predict_proba(X_unm.iloc[va_u])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=202, multivariate=True))
        st.enqueue_trial(dict(best_params["xgb"]))
        st.optimize(obj_xgb_unm, n_trials=args.xgb_unm_trials)
        best_params["xgb_unm"] = st.best_params
        scores["xgb_unm"] = {"seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"XGB_unm ({args.xgb_unm_trials}t, {time.time()-t0:.0f}s) | seed: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 3. LightGBM Full (unlock cat_l2 [0.05,5], reg_lambda [0.02,5], min_split_gain [0.1,1.0], cat_smooth [80,320])
        def obj_lgb(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 18, 60),
                "max_depth": trial.suggest_int("max_depth", 5, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 70),
                "subsample": trial.suggest_float("subsample", 0.65, 0.92),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.55),
                "colsample_bynode": trial.suggest_float("colsample_bynode", 0.35, 0.85),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.02, 5.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 80.0, 320.0),
                "cat_l2": trial.suggest_float("cat_l2", 0.05, 6.0, log=True),
                "path_smooth": trial.suggest_float("path_smooth", 2.0, 28.0),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.10, 1.00),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                lm = lgb.LGBMClassifier(
                    n_estimators=2800, learning_rate=0.025, subsample_freq=1,
                    n_jobs=-1, random_state=42 + f_i, verbose=-1, **params
                )
                lm.fit(
                    X_low.iloc[tr_i], y[tr_i],
                    eval_X=X_low.iloc[va_i], eval_y=y[va_i],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(65, verbose=False)]
                )
                oof_in[va_i] = lm.predict_proba(X_low.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=203, multivariate=True))
        st.enqueue_trial(dict(v7p["lgb"]))
        st.optimize(obj_lgb, n_trials=args.lgb_trials)
        best_params["lgb"] = st.best_params
        scores["lgb"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"LGB ({args.lgb_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 4. LightGBM Extra-Trees (unlock reg_lambda [0.02,5], cat_l2 [10,120])
        def obj_lgb_et(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 35, 130),
                "max_depth": trial.suggest_int("max_depth", 8, 22),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
                "subsample": trial.suggest_float("subsample", 0.72, 0.96),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.65),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.02, 5.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 60.0, 260.0),
                "cat_l2": trial.suggest_float("cat_l2", 10.0, 120.0, log=True),
                "path_smooth": trial.suggest_float("path_smooth", 2.0, 30.0),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.35),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                lm = lgb.LGBMClassifier(
                    n_estimators=3200, learning_rate=0.025, subsample_freq=1,
                    extra_trees=True, n_jobs=-1, random_state=242 + f_i, verbose=-1, **params
                )
                lm.fit(
                    X_low.iloc[tr_i], y[tr_i],
                    eval_X=X_low.iloc[va_i], eval_y=y[va_i],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(75, verbose=False)]
                )
                oof_in[va_i] = lm.predict_proba(X_low.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=204, multivariate=True))
        st.enqueue_trial(dict(v7p["lgb_et"]))
        st.optimize(obj_lgb_et, n_trials=args.lgb_et_trials)
        best_params["lgb_et"] = st.best_params
        scores["lgb_et"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"LGB_ET ({args.lgb_et_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 5. LightGBM Unmatched-Only Specialist (unlock path_smooth [5,40], cat_smooth [30,200])
        def obj_lgb_unm(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 12, 48),
                "max_depth": trial.suggest_int("max_depth", 6, 18),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 65),
                "subsample": trial.suggest_float("subsample", 0.70, 0.96),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.15, 0.45),
                "colsample_bynode": trial.suggest_float("colsample_bynode", 0.55, 1.00),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 8.0, log=True),
                "cat_smooth": trial.suggest_float("cat_smooth", 30.0, 200.0),
                "cat_l2": trial.suggest_float("cat_l2", 1.0, 30.0, log=True),
                "path_smooth": trial.suggest_float("path_smooth", 5.0, 40.0),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.02, 0.50),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                tr_u = tr_i[unm_mask[tr_i]]
                va_u = va_i[unm_mask[va_i]]
                lu = lgb.LGBMClassifier(
                    n_estimators=2800, learning_rate=0.025, subsample_freq=1,
                    n_jobs=-1, random_state=142 + f_i, verbose=-1, **params
                )
                lu.fit(
                    X_unm.iloc[tr_u], y[tr_u],
                    eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(65, verbose=False)]
                )
                oof_in[va_u] = lu.predict_proba(X_unm.iloc[va_u])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=205, multivariate=True))
        st.enqueue_trial(dict(v7p["lgb_unm"]))
        st.optimize(obj_lgb_unm, n_trials=args.lgb_unm_trials)
        best_params["lgb_unm"] = st.best_params
        scores["lgb_unm"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"LGB_unm ({args.lgb_unm_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 6. Random Forest (unlock max_depth [8,16], max_features [0.30,0.75], max_samples [0.40,0.85])
        def obj_rf(trial):
            params = {
                "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
                "max_depth": trial.suggest_int("max_depth", 8, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 6, 24),
                "max_features": trial.suggest_float("max_features", 0.30, 0.75),
                "max_samples": trial.suggest_float("max_samples", 0.40, 0.85),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                rf = RandomForestClassifier(n_estimators=250, n_jobs=-1, random_state=42 + f_i, **params)
                rf.fit(X_num.iloc[tr_i], y[tr_i])
                oof_in[va_i] = rf.predict_proba(X_num.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=206, multivariate=True))
        st.enqueue_trial(dict(v7p["rf"]))
        st.optimize(obj_rf, n_trials=args.rf_trials)
        best_params["rf"] = st.best_params
        scores["rf"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"RF ({args.rf_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 7. Extra Trees (unlock max_depth [8,16], min_samples_leaf [5,24], max_features [0.18,0.60])
        def obj_et(trial):
            params = {
                "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
                "max_depth": trial.suggest_int("max_depth", 8, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 24),
                "max_features": trial.suggest_float("max_features", 0.18, 0.60),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(splits):
                et = ExtraTreesClassifier(n_estimators=250, n_jobs=-1, random_state=42 + f_i, **params)
                et.fit(X_num.iloc[tr_i], y[tr_i])
                oof_in[va_i] = et.predict_proba(X_num.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=207, multivariate=True))
        st.enqueue_trial(dict(v7p["et"]))
        st.optimize(obj_et, n_trials=args.et_trials)
        best_params["et"] = st.best_params
        scores["et"] = {"v7_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"ET ({args.et_trials}t, {time.time()-t0:.0f}s) | v7: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        # 8. CatBoost GPU (TRIAL 0 = v6_cb_d8 WINNER; rsm omitted because GPU Logloss does not support rsm)
        cb_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cb_splits = list(cb_skf.split(X_cb, y))

        def obj_cb(trial):
            params = {
                "depth": trial.suggest_int("depth", 7, 9),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.5, 20.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.3, 2.5),
                "subsample": trial.suggest_float("subsample", 0.65, 0.92),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 2, 2),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 24),
                "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 16),
                "border_count": trial.suggest_categorical("border_count", [128, 254]),
            }
            oof_in = np.zeros(len(y))
            for f_i, (tr_i, va_i) in enumerate(cb_splits):
                cb = CatBoostClassifier(
                    iterations=1800, learning_rate=0.045,
                    bootstrap_type="Bernoulli", eval_metric="Logloss",
                    cat_features=all_cat_cols, task_type="GPU",
                    random_seed=42 + f_i, verbose=0, **params
                )
                cb.fit(X_cb.iloc[tr_i], y[tr_i], eval_set=(X_cb.iloc[va_i], y[va_i]),
                       early_stopping_rounds=55, use_best_model=True)
                oof_in[va_i] = cb.predict_proba(X_cb.iloc[va_i])[:, 1]
            return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=208, multivariate=True))
        enq_cb = {k: v for k, v in v6p["cb"].items() if k != "rsm"}
        enq_cb["one_hot_max_size"] = 2
        enq_cb["border_count"] = 254
        st.enqueue_trial(enq_cb)
        st.optimize(obj_cb, n_trials=args.cb_trials)
        best_params["cb"] = st.best_params
        scores["cb"] = {"v6_d8_seed": st.trials[0].value, "v72_best": st.best_value}
        print(f"CB ({args.cb_trials}t, {time.time()-t0:.0f}s) | v6_d8: {st.trials[0].value:.5f} -> v7.2: {st.best_value:.5f} ({st.best_value - st.trials[0].value:+.5f}) | {st.best_params}", flush=True)

        with open(OUT_PARAMS, "w", encoding="utf-8") as f:
            json.dump({"params": best_params, "tuning_scores": scores}, f, indent=2)
        print(f"Saved round-2 Optuna params to {OUT_PARAMS}!", flush=True)

    # -----------------------------------------------------------------------
    # PHASE 2: FULL 10-FOLD CV (ALL 8 TUNED MODELS, 2 SEEDS/GBDT, 700 RF/ET)
    # -----------------------------------------------------------------------
    N_FOLDS = 10
    SEEDS = [42, 2026]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    model_names = ["xgb", "xgb_unm", "lgb", "lgb_et", "lgb_unm", "cb", "rf", "et"]
    oof = {k: np.zeros(len(y)) for k in model_names}
    preds = {k: np.zeros(len(test)) for k in model_names}

    print("\n" + "=" * 80, flush=True)
    print(f"TRAINING V7.2: {N_FOLDS}-FOLD CV, 8 TUNED MODELS (2 SEEDS/GBDT, 700-TREE RF/ET)", flush=True)
    print("=" * 80, flush=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_low, y), 1):
        y_tr, y_val = y[tr_idx], y[val_idx]
        tr_u = tr_idx[unm_mask[tr_idx]]
        va_u = val_idx[unm_mask[val_idx]]

        for seed in SEEDS:
            xm = xgb.XGBClassifier(
                n_estimators=4200, learning_rate=0.016,
                tree_method="hist", device="cuda",
                enable_categorical=True, eval_metric="logloss",
                early_stopping_rounds=100,
                random_state=seed + fold, **best_params["xgb"]
            )
            xm.fit(X_low.iloc[tr_idx], y_tr, eval_set=[(X_low.iloc[val_idx], y_val)], verbose=False)
            oof["xgb"][val_idx] += xm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["xgb"] += xm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            xu = xgb.XGBClassifier(
                n_estimators=4200, learning_rate=0.016,
                tree_method="hist", device="cuda",
                enable_categorical=True, eval_metric="logloss",
                early_stopping_rounds=100,
                random_state=seed + 300 + fold, **best_params["xgb_unm"]
            )
            xu.fit(X_unm.iloc[tr_u], y[tr_u], eval_set=[(X_unm.iloc[va_u], y[va_u])], verbose=False)
            oof["xgb_unm"][val_idx] += xu.predict_proba(X_unm.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["xgb_unm"] += xu.predict_proba(X_test_unm)[:, 1] / (N_FOLDS * len(SEEDS))

            lm = lgb.LGBMClassifier(
                n_estimators=4200, learning_rate=0.016, subsample_freq=1,
                n_jobs=-1, random_state=seed + fold, verbose=-1, **best_params["lgb"]
            )
            lm.fit(
                X_low.iloc[tr_idx], y_tr,
                eval_X=X_low.iloc[val_idx], eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            oof["lgb"][val_idx] += lm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb"] += lm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            let = lgb.LGBMClassifier(
                n_estimators=4500, learning_rate=0.018, subsample_freq=1,
                extra_trees=True, n_jobs=-1, random_state=seed + 200 + fold,
                verbose=-1, **best_params["lgb_et"]
            )
            let.fit(
                X_low.iloc[tr_idx], y_tr,
                eval_X=X_low.iloc[val_idx], eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            oof["lgb_et"][val_idx] += let.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb_et"] += let.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            lu = lgb.LGBMClassifier(
                n_estimators=4200, learning_rate=0.016, subsample_freq=1,
                n_jobs=-1, random_state=seed + 100 + fold, verbose=-1, **best_params["lgb_unm"]
            )
            lu.fit(
                X_unm.iloc[tr_u], y[tr_u],
                eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            oof["lgb_unm"][val_idx] += lu.predict_proba(X_unm.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb_unm"] += lu.predict_proba(X_test_unm)[:, 1] / (N_FOLDS * len(SEEDS))

            cb_params = {k: v for k, v in best_params["cb"].items() if k != "rsm"}
            cb = CatBoostClassifier(
                iterations=3200, learning_rate=0.03,
                bootstrap_type="Bernoulli", eval_metric="Logloss",
                cat_features=all_cat_cols, task_type="GPU",
                random_seed=seed + fold, verbose=0, **cb_params
            )
            cb.fit(
                X_cb.iloc[tr_idx], y_tr,
                eval_set=(X_cb.iloc[val_idx], y_val),
                early_stopping_rounds=100, use_best_model=True
            )
            oof["cb"][val_idx] += cb.predict_proba(X_cb.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["cb"] += cb.predict_proba(X_test_cb)[:, 1] / (N_FOLDS * len(SEEDS))

        rf = RandomForestClassifier(n_estimators=700, n_jobs=-1, random_state=42 + fold, **best_params["rf"])
        rf.fit(X_num.iloc[tr_idx], y_tr)
        oof["rf"][val_idx] = rf.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["rf"] += rf.predict_proba(X_test_num)[:, 1] / N_FOLDS

        et = ExtraTreesClassifier(n_estimators=700, n_jobs=-1, random_state=42 + fold, **best_params["et"])
        et.fit(X_num.iloc[tr_idx], y_tr)
        oof["et"][val_idx] = et.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["et"] += et.predict_proba(X_test_num)[:, 1] / N_FOLDS

        print(
            f"Fold {fold:2d}/{N_FOLDS} ({time.time()-t_start:.0f}s) | UnmLL -> "
            + " | ".join(f"{k}:{log_loss(y[va_u], clip_prob(oof[k][va_u])):.4f}" for k in model_names),
            flush=True
        )

    # -----------------------------------------------------------------------
    # PHASE 3: SANITY CHECKS, SUPER-BLEND (V7.2 + V7 + V6_CB_D8) & META CHECK
    # -----------------------------------------------------------------------
    v6 = np.load(V6_CACHE) if V6_CACHE.exists() else None
    v7 = np.load(V7_CACHE) if V7_CACHE.exists() else None

    print("\n=== SOLO MODEL SANITY CHECK (V7.2 VS V7) ===", flush=True)
    for k in model_names:
        u_auc = roc_auc_score(y[unm_mask], oof[k][unm_mask])
        u_pr = average_precision_score(y[unm_mask], oof[k][unm_mask])
        u_ll = log_loss(y[unm_mask], clip_prob(oof[k][unm_mask]))
        cmp_s = ""
        if v7 is not None and f"oof_{k}" in v7.files:
            v7_ll = log_loss(y[unm_mask], clip_prob(v7[f"oof_{k}"][unm_mask]))
            cmp_s = f" (vs v7: {v7_ll:.5f}, {u_ll - v7_ll:+.5f})"
        print(
            f"  {k:8s} | UnmAUC: {u_auc:.4f} | UnmPR: {u_pr:.4f} | UnmLL: {u_ll:.5f}{cmp_s} | "
            f"OOF: {oof[k].mean():.5f} | Test: {preds[k].mean():.5f}",
            flush=True
        )
        assert abs(preds[k].mean() - oof[k].mean()) < 0.02, f"Mean mismatch in {k}!"

    def fit_blend(names_list, oof_mat, test_mat, label):
        L_o = logit(clip_prob(oof_mat, 1e-6))
        L_t = logit(clip_prob(test_mat, 1e-6))
        x0 = np.ones(len(names_list)) / len(names_list)
        bnds = [(0.0, 1.0)] * len(names_list)
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        r_lin = minimize(
            lambda w: log_loss(y[unm_mask], clip_prob(oof_mat[unm_mask] @ (w / np.sum(w)))),
            x0=x0, bounds=bnds, constraints=cons, options={"ftol": 1e-12}
        )
        w_lin = r_lin.x / np.sum(r_lin.x)
        ll_lin = log_loss(y[unm_mask], clip_prob(oof_mat[unm_mask] @ w_lin))

        r_log = minimize(
            lambda w: log_loss(y[unm_mask], clip_prob(expit(L_o[unm_mask] @ (w / np.sum(w))))),
            x0=x0, bounds=bnds, constraints=cons, options={"ftol": 1e-12}
        )
        w_log = r_log.x / np.sum(r_log.x)
        ll_log = log_loss(y[unm_mask], clip_prob(expit(L_o[unm_mask] @ w_log)))

        if ll_log < ll_lin:
            mode, w, oof_b, test_b, ll = "logit", w_log, expit(L_o @ w_log), expit(L_t @ w_log), ll_log
        else:
            mode, w, oof_b, test_b, ll = "linear", w_lin, oof_mat @ w_lin, test_mat @ w_lin, ll_lin

        print(f"\n--- {label} (Linear: {ll_lin:.5f} | Logit: {ll_log:.5f} -> {mode.upper()}) ---", flush=True)
        for nm, wt in zip(names_list, w):
            if wt >= 0.005:
                print(f"  {nm:12s}: {wt:.3f}", flush=True)
        return mode, w, oof_b, test_b, ll

    P_o8 = np.column_stack([oof[k] for k in model_names])
    P_t8 = np.column_stack([preds[k] for k in model_names])
    best_names, best_mode, best_w, oof_blend, test_blend, best_ll = (
        (model_names,) + fit_blend(model_names, P_o8, P_t8, "V7.2 STANDALONE (8 MODELS)")
    )

    # Also test pooling v7 + v6_cb_d8 diversity!
    pool_names = list(model_names)
    pool_o = [oof[k] for k in model_names]
    pool_t = [preds[k] for k in model_names]
    if v7 is not None:
        for k in ["xgb", "lgb", "lgb_et", "lgb_unm", "cb", "rf", "et"]:
            if f"oof_{k}" in v7.files:
                pool_names.append(f"v7_{k}")
                pool_o.append(v7[f"oof_{k}"])
                pool_t.append(v7[f"test_{k}"])
    if v6 is not None and "oof_cb" in v6.files:
        pool_names.append("v6_cb_d8")
        pool_o.append(v6["oof_cb"])
        pool_t.append(v6["test_cb"])

    if len(pool_names) > len(model_names):
        m2, w2, ob2, tb2, ll2 = fit_blend(
            pool_names, np.column_stack(pool_o), np.column_stack(pool_t),
            f"SUPER-POOL V7.2 + V7 + V6_CB ({len(pool_names)} MODELS)"
        )
        if ll2 < best_ll - 1e-5:
            best_names, best_mode, best_w, oof_blend, test_blend, best_ll = pool_names, m2, w2, ob2, tb2, ll2

    # Optional 10-fold residual 3-flag logistic meta-calibrator (keep only if strictly lowers nested UnmLL!)
    Xm_tr = np.column_stack([logit(clip_prob(oof_blend, 1e-6)), F_tr])
    Xm_te = np.column_stack([logit(clip_prob(test_blend, 1e-6)), F_te])
    oof_meta = np.zeros(len(y))
    te_meta = np.zeros(len(test))
    for tr_i, va_i in skf.split(Xm_tr, y):
        tu = tr_i[unm_mask[tr_i]]
        lr = LogisticRegression(C=0.5, max_iter=1000).fit(Xm_tr[tu], y[tu])
        oof_meta[va_i] = lr.predict_proba(Xm_tr[va_i])[:, 1]
        te_meta += lr.predict_proba(Xm_te)[:, 1] / N_FOLDS

    ll_meta = log_loss(y[unm_mask], clip_prob(oof_meta[unm_mask]))
    ll_raw = log_loss(y[unm_mask], clip_prob(oof_blend[unm_mask]))
    use_meta = ll_meta < ll_raw - 1e-5
    print(f"\n3-Flag Chain Meta-Calibrator -> Raw UnmLL: {ll_raw:.5f} | Meta UnmLL: {ll_meta:.5f} | Keep: {use_meta}", flush=True)
    if use_meta:
        oof_blend, test_blend = oof_meta, te_meta

    # Apply exact entity-link override
    oof_final = oof_blend.copy()
    oof_final[tr_link == "success"] = 1.0
    oof_final[tr_link.isin(["failure", "other"])] = 0.0

    test_final = test_blend.copy()
    test_final[te_link == "success"] = 1.0
    test_final[te_link.isin(["failure", "other"])] = 0.0

    print("\n" + "=" * 80, flush=True)
    print("FINAL V7.2 RESULTS (VS V7)", flush=True)
    print("=" * 80, flush=True)
    print(
        f"Before Override -> BaseAUC: {roc_auc_score(y, oof_blend):.4f} | "
        f"UnmAUC: {roc_auc_score(y[unm_mask], oof_blend[unm_mask]):.4f} | "
        f"UnmPR: {average_precision_score(y[unm_mask], oof_blend[unm_mask]):.4f} | "
        f"UnmLL: {log_loss(y[unm_mask], clip_prob(oof_blend[unm_mask])):.5f}",
        flush=True
    )
    print(
        f"After Override  -> CombAUC: {roc_auc_score(y, oof_final):.4f} | "
        f"CombPR: {average_precision_score(y, oof_final):.4f} | "
        f"CombLL: {log_loss(y, clip_prob(oof_final)):.5f}",
        flush=True
    )

    if v7 is not None:
        l7 = -(y * np.log(clip_prob(v7["oof_final"])) + (1 - y) * np.log(1 - clip_prob(v7["oof_final"])))
        l72 = -(y * np.log(clip_prob(oof_final)) + (1 - y) * np.log(1 - clip_prob(oof_final)))
        rng = np.random.default_rng(42)
        d = np.array([l72[idx].mean() - l7[idx].mean() for idx in (rng.integers(0, len(y), size=len(y)) for _ in range(2000))])
        print(
            f"vs V7 -> CombLL: {log_loss(y, clip_prob(v7['oof_final'])):.5f} -> {log_loss(y, clip_prob(oof_final)):.5f} "
            f"({d.mean():+.5f} ± {d.std():.5f}, P(v7.2 better)={100*(d<0).mean():.1f}%)",
            flush=True
        )

    t_bayes_oof, ef1_oof, k_oof = expected_f1_threshold(oof_final)
    t_bayes_te, ef1_te, k_te = expected_f1_threshold(test_final)
    print(
        f"\nExact Bayes Expected-F1 -> OOF t*: {t_bayes_oof:.4f} (EF1: {ef1_oof:.4f}, {100*k_oof/len(y):.2f}%) | "
        f"Test t*: {t_bayes_te:.4f} (EF1: {ef1_te:.4f}, {100*k_te/len(test):.2f}%)",
        flush=True
    )
    print(f"OOF F1 at Bayes t* ({t_bayes_oof:.4f}): {f1_score(y, (oof_final >= t_bayes_oof).astype(int)):.4f}", flush=True)
    for t in [0.28, 0.29, 0.30, 0.31, 0.32, 0.33]:
        pt = (oof_final >= t).astype(int)
        print(f"  t={t:.2f} -> F1: {f1_score(y, pt):.4f} | Pos%: {pt.mean()*100:.2f}%", flush=True)

    np.savez(
        DATA_DIR / "v7_2_probs_cache.npz",
        y=y,
        oof_blend=oof_blend,
        test_blend=test_blend,
        oof_final=oof_final,
        test_final=test_final,
        weights=best_w,
        model_names=np.array(best_names),
        blend_mode=best_mode,
        use_meta=use_meta,
        final_t=t_bayes_oof,
        **{f"oof_{k}": oof[k] for k in model_names},
        **{f"test_{k}": preds[k] for k in model_names},
    )

    sub = pd.DataFrame({
        "id": test["id"],
        "y": (test_final >= t_bayes_oof).astype(int)
    })
    out_path = SUB_DIR / "submission_v7_2.csv"
    sub.to_csv(out_path, index=False)

    assert list(sub.columns) == list(sample_sub.columns), "Wrong column names!"
    assert len(sub) == len(sample_sub) == 9043, "Wrong row count!"
    assert (sub["id"] == sample_sub["id"]).all(), "ID order mismatch!"
    assert not sub.isnull().any().any(), "Found NaN predictions!"
    assert set(sub["y"].unique()).issubset({0, 1}), "Predictions must be 0 or 1!"

    print(f"\nSaved {out_path}! All Kaggle format checks passed.", flush=True)
    print(f"Predicted positives (1s): {sub['y'].sum()} ({sub['y'].mean()*100:.2f}%)", flush=True)
    for tag in ["submission_v4.csv", "submission_v7.csv"]:
        p = SUB_DIR / tag
        if p.exists():
            prev = pd.read_csv(p)
            flips = (sub["y"] != prev["y"]).sum()
            print(f"Predictions changed vs {tag}: {flips} / {len(sub)} ({flips/len(sub)*100:.2f}%)", flush=True)
    print(f"Total runtime: {time.time() - t_start:.1f}s", flush=True)
    print(sub.head(5), flush=True)


if __name__ == "__main__":
    main()
