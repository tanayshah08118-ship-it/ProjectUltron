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
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def clip_prob(p, eps=1e-15):
    return np.clip(p, eps, 1.0 - eps)


def build_features(train, test):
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
    full["has_fut_strict"] = full["id"].isin(link_map).astype(int)

    # [g1] Backward multi-hop ancestor history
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

    dw_sizes = full.groupby("day_wave_id")["id"].count()
    full["prev_day_wave_size"] = (full["day_wave_id"] - 1).map(dw_sizes).fillna(full["day_wave_size"])
    full["next_day_wave_size"] = (full["day_wave_id"] + 1).map(dw_sizes).fillna(full["day_wave_size"])
    full["dw_pct_cellular"] = (full["contact"] == "cellular").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_pout_succ"] = (full["poutcome"] == "success").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_housing"] = (full["housing"] == "yes").groupby(full["day_wave_id"]).transform("mean")
    full["dw_age_mean"] = full.groupby("day_wave_id")["age"].transform("mean")
    full["dw_balance_median"] = full.groupby("day_wave_id")["balance"].transform("median")
    full["dw_campaign_mean"] = full.groupby("day_wave_id")["campaign"].transform("mean")

    # [g4] Campaign-wave context ratios
    full["age_bal_ratio"] = full["balance"] / (full["age"] + 1)
    full["dw_pct_pout_fail"] = (full["poutcome"] == "failure").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pct_pout_other"] = (full["poutcome"] == "other").groupby(full["day_wave_id"]).transform("mean")
    full["dw_pdays_pos_pct"] = (full["pdays"] > 0).groupby(full["day_wave_id"]).transform("mean")
    full["dw_prev_mean"] = full.groupby("day_wave_id")["previous"].transform("mean")
    full["w_pct_cellular"] = (full["contact"] == "cellular").groupby(full["wave_id"]).transform("mean")
    full["w_pct_pout_succ"] = (full["poutcome"] == "success").groupby(full["wave_id"]).transform("mean")
    full["w_age_mean"] = full.groupby("wave_id")["age"].transform("mean")
    full["w_bal_median"] = full.groupby("wave_id")["balance"].transform("median")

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

    X_cb = X_raw.copy()
    X_test_cb = X_test_raw.copy()
    for c in all_cat_cols:
        X_cb[c] = X_cb[c].astype(str)
        X_test_cb[c] = X_test_cb[c].astype(str)

    X_low = X_raw[low_cols].copy()
    X_test_low = X_test_raw[low_cols].copy()
    for c in low_cat_cols:
        X_low[c] = X_low[c].astype("category")
        X_test_low[c] = pd.Categorical(X_test_low[c], categories=X_low[c].cat.categories)

    unm_cols = [c for c in low_cols if c != "has_fut_strict"]
    X_unm = X_low[unm_cols]
    X_test_unm = X_test_low[unm_cols]

    X_num = X_low.copy()
    X_test_num = X_test_low.copy()
    for c in low_cat_cols:
        X_num[c] = X_num[c].cat.codes
        X_test_num[c] = X_test_num[c].cat.codes
    for df in (X_num, X_test_num):
        df["pdays_clean"] = df["pdays_clean"].fillna(-1)
        df["pdays_prev_ratio"] = df["pdays_prev_ratio"].fillna(-1)

    return {
        "X_low": X_low, "X_test_low": X_test_low,
        "X_unm": X_unm, "X_test_unm": X_test_unm,
        "X_cb": X_cb, "X_test_cb": X_test_cb,
        "X_num": X_num, "X_test_num": X_test_num,
        "all_cat_cols": all_cat_cols, "low_cat_cols": low_cat_cols,
        "tr_link": tr_link, "te_link": te_link, "unm_mask": unm_mask,
    }


def main():
    parser = argparse.ArgumentParser(description="Deep Optuna tuning (v7) starting from v6 winners")
    parser.add_argument("--folds", type=int, default=5, help="Inner CV folds for tuning (default 5)")
    parser.add_argument("--xgb-trials", type=int, default=50)
    parser.add_argument("--lgb-trials", type=int, default=60)
    parser.add_argument("--lgb-et-trials", type=int, default=40)
    parser.add_argument("--lgb-unm-trials", type=int, default=40)
    parser.add_argument("--rf-trials", type=int, default=16)
    parser.add_argument("--et-trials", type=int, default=16)
    parser.add_argument("--cb-trials", type=int, default=10)
    args = parser.parse_args()

    BASE_DIR = Path(__file__).resolve().parent.parent
    V6_PARAMS = BASE_DIR / "v6_best_params.json"
    OUT_PARAMS = BASE_DIR / "v7_best_params.json"

    train = pd.read_csv(BASE_DIR / "train(1).csv")
    test = pd.read_csv(BASE_DIR / "test(1).csv")
    y = train["y"].values
    data = build_features(train, test)
    X_low, X_unm, X_cb, X_num = data["X_low"], data["X_unm"], data["X_cb"], data["X_num"]
    all_cat_cols = data["all_cat_cols"]
    unm_mask = data["unm_mask"]

    with open(V6_PARAMS, "r", encoding="utf-8") as f:
        v6p = json.load(f)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    splits = list(skf.split(X_low, y))
    best_params = {}
    scores = {}

    print("=" * 78, flush=True)
    print(f"V7 EXPANDED OPTUNA TUNING ({args.folds}-FOLD INNER CV, ENQUEUEING V6 WINNERS)", flush=True)
    print("=" * 78, flush=True)

    # 1. XGBoost (expanded lower colsample_bytree & max_cat_threshold + colsample_bynode)
    def obj_xgb(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 50.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.60, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.15, 0.60),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.40, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.5),
            "max_cat_to_onehot": trial.suggest_int("max_cat_to_onehot", 2, 10),
            "max_cat_threshold": trial.suggest_int("max_cat_threshold", 4, 36),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            xm = xgb.XGBClassifier(
                n_estimators=2500, learning_rate=0.03,
                tree_method="hist", device="cuda",
                enable_categorical=True, eval_metric="logloss",
                early_stopping_rounds=60,
                random_state=42 + f_i, **params
            )
            xm.fit(X_low.iloc[tr_i], y[tr_i], eval_set=[(X_low.iloc[va_i], y[va_i])], verbose=False)
            oof_in[va_i] = xm.predict_proba(X_low.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=101, multivariate=True))
    enq_xgb = dict(v6p["xgb"])
    enq_xgb["colsample_bynode"] = 1.0
    st.enqueue_trial(enq_xgb)
    st.optimize(obj_xgb, n_trials=args.xgb_trials)
    v6_xgb_ll = st.trials[0].value
    best_params["xgb"] = st.best_params
    scores["xgb"] = {"v6_seed": v6_xgb_ll, "v7_best": st.best_value}
    print(f"XGB ({args.xgb_trials}t, {time.time()-t0:.0f}s) | v6: {v6_xgb_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_xgb_ll:+.5f}) | {st.best_params}", flush=True)

    # 2. LightGBM Full (expanded max_depth, min_child_samples, cat_smooth, cat_l2, path_smooth)
    def obj_lgb(trial):
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "max_depth": trial.suggest_int("max_depth", 6, 18),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.60, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.20, 0.65),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.45, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 20.0, 220.0),
            "cat_l2": trial.suggest_float("cat_l2", 1.0, 40.0, log=True),
            "path_smooth": trial.suggest_float("path_smooth", 0.0, 20.0),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.35),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            lm = lgb.LGBMClassifier(
                n_estimators=2500, learning_rate=0.03, subsample_freq=1,
                n_jobs=-1, random_state=42 + f_i, verbose=-1, **params
            )
            lm.fit(
                X_low.iloc[tr_i], y[tr_i],
                eval_X=X_low.iloc[va_i], eval_y=y[va_i],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(60, verbose=False)]
            )
            oof_in[va_i] = lm.predict_proba(X_low.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=102, multivariate=True))
    enq_lgb = dict(v6p["lgb"])
    enq_lgb["colsample_bynode"] = 1.0
    enq_lgb["cat_l2"] = 10.0
    enq_lgb["path_smooth"] = 0.0
    st.enqueue_trial(enq_lgb)
    st.optimize(obj_lgb, n_trials=args.lgb_trials)
    v6_lgb_ll = st.trials[0].value
    best_params["lgb"] = st.best_params
    scores["lgb"] = {"v6_seed": v6_lgb_ll, "v7_best": st.best_value}
    print(f"LGB ({args.lgb_trials}t, {time.time()-t0:.0f}s) | v6: {v6_lgb_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_lgb_ll:+.5f}) | {st.best_params}", flush=True)

    # 3. LightGBM Extra-Trees (NEW! extra_trees=True for randomized-split boosting diversity)
    def obj_lgb_et(trial):
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 20, 127),
            "max_depth": trial.suggest_int("max_depth", 6, 20),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.80),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 20.0, 220.0),
            "cat_l2": trial.suggest_float("cat_l2", 1.0, 40.0, log=True),
            "path_smooth": trial.suggest_float("path_smooth", 0.0, 25.0),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.30),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            lm = lgb.LGBMClassifier(
                n_estimators=3000, learning_rate=0.03, subsample_freq=1,
                extra_trees=True, n_jobs=-1, random_state=242 + f_i, verbose=-1, **params
            )
            lm.fit(
                X_low.iloc[tr_i], y[tr_i],
                eval_X=X_low.iloc[va_i], eval_y=y[va_i],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(70, verbose=False)]
            )
            oof_in[va_i] = lm.predict_proba(X_low.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=103, multivariate=True))
    st.optimize(obj_lgb_et, n_trials=args.lgb_et_trials)
    best_params["lgb_et"] = st.best_params
    scores["lgb_et"] = {"v7_best": st.best_value}
    print(f"LGB_ET ({args.lgb_et_trials}t, {time.time()-t0:.0f}s) | v7: {st.best_value:.5f} | {st.best_params}", flush=True)

    # 4. LightGBM Unmatched-Only Specialist (expanded walls)
    def obj_lgb_unm(trial):
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 79),
            "max_depth": trial.suggest_int("max_depth", 5, 16),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 70),
            "subsample": trial.suggest_float("subsample", 0.60, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.15, 0.60),
            "colsample_bynode": trial.suggest_float("colsample_bynode", 0.45, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 30.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 20.0, 220.0),
            "cat_l2": trial.suggest_float("cat_l2", 1.0, 40.0, log=True),
            "path_smooth": trial.suggest_float("path_smooth", 0.0, 20.0),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.35),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            tr_u = tr_i[unm_mask[tr_i]]
            va_u = va_i[unm_mask[va_i]]
            lu = lgb.LGBMClassifier(
                n_estimators=2500, learning_rate=0.03, subsample_freq=1,
                n_jobs=-1, random_state=142 + f_i, verbose=-1, **params
            )
            lu.fit(
                X_unm.iloc[tr_u], y[tr_u],
                eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(60, verbose=False)]
            )
            oof_in[va_u] = lu.predict_proba(X_unm.iloc[va_u])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=104, multivariate=True))
    enq_unm = dict(v6p["lgb_unm"])
    enq_unm["colsample_bynode"] = 1.0
    enq_unm["cat_l2"] = 10.0
    enq_unm["path_smooth"] = 0.0
    st.enqueue_trial(enq_unm)
    st.optimize(obj_lgb_unm, n_trials=args.lgb_unm_trials)
    v6_unm_ll = st.trials[0].value
    best_params["lgb_unm"] = st.best_params
    scores["lgb_unm"] = {"v6_seed": v6_unm_ll, "v7_best": st.best_value}
    print(f"LGB_unm ({args.lgb_unm_trials}t, {time.time()-t0:.0f}s) | v6: {v6_unm_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_unm_ll:+.5f}) | {st.best_params}", flush=True)

    # 5. Random Forest (FIRST TIME TUNED!)
    def obj_rf(trial):
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 10, 26),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 18),
            "max_features": trial.suggest_float("max_features", 0.10, 0.55),
            "max_samples": trial.suggest_float("max_samples", 0.60, 0.99),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            rf = RandomForestClassifier(n_estimators=250, n_jobs=-1, random_state=42 + f_i, **params)
            rf.fit(X_num.iloc[tr_i], y[tr_i])
            oof_in[va_i] = rf.predict_proba(X_num.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=105, multivariate=True))
    st.enqueue_trial({"criterion": "gini", "max_depth": 16, "min_samples_leaf": 6, "max_features": 0.127, "max_samples": 0.99})
    st.optimize(obj_rf, n_trials=args.rf_trials)
    v6_rf_ll = st.trials[0].value
    best_params["rf"] = st.best_params
    scores["rf"] = {"v6_seed": v6_rf_ll, "v7_best": st.best_value}
    print(f"RF ({args.rf_trials}t, {time.time()-t0:.0f}s) | v6: {v6_rf_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_rf_ll:+.5f}) | {st.best_params}", flush=True)

    # 6. Extra Trees (FIRST TIME TUNED!)
    def obj_et(trial):
        params = {
            "criterion": trial.suggest_categorical("criterion", ["gini", "log_loss"]),
            "max_depth": trial.suggest_int("max_depth", 12, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 16),
            "max_features": trial.suggest_float("max_features", 0.10, 0.80),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(splits):
            et = ExtraTreesClassifier(n_estimators=250, n_jobs=-1, random_state=42 + f_i, **params)
            et.fit(X_num.iloc[tr_i], y[tr_i])
            oof_in[va_i] = et.predict_proba(X_num.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    t0 = time.time()
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=106, multivariate=True))
    st.enqueue_trial({"criterion": "gini", "max_depth": 18, "min_samples_leaf": 6, "max_features": 0.127})
    st.optimize(obj_et, n_trials=args.et_trials)
    v6_et_ll = st.trials[0].value
    best_params["et"] = st.best_params
    scores["et"] = {"v6_seed": v6_et_ll, "v7_best": st.best_value}
    print(f"ET ({args.et_trials}t, {time.time()-t0:.0f}s) | v6: {v6_et_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_et_ll:+.5f}) | {st.best_params}", flush=True)

    # 7. GPU-accelerated CatBoost refinement (starting from v6's cb winner; rsm omitted for GPU)
    cb_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cb_splits = list(cb_skf.split(X_cb, y))

    def obj_cb(trial):
        params = {
            "depth": trial.suggest_int("depth", 6, 9),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.2, 3.0),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 2),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 30),
            "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 20),
        }
        oof_in = np.zeros(len(y))
        for f_i, (tr_i, va_i) in enumerate(cb_splits):
            cb = CatBoostClassifier(
                iterations=1800, learning_rate=0.05,
                bootstrap_type="Bernoulli", eval_metric="Logloss",
                cat_features=all_cat_cols, task_type="GPU",
                random_seed=42 + f_i, verbose=0, **params
            )
            cb.fit(X_cb.iloc[tr_i], y[tr_i], eval_set=(X_cb.iloc[va_i], y[va_i]),
                   early_stopping_rounds=50, use_best_model=True)
            oof_in[va_i] = cb.predict_proba(X_cb.iloc[va_i])[:, 1]
        return log_loss(y[unm_mask], clip_prob(oof_in[unm_mask]))

    if args.cb_trials > 0:
        t0 = time.time()
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=107, multivariate=True))
        enq_cb = {k: v for k, v in v6p["cb"].items() if k != "rsm"}
        enq_cb["one_hot_max_size"] = 2
        st.enqueue_trial(enq_cb)
        st.optimize(obj_cb, n_trials=args.cb_trials)
        v6_cb_ll = st.trials[0].value
        best_params["cb"] = st.best_params
        scores["cb"] = {"v6_seed": v6_cb_ll, "v7_best": st.best_value}
        print(f"CB ({args.cb_trials}t, {time.time()-t0:.0f}s) | v6: {v6_cb_ll:.5f} -> v7: {st.best_value:.5f} ({st.best_value - v6_cb_ll:+.5f}) | {st.best_params}", flush=True)
    else:
        best_params["cb"] = v6p["cb"]

    with open(OUT_PARAMS, "w", encoding="utf-8") as f:
        json.dump({"params": best_params, "tuning_scores": scores}, f, indent=2)
    print(f"\nSaved expanded Optuna params to {OUT_PARAMS}!", flush=True)


if __name__ == "__main__":
    main()
