import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
t_start = time.time()
# 1. LOAD DATA
train = pd.read_csv("train(1).csv")
test = pd.read_csv("test(1).csv")
sample_sub = pd.read_csv("sample_submission.csv")
y = train["y"].values

print(f"Train: {train.shape} | Test: {test.shape} | Positive rate: {y.mean():.4f}")

# 2. FEATURE ENGINEERING (ZERO TARGET LEAKAGE — 47 PROVEN FEATURES)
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

dw_sizes = full.groupby("day_wave_id")["id"].count()
full["prev_day_wave_size"] = (full["day_wave_id"] - 1).map(dw_sizes).fillna(full["day_wave_size"])
full["next_day_wave_size"] = (full["day_wave_id"] + 1).map(dw_sizes).fillna(full["day_wave_size"])

# Target-free campaign-day audience composition
full["dw_pct_cellular"] = full.groupby("day_wave_id")["contact"].transform(lambda s: (s == "cellular").mean())
full["dw_pct_pout_succ"] = full.groupby("day_wave_id")["poutcome"].transform(lambda s: (s == "success").mean())
full["dw_pct_housing"] = full.groupby("day_wave_id")["housing"].transform(lambda s: (s == "yes").mean())
full["dw_age_mean"] = full.groupby("day_wave_id")["age"].transform("mean")
full["dw_balance_median"] = full.groupby("day_wave_id")["balance"].transform("median")
full["dw_campaign_mean"] = full.groupby("day_wave_id")["campaign"].transform("mean")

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

base_cols = [c for c in full.columns if c not in ["is_tr", "orig_idx"]]
all_cat_cols = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "poutcome",
    "poutcome_contact", "housing_loan", "job_education", "month_poutcome",
    "wave_id_cat", "day_wave_id_cat"
]
low_cat_cols = [c for c in all_cat_cols if c != "day_wave_id_cat"]
num_cols = [c for c in base_cols if c not in all_cat_cols]

X_raw = full[full["is_tr"] == 1].sort_values("orig_idx")[base_cols].reset_index(drop=True)
X_test_raw = full[full["is_tr"] == 0].sort_values("orig_idx")[base_cols].reset_index(drop=True)

# CatBoost view (keeps 561-level day_wave_id_cat for native Ordered Target Statistics)
X_cb = X_raw.copy()
X_test_cb = X_test_raw.copy()
for c in all_cat_cols:
    X_cb[c] = X_cb[c].astype(str)
    X_test_cb[c] = X_test_cb[c].astype(str)

# XGBoost & LightGBM view (excludes high-card day_wave_id_cat for clean calibration)
low_cols = num_cols + low_cat_cols
X_low = X_raw[low_cols].copy()
X_test_low = X_test_raw[low_cols].copy()
for c in low_cat_cols:
    X_low[c] = X_low[c].astype("category")
    X_test_low[c] = pd.Categorical(X_test_low[c], categories=X_low[c].cat.categories)

print(f"Features: {len(low_cols)} (XGB/LGB) | {len(base_cols)} (CatBoost)")

# 3. FAST 5-FOLD LOG-LOSS-CALIBRATED TRIO (XGB + LGB + CATBOOST)
#    All 3 stop on LogLoss so probabilities align identically across folds!
N_FOLDS = 5
SEEDS_FAST = [42, 2026]
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

model_names = ["xgboost", "lightgbm", "catboost"]
oof = {n: np.zeros(len(X_raw)) for n in model_names}
preds = {n: np.zeros(len(X_test_raw)) for n in model_names}

print(f"\nStarting fast {N_FOLDS}-Fold LogLoss-calibrated trio (2 seeds for XGB/LGB, 1 fast seed for CB)...")

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y), 1):
    y_tr, y_val = y[tr_idx], y[val_idx]

    # --- 1. XGBoost (2-seed bagged, LogLoss early stopping) ---
    for seed in SEEDS_FAST:
        xm = xgb.XGBClassifier(
            n_estimators=2000,
            learning_rate=0.025,
            max_depth=6,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            reg_lambda=5.0,
            enable_categorical=True,
            eval_metric="logloss",
            early_stopping_rounds=60,
            n_jobs=-1,
            random_state=seed + fold
        )
        xm.fit(X_low.iloc[tr_idx], y_tr, eval_set=[(X_low.iloc[val_idx], y_val)], verbose=False)
        oof["xgboost"][val_idx] += xm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS_FAST)
        preds["xgboost"] += xm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS_FAST))

    # --- 2. LightGBM (2-seed bagged, binary_logloss early stopping, NO 561-cat drift) ---
    for seed in SEEDS_FAST:
        lm = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.025,
            num_leaves=31,
            max_depth=7,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            reg_lambda=5.0,
            cat_smooth=20.0,
            n_jobs=-1,
            random_state=seed + fold,
            verbose=-1
        )
        lm.fit(
            X_low.iloc[tr_idx], y_tr,
            eval_X=X_low.iloc[val_idx],
            eval_y=y_val,
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(60, verbose=False)]
        )
        oof["lightgbm"][val_idx] += lm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS_FAST)
        preds["lightgbm"] += lm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS_FAST))

    # --- 3. CatBoost (Logloss early stopping + max_ctr_complexity=1 for speed!) ---
    cb = CatBoostClassifier(
        iterations=1800,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        max_ctr_complexity=1,
        random_strength=1.0,
        subsample=0.8,
        bootstrap_type="Bernoulli",
        eval_metric="Logloss",
        random_seed=42 + fold,
        cat_features=all_cat_cols,
        thread_count=-1,
        verbose=0
    )
    cb.fit(
        X_cb.iloc[tr_idx], y_tr,
        eval_set=(X_cb.iloc[val_idx], y_val),
        early_stopping_rounds=70,
        use_best_model=True
    )
    oof["catboost"][val_idx] = cb.predict_proba(X_cb.iloc[val_idx])[:, 1]
    preds["catboost"] += cb.predict_proba(X_test_cb)[:, 1] / N_FOLDS

    print(
        f"Fold {fold}/{N_FOLDS} ({time.time()-t_start:.0f}s) | "
        f"XGB: {roc_auc_score(y_val, oof['xgboost'][val_idx]):.4f} | "
        f"LGB: {roc_auc_score(y_val, oof['lightgbm'][val_idx]):.4f} | "
        f"CB: {roc_auc_score(y_val, oof['catboost'][val_idx]):.4f}"
    )

# 4. EVALUATE CALIBRATED TRIO & LEARN SIMPLEX LOG-LOSS WEIGHTS
print("\n" + "=" * 82)
print("INDIVIDUAL MODEL 5-FOLD OOF RESULTS (LOG-LOSS CALIBRATED)")
print("=" * 82)
for n in model_names:
    auc = roc_auc_score(y, oof[n])
    ll = log_loss(y, oof[n])
    grid = np.linspace(0.15, 0.45, 61)
    best_t, best_f = max(((t, f1_score(y, (oof[n] >= t).astype(int))) for t in grid), key=lambda x: x[1])
    print(f"{n:<10s} | OOF AUC: {auc:.4f} | LogLoss: {ll:.4f} | Best OOF F1: {best_f:.4f} (t={best_t:.3f})")

P_oof = np.column_stack([oof[n] for n in model_names])
P_test = np.column_stack([preds[n] for n in model_names])

res = minimize(
    lambda w: log_loss(y, np.clip(P_oof @ (w / w.sum()), 1e-15, 1 - 1e-15)),
    x0=np.array([0.5, 0.3, 0.2]),
    bounds=[(0.0, 1.0)] * len(model_names),
    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    options={"ftol": 1e-12}
)
w_opt = res.x / res.x.sum()

oof_blend = P_oof @ w_opt
test_blend = P_test @ w_opt

# Save probabilities to disk so future threshold sweeps take 0.1s!
np.savez(
    "v3_probs_cache.npz",
    y=y,
    oof_blend=oof_blend,
    test_blend=test_blend,
    oof_xgb=oof["xgboost"],
    oof_lgb=oof["lightgbm"],
    oof_cb=oof["catboost"],
    test_xgb=preds["xgboost"],
    test_lgb=preds["lightgbm"],
    test_cb=preds["catboost"],
    weights=w_opt
)

print("\n" + "=" * 82)
print("OPTIMAL LOG-LOSS BLEND WEIGHTS")
print("=" * 82)
for n, w in zip(model_names, w_opt):
    print(f"  {n:<10s}: {w:.3f}")
print(f"\nTrio Blend | OOF AUC: {roc_auc_score(y, oof_blend):.4f} | LogLoss: {log_loss(y, oof_blend):.4f}")

# 5. BAYES-OPTIMAL F1 THRESHOLD (t* = F1* / 2) VS EMPIRICAL PLATEAU
bayes_t = 0.26
for _ in range(15):
    f1_cur = f1_score(y, (oof_blend >= bayes_t).astype(int))
    bayes_t = 0.5 * bayes_t + 0.5 * (f1_cur / 2.0)

bayes_f1 = f1_score(y, (oof_blend >= bayes_t).astype(int))
grid = np.linspace(0.18, 0.36, 37)
emp_t, emp_f1 = max(((t, f1_score(y, (oof_blend >= t).astype(int))) for t in grid), key=lambda x: x[1])

print("\nThreshold Comparison on Calibrated Trio:")
for t in [0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.30]:
    pt = (oof_blend >= t).astype(int)
    print(f"  t={t:.2f} -> F1: {f1_score(y, pt):.4f} | P: {precision_score(y, pt):.3f} | R: {recall_score(y, pt):.3f} | Pos%: {pt.mean()*100:.1f}%")

print(f"\nEmpirical Peak Threshold:        t = {emp_t:.3f} -> OOF F1: {emp_f1:.4f}")
print(f"Bayes-Optimal Threshold (F1*/2): t = {bayes_t:.3f} -> OOF F1: {bayes_f1:.4f}")

# Export submission_v3.csv using the mathematically grounded Bayes-optimal threshold
final_preds = (test_blend >= bayes_t).astype(int)
sub_v3 = pd.DataFrame({"id": test["id"], "y": final_preds})
sub_v3.to_csv("submission_v3.csv", index=False)

assert list(sub_v3.columns) == list(sample_sub.columns)
assert len(sub_v3) == len(sample_sub)
assert (sub_v3["id"] == sample_sub["id"]).all()
assert not sub_v3.isnull().any().any()
assert set(sub_v3["y"].unique()).issubset({0, 1})

print(f"\nSaved submission_v3.csv! Shape: {sub_v3.shape}")
print(f"Predicted positives (1s): {sub_v3['y'].sum()} ({sub_v3['y'].mean()*100:.1f}%)")
print(f"Saved cached probabilities to: v3_probs_cache.npz")
print(f"Total runtime: {time.time() - t_start:.1f}s")
