import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

t_start = time.time()

# 1. Loading Data
train = pd.read_csv("train(1).csv")
test = pd.read_csv("test(1).csv")
sample_sub = pd.read_csv("sample_submission.csv")
y = train["y"].values

print(f"Train: {train.shape} | Test: {test.shape} | Positive rate: {y.mean():.4f}")

# 2. FEATURE ENGINEERING 
full = pd.concat([
    train.drop(columns=["y"]).assign(is_tr=1, orig_idx=np.arange(len(train))),
    test.assign(is_tr=0, orig_idx=np.arange(len(test)))
], ignore_index=True)

# Sorting chronologically along contiguous campaign id (0..45210)
full = full.sort_values("id").reset_index(drop=True)

month_map = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
}
full["month_num"] = full["month"].map(month_map)
full["month_sin"] = np.sin(2 * np.pi * full["month_num"] / 12)
full["month_cos"] = np.cos(2 * np.pi * full["month_num"] / 12)

# Reconstruct chronological campaign month waves (30 waves) & day waves (561 days)
full["wave_id"] = (full["month_num"] != full["month_num"].shift(1)).astype(int).cumsum()
full["wave_size"] = full.groupby("wave_id")["id"].transform("count")
full["wave_pos_pct"] = full.groupby("wave_id").cumcount() / full["wave_size"]

day_change = (full["day"] != full["day"].shift(1)) | (full["wave_id"] != full["wave_id"].shift(1))
full["day_wave_id"] = day_change.astype(int).cumsum()
full["day_wave_size"] = full.groupby("day_wave_id")["id"].transform("count")
full["day_pos_pct"] = full.groupby("day_wave_id").cumcount() / full["day_wave_size"]

full["year_idx"] = (full["month_num"] < full["month_num"].shift(1)).fillna(False).astype(int).cumsum()

# Neighboring campaign-day call volume (purely target-free)
dw_sizes = full.groupby("day_wave_id")["id"].count()
full["prev_day_wave_size"] = (full["day_wave_id"] - 1).map(dw_sizes).fillna(full["day_wave_size"])
full["next_day_wave_size"] = (full["day_wave_id"] + 1).map(dw_sizes).fillna(full["day_wave_size"])

# Target-free campaign-day audience composition (helps even on rare/unseen test days!)
full["dw_pct_cellular"] = full.groupby("day_wave_id")["contact"].transform(lambda s: (s == "cellular").mean())
full["dw_pct_pout_succ"] = full.groupby("day_wave_id")["poutcome"].transform(lambda s: (s == "success").mean())
full["dw_pct_housing"] = full.groupby("day_wave_id")["housing"].transform(lambda s: (s == "yes").mean())
full["dw_age_mean"] = full.groupby("day_wave_id")["age"].transform("mean")
full["dw_balance_median"] = full.groupby("day_wave_id")["balance"].transform("median")
full["dw_campaign_mean"] = full.groupby("day_wave_id")["campaign"].transform("mean")

# Customer & contact history features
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

# High-signal categorical interaction pairs
full["poutcome_contact"] = full["poutcome"].astype(str) + "_" + full["contact"].astype(str)
full["housing_loan"] = full["housing"].astype(str) + "_" + full["loan"].astype(str)
full["job_education"] = full["job"].astype(str) + "_" + full["education"].astype(str)
full["month_poutcome"] = full["month"].astype(str) + "_" + full["poutcome"].astype(str)
full["wave_id_cat"] = full["wave_id"].astype(str)
full["day_wave_id_cat"] = full["day_wave_id"].astype(str)

# Split back to original train / test order
base_cols = [c for c in full.columns if c not in ["is_tr", "orig_idx"]]
raw_cat_cols = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "poutcome",
    "poutcome_contact", "housing_loan", "job_education", "month_poutcome",
    "wave_id_cat", "day_wave_id_cat"
]
low_card_cat_cols = [c for c in raw_cat_cols if c != "day_wave_id_cat"]
num_cols = [c for c in base_cols if c not in raw_cat_cols]

X_raw = full[full["is_tr"] == 1].sort_values("orig_idx")[base_cols].reset_index(drop=True)
X_test_raw = full[full["is_tr"] == 0].sort_values("orig_idx")[base_cols].reset_index(drop=True)

print(f"Engineered features: {len(base_cols)} ({len(num_cols)} numeric, {len(raw_cat_cols)} categorical)")

# Prepare framework-specific views (shared exact row order)
X_cb = X_raw.copy()
X_test_cb = X_test_raw.copy()
for c in raw_cat_cols:
    X_cb[c] = X_cb[c].astype(str)
    X_test_cb[c] = X_test_cb[c].astype(str)

X_tree = X_raw.copy()
X_test_tree = X_test_raw.copy()
for c in raw_cat_cols:
    X_tree[c] = X_tree[c].astype("category")
    X_test_tree[c] = pd.Categorical(X_test_tree[c], categories=X_tree[c].cat.categories)

# For HistGradientBoostingClassifier (strict <= 255 categories limit per column)
hgb_cols = num_cols + low_card_cat_cols
X_hgb = X_tree[hgb_cols].copy()
X_test_hgb = X_test_tree[hgb_cols].copy()

# For LogisticRegression (impute NaNs with 0 for pdays_clean/pdays_prev_ratio + scale + OHE)
X_lr = X_raw.copy()
X_test_lr = X_test_raw.copy()
for c in ["pdays_clean", "pdays_prev_ratio"]:
    X_lr[c] = X_lr[c].fillna(0.0)
    X_test_lr[c] = X_test_lr[c].fillna(0.0)

# 3. 10-FOLD STRATIFIED CROSS-VALIDATION (5 DIVERSE MODELS / 4 FAMILIES)
N_FOLDS = 10
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

model_names = ["catboost", "lightgbm", "xgboost", "histgb", "logreg"]
oof = {name: np.zeros(len(X_raw)) for name in model_names}
preds = {name: np.zeros(len(X_test_raw)) for name in model_names}

print(f"\nStarting {N_FOLDS}-Fold Stratified CV across 5 models...")

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y), 1):
    y_tr, y_val = y[tr_idx], y[val_idx]

    # --- Model 1: CatBoost (Symmetric trees + Ordered Target Statistics) ---
    cb = CatBoostClassifier(
        iterations=2500,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=5.0,
        max_ctr_complexity=2,
        random_strength=1.0,
        subsample=0.8,
        bootstrap_type="Bernoulli",
        eval_metric="AUC",
        random_seed=42 + fold,
        cat_features=raw_cat_cols,
        thread_count=-1,
        verbose=0
    )
    cb.fit(
        X_cb.iloc[tr_idx], y_tr,
        eval_set=(X_cb.iloc[val_idx], y_val),
        early_stopping_rounds=100,
        use_best_model=True
    )
    oof["catboost"][val_idx] = cb.predict_proba(X_cb.iloc[val_idx])[:, 1]
    preds["catboost"] += cb.predict_proba(X_test_cb)[:, 1] / N_FOLDS

    # --- Model 2: LightGBM (Leaf-wise histogram trees) ---
    lm = lgb.LGBMClassifier(
        n_estimators=2500,
        learning_rate=0.025,
        num_leaves=31,
        max_depth=7,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        cat_smooth=25.0,
        n_jobs=-1,
        random_state=42 + fold,
        verbose=-1
    )
    lm.fit(
        X_tree.iloc[tr_idx], y_tr,
        eval_X=X_tree.iloc[val_idx],
        eval_y=y_val,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(80, verbose=False)]
    )
    oof["lightgbm"][val_idx] = lm.predict_proba(X_tree.iloc[val_idx])[:, 1]
    preds["lightgbm"] += lm.predict_proba(X_test_tree)[:, 1] / N_FOLDS

    # --- Model 3: XGBoost (Depth-wise histogram trees, excludes huge day_wave_id_cat) ---
    xm = xgb.XGBClassifier(
        n_estimators=2500,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=80,
        n_jobs=-1,
        random_state=42 + fold
    )
    xm.fit(
        X_hgb.iloc[tr_idx], y_tr,
        eval_set=[(X_hgb.iloc[val_idx], y_val)],
        verbose=False
    )
    oof["xgboost"][val_idx] = xm.predict_proba(X_hgb.iloc[val_idx])[:, 1]
    preds["xgboost"] += xm.predict_proba(X_test_hgb)[:, 1] / N_FOLDS

    # --- Model 4: Scikit-Learn HistGradientBoosting ---
    hm = HistGradientBoostingClassifier(
        max_iter=600,
        learning_rate=0.03,
        max_leaf_nodes=31,
        min_samples_leaf=35,
        l2_regularization=3.0,
        categorical_features="from_dtype",
        early_stopping=True,
        n_iter_no_change=40,
        random_state=42 + fold
    )
    hm.fit(X_hgb.iloc[tr_idx], y_tr)
    oof["histgb"][val_idx] = hm.predict_proba(X_hgb.iloc[val_idx])[:, 1]
    preds["histgb"] += hm.predict_proba(X_test_hgb)[:, 1] / N_FOLDS

    # --- Model 5: Regularized Linear Model ---
    lr_pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), raw_cat_cols)
    ])
    lr_pipe = make_pipeline(lr_pre, LogisticRegression(C=0.15, max_iter=1000))
    lr_pipe.fit(X_lr.iloc[tr_idx], y_tr)
    oof["logreg"][val_idx] = lr_pipe.predict_proba(X_lr.iloc[val_idx])[:, 1]
    preds["logreg"] += lr_pipe.predict_proba(X_test_lr)[:, 1] / N_FOLDS

    print(
        f"Fold {fold:2d}/{N_FOLDS} | "
        f"CB: {roc_auc_score(y_val, oof['catboost'][val_idx]):.4f} | "
        f"LGB: {roc_auc_score(y_val, oof['lightgbm'][val_idx]):.4f} | "
        f"XGB: {roc_auc_score(y_val, oof['xgboost'][val_idx]):.4f} | "
        f"HGB: {roc_auc_score(y_val, oof['histgb'][val_idx]):.4f} | "
        f"LR: {roc_auc_score(y_val, oof['logreg'][val_idx]):.4f}"
    )

# 4. EVALUATE INDIVIDUAL MODELS & OPTIMIZE LOG-LOSS ENSEMBLE WEIGHTS
def best_f1_threshold(y_true, probs):
    grid = np.linspace(0.10, 0.55, 91)
    scores = np.array([f1_score(y_true, (probs >= t).astype(int)) for t in grid])
    kernel = np.ones(7) / 7.0
    smooth = np.convolve(scores, kernel, mode="same")
    raw_idx = int(np.argmax(scores))
    smooth_idx = int(np.argmax(smooth))
    return grid[raw_idx], scores[raw_idx], grid[smooth_idx], scores[smooth_idx]

print("\n" + "=" * 86)
print("INDIVIDUAL MODEL 10-FOLD OOF RESULTS")
print("=" * 86)
for name in model_names:
    auc = roc_auc_score(y, oof[name])
    ll = log_loss(y, oof[name])
    rt, rf1, st, sf1 = best_f1_threshold(y, oof[name])
    print(f"{name:<10s} | OOF AUC: {auc:.4f} | LogLoss: {ll:.4f} | Peak F1: {rf1:.4f} (t={rt:.3f}) | Plateau F1: {sf1:.4f} (t={st:.3f})")

# Stack OOF matrix and learn non-negative simplex weights minimizing Log-Loss
P_oof = np.column_stack([oof[n] for n in model_names])
P_test = np.column_stack([preds[n] for n in model_names])

def blend_logloss(weights):
    w = weights / np.sum(weights)
    p = np.clip(P_oof @ w, 1e-15, 1 - 1e-15)
    return log_loss(y, p)

res = minimize(
    blend_logloss,
    x0=np.ones(len(model_names)) / len(model_names),
    bounds=[(0.0, 1.0)] * len(model_names),
    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
)
w_opt = res.x / np.sum(res.x)

oof_blend = P_oof @ w_opt
test_blend = P_test @ w_opt

oof_equal = P_oof.mean(axis=1)
print("\n" + "=" * 86)
print("ENSEMBLE COMPARISON & WEIGHTS (OPTIMIZED FOR CALIBRATED LOG-LOSS)")
print("=" * 86)
for name, w in zip(model_names, w_opt):
    print(f"  Weight {name:<10s}: {w:.3f}")

eq_rt, eq_rf1, eq_st, eq_sf1 = best_f1_threshold(y, oof_equal)
bl_rt, bl_rf1, bl_st, bl_sf1 = best_f1_threshold(y, oof_blend)

print(f"\nEqual Blend | OOF AUC: {roc_auc_score(y, oof_equal):.4f} | LogLoss: {log_loss(y, oof_equal):.4f} | Peak F1: {eq_rf1:.4f} (t={eq_rt:.3f}) | Plateau F1: {eq_sf1:.4f} (t={eq_st:.3f})")
print(f"Opt Blend   | OOF AUC: {roc_auc_score(y, oof_blend):.4f} | LogLoss: {log_loss(y, oof_blend):.4f} | Peak F1: {bl_rf1:.4f} (t={bl_rt:.3f}) | Plateau F1: {bl_sf1:.4f} (t={bl_st:.3f})")

# 5. NESTED (HONEST) F1 THRESHOLD CHECK & PLATEAU DIAGNOSTIC
nested_preds = np.zeros(len(y), dtype=int)
fold_thresholds = []
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y), 1):
    _, _, st_fold, _ = best_f1_threshold(y[tr_idx], oof_blend[tr_idx])
    fold_thresholds.append(st_fold)
    nested_preds[val_idx] = (oof_blend[val_idx] >= st_fold).astype(int)

nested_f1 = f1_score(y, nested_preds)
final_thresh = float(np.median(fold_thresholds))

print("\nThreshold Plateau Around Optimum:")
for t in [0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32]:
    p_t = (oof_blend >= t).astype(int)
    print(f"  t={t:.2f} -> F1: {f1_score(y, p_t):.4f} | Precision: {precision_score(y, p_t):.3f} | Recall: {recall_score(y, p_t):.3f} | Pos%: {p_t.mean()*100:.1f}%")

print(f"\nFold plateau thresholds: {[round(float(x), 3) for x in fold_thresholds]}")
print(f"Median robust threshold: {final_thresh:.3f}")
print(f"HONEST Nested 10-Fold OOF F1: {nested_f1:.4f} (zero threshold-overfitting bias!)")

# 6. EXPORT SUBMISSION_V2.CSV (KEEPS ORIGINAL submission.csv UNTOUCHED)
final_test_preds = (test_blend >= final_thresh).astype(int)
submission_v2 = pd.DataFrame({
    "id": test["id"],
    "y": final_test_preds
})
submission_v2.to_csv("submission_v2.csv", index=False)

assert list(submission_v2.columns) == list(sample_sub.columns)
assert len(submission_v2) == len(sample_sub)
assert (submission_v2["id"] == sample_sub["id"]).all()
assert not submission_v2.isnull().any().any()
assert set(submission_v2["y"].unique()).issubset({0, 1})

print(f"\nSaved submission_v2.csv! Shape: {submission_v2.shape}")
print(f"Predicted positives (1s): {submission_v2['y'].sum()} ({submission_v2['y'].mean()*100:.1f}%)")
print(f"Total runtime: {time.time() - t_start:.1f}s")
print(submission_v2.head(5))
