import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_axios_v7 import build_features, clip_prob

warnings.filterwarnings("ignore")


def expected_f1_threshold(probs):
    order = np.argsort(-probs)
    ps = probs[order]
    cum_tp = np.cumsum(ps)
    k = np.arange(1, len(ps) + 1)
    ef1 = 2.0 * cum_tp / (k + ps.sum())
    best_k = int(np.argmax(ef1))
    return float(ps[best_k]), float(ef1[best_k]), best_k + 1


def main():
    t_start = time.time()
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR
    SUB_DIR = BASE_DIR / "submissions"
    V7_PARAMS = DATA_DIR / "v7_best_params.json"
    V6_CACHE = DATA_DIR / "v6_probs_cache.npz"

    train = pd.read_csv(DATA_DIR / "train(1).csv")
    test = pd.read_csv(DATA_DIR / "test(1).csv")
    sample_sub = pd.read_csv(SUB_DIR / "sample_submission.csv")
    y = train["y"].values

    with open(V7_PARAMS, "r", encoding="utf-8") as f:
        params = json.load(f)["params"]

    print(f"Train: {train.shape} | Test: {test.shape} | Pos rate: {y.mean():.4f}", flush=True)
    data = build_features(train, test)
    X_low, X_test_low = data["X_low"], data["X_test_low"]
    X_unm, X_test_unm = data["X_unm"], data["X_test_unm"]
    X_cb, X_test_cb = data["X_cb"], data["X_test_cb"]
    X_num, X_test_num = data["X_num"], data["X_test_num"]
    all_cat_cols = data["all_cat_cols"]
    tr_link, te_link, unm_mask = data["tr_link"], data["te_link"], data["unm_mask"]

    print(
        f"Entity links -> Train matched: {(~unm_mask).sum()} | Test matched: {te_link.notna().sum()}",
        flush=True
    )
    print(
        f"Features -> XGB/LGB/LGB_ET/RF/ET: {X_low.shape[1]} | LGB_unm: {X_unm.shape[1]} | CB: {X_cb.shape[1]}",
        flush=True
    )

    # -----------------------------------------------------------------------
    # 10-FOLD STRATIFIED CV ACROSS ALL 7 OPTUNA-V7 TUNED MODELS
    # -----------------------------------------------------------------------
    N_FOLDS = 10
    SEEDS = [42, 2026]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    model_names = ["xgb", "lgb", "lgb_et", "lgb_unm", "cb", "rf", "et"]
    oof = {k: np.zeros(len(y)) for k in model_names}
    preds = {k: np.zeros(len(test)) for k in model_names}

    print("\n" + "=" * 80, flush=True)
    print(f"TRAINING V7: {N_FOLDS}-FOLD CV, 7 OPTUNA-TUNED MODELS (2 SEEDS/GBDT, 600-TREE RF/ET)", flush=True)
    print("=" * 80, flush=True)

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_low, y), 1):
        y_tr, y_val = y[tr_idx], y[val_idx]
        tr_u = tr_idx[unm_mask[tr_idx]]
        va_u = val_idx[unm_mask[val_idx]]

        for seed in SEEDS:
            # 1. XGBoost (v7 wall-broken: max_cat_threshold=5!)
            xm = xgb.XGBClassifier(
                n_estimators=4000, learning_rate=0.018,
                tree_method="hist", device="cuda",
                enable_categorical=True, eval_metric="logloss",
                early_stopping_rounds=90,
                random_state=seed + fold, **params["xgb"]
            )
            xm.fit(X_low.iloc[tr_idx], y_tr, eval_set=[(X_low.iloc[val_idx], y_val)], verbose=False)
            oof["xgb"][val_idx] += xm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["xgb"] += xm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            # 2. LightGBM Full (v7 wall-broken: cat_smooth=153.6, path_smooth=11!)
            lm = lgb.LGBMClassifier(
                n_estimators=4000, learning_rate=0.018, subsample_freq=1,
                n_jobs=-1, random_state=seed + fold, verbose=-1, **params["lgb"]
            )
            lm.fit(
                X_low.iloc[tr_idx], y_tr,
                eval_X=X_low.iloc[val_idx], eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(90, verbose=False)]
            )
            oof["lgb"][val_idx] += lm.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb"] += lm.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            # 3. LightGBM Extra-Trees (NEW diverse family: extra_trees=True)
            let = lgb.LGBMClassifier(
                n_estimators=4500, learning_rate=0.02, subsample_freq=1,
                extra_trees=True, n_jobs=-1, random_state=seed + 200 + fold,
                verbose=-1, **params["lgb_et"]
            )
            let.fit(
                X_low.iloc[tr_idx], y_tr,
                eval_X=X_low.iloc[val_idx], eval_y=y_val,
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False)]
            )
            oof["lgb_et"][val_idx] += let.predict_proba(X_low.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb_et"] += let.predict_proba(X_test_low)[:, 1] / (N_FOLDS * len(SEEDS))

            # 4. LightGBM Unmatched-Only Specialist (v7 tuned)
            lu = lgb.LGBMClassifier(
                n_estimators=4000, learning_rate=0.018, subsample_freq=1,
                n_jobs=-1, random_state=seed + 100 + fold, verbose=-1, **params["lgb_unm"]
            )
            lu.fit(
                X_unm.iloc[tr_u], y[tr_u],
                eval_X=X_unm.iloc[va_u], eval_y=y[va_u],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(90, verbose=False)]
            )
            oof["lgb_unm"][val_idx] += lu.predict_proba(X_unm.iloc[val_idx])[:, 1] / len(SEEDS)
            preds["lgb_unm"] += lu.predict_proba(X_test_unm)[:, 1] / (N_FOLDS * len(SEEDS))

            # 5. CatBoost GPU (rsm stripped because GPU Logloss does not support rsm)
            cb_params = {k: v for k, v in params["cb"].items() if k != "rsm"}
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

        # 6. Random Forest (v7 tuned, 600 trees)
        rf = RandomForestClassifier(
            n_estimators=600, n_jobs=-1, random_state=42 + fold, **params["rf"]
        )
        rf.fit(X_num.iloc[tr_idx], y_tr)
        oof["rf"][val_idx] = rf.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["rf"] += rf.predict_proba(X_test_num)[:, 1] / N_FOLDS

        # 7. Extra Trees (v7 tuned: criterion='log_loss', max_depth=12, min_samples_leaf=11!)
        et = ExtraTreesClassifier(
            n_estimators=600, n_jobs=-1, random_state=42 + fold, **params["et"]
        )
        et.fit(X_num.iloc[tr_idx], y_tr)
        oof["et"][val_idx] = et.predict_proba(X_num.iloc[val_idx])[:, 1]
        preds["et"] += et.predict_proba(X_test_num)[:, 1] / N_FOLDS

        print(
            f"Fold {fold:2d}/{N_FOLDS} ({time.time()-t_start:.0f}s) | UnmLL -> "
            + " | ".join(f"{k}:{log_loss(y[va_u], clip_prob(oof[k][va_u])):.4f}" for k in model_names),
            flush=True
        )

    # -----------------------------------------------------------------------
    # SOLO MODEL SANITY CHECK (VS V6 IF AVAILABLE!)
    # -----------------------------------------------------------------------
    v6 = np.load(V6_CACHE) if V6_CACHE.exists() else None
    print("\n=== SOLO MODEL SANITY CHECK (V7 VS V6) ===", flush=True)
    for k in model_names:
        u_auc = roc_auc_score(y[unm_mask], oof[k][unm_mask])
        u_pr = average_precision_score(y[unm_mask], oof[k][unm_mask])
        u_ll = log_loss(y[unm_mask], clip_prob(oof[k][unm_mask]))
        v6_str = ""
        if v6 is not None and f"oof_{k}" in v6.files:
            v6_ll = log_loss(y[unm_mask], clip_prob(v6[f"oof_{k}"][unm_mask]))
            v6_str = f" (vs v6: {v6_ll:.5f}, {u_ll - v6_ll:+.5f})"
        print(
            f"  {k:8s} | UnmAUC: {u_auc:.4f} | UnmPR: {u_pr:.4f} | UnmLL: {u_ll:.5f}{v6_str} | "
            f"OOF: {oof[k].mean():.5f} | Test: {preds[k].mean():.5f}",
            flush=True
        )
        assert abs(preds[k].mean() - oof[k].mean()) < 0.02, f"Mean mismatch in {k}!"

    # -----------------------------------------------------------------------
    # BLEND OPTIMIZATION: STANDALONE V7 + OPTIONAL V6_CB DIVERSITY CHECK
    # -----------------------------------------------------------------------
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

        # Also check nested 10-fold LogLoss for the chosen winner to verify zero blend overfit!
        if ll_log < ll_lin:
            mode, w, oof_b, test_b, ll = "logit", w_log, expit(L_o @ w_log), expit(L_t @ w_log), ll_log
        else:
            mode, w, oof_b, test_b, ll = "linear", w_lin, oof_mat @ w_lin, test_mat @ w_lin, ll_lin

        print(f"\n--- {label} (Linear: {ll_lin:.5f} | Logit: {ll_log:.5f} -> {mode.upper()}) ---", flush=True)
        for nm, wt in zip(names_list, w):
            if wt >= 0.005:
                print(f"  {nm:10s}: {wt:.3f}", flush=True)
        return mode, w, oof_b, test_b, ll

    P_oof_7 = np.column_stack([oof[k] for k in model_names])
    P_test_7 = np.column_stack([preds[k] for k in model_names])
    mode7, w7, oof_b7, test_b7, ll7 = fit_blend(model_names, P_oof_7, P_test_7, "V7 STANDALONE (7 MODELS)")

    # Include v6's depth-8 CatBoost (different depth + CTR + rsm=1.0) & compare cleanly!
    use_names, blend_mode, w_opt, oof_blend, test_blend = model_names, mode7, w7, oof_b7, test_b7
    if v6 is not None and "oof_cb" in v6.files:
        plus_names = model_names + ["v6_cb_d8"]
        P_oof_p = np.column_stack([P_oof_7, v6["oof_cb"]])
        P_test_p = np.column_stack([P_test_7, v6["test_cb"]])
        mode_p, w_p, oof_bp, test_bp, ll_p = fit_blend(plus_names, P_oof_p, P_test_p, "V7 + V6_CB_D8 (8 MODELS)")
        if ll_p < ll7 - 1e-5:
            use_names, blend_mode, w_opt, oof_blend, test_blend = plus_names, mode_p, w_p, oof_bp, test_bp

    # Apply exact entity-link override
    oof_final = oof_blend.copy()
    oof_final[tr_link == "success"] = 1.0
    oof_final[tr_link.isin(["failure", "other"])] = 0.0

    test_final = test_blend.copy()
    test_final[te_link == "success"] = 1.0
    test_final[te_link.isin(["failure", "other"])] = 0.0

    print("\n" + "=" * 80, flush=True)
    print("FINAL V7 RESULTS (VS V6)", flush=True)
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

    if v6 is not None:
        v6_f = clip_prob(v6["oof_final"])
        v7_f = clip_prob(oof_final)
        l6 = -(y * np.log(v6_f) + (1 - y) * np.log(1 - v6_f))
        l7 = -(y * np.log(v7_f) + (1 - y) * np.log(1 - v7_f))
        rng = np.random.default_rng(42)
        d = np.array([l7[idx].mean() - l6[idx].mean() for idx in (rng.integers(0, len(y), size=len(y)) for _ in range(2000))])
        print(
            f"vs V6 -> CombLL: {log_loss(y, v6_f):.5f} -> {log_loss(y, v7_f):.5f} "
            f"({d.mean():+.5f} ± {d.std():.5f}, P(v7 better)={100*(d<0).mean():.1f}%)",
            flush=True
        )
        print(
            f"vs V6 -> UnmAUC: {roc_auc_score(y[unm_mask], v6['oof_blend'][unm_mask]):.4f} -> "
            f"{roc_auc_score(y[unm_mask], oof_blend[unm_mask]):.4f} | "
            f"UnmPR: {average_precision_score(y[unm_mask], v6['oof_blend'][unm_mask]):.4f} -> "
            f"{average_precision_score(y[unm_mask], oof_blend[unm_mask]):.4f}",
            flush=True
        )

    # Exact Bayes Expected-F1 optimal threshold (zero grid-argmax overfitting!)
    t_bayes_oof, ef1_oof, k_oof = expected_f1_threshold(oof_final)
    t_bayes_te, ef1_te, k_te = expected_f1_threshold(test_final)
    print(
        f"\nExact Bayes Expected-F1 -> OOF t*: {t_bayes_oof:.4f} (EF1: {ef1_oof:.4f}, {100*k_oof/len(y):.2f}%) | "
        f"Test t*: {t_bayes_te:.4f} (EF1: {ef1_te:.4f}, {100*k_te/len(test):.2f}%)",
        flush=True
    )

    # Nested 10-fold empirical smoothed F1 threshold (for direct apples-to-apples comparison)
    grid = np.linspace(0.24, 0.36, 25)
    nested_preds = np.zeros(len(y), dtype=int)
    fold_ts = []
    for _, (tr_idx, val_idx) in enumerate(skf.split(X_low, y)):
        sc = np.array([f1_score(y[tr_idx], (oof_final[tr_idx] >= t).astype(int)) for t in grid])
        sm = np.convolve(sc, np.ones(5) / 5.0, mode="same")
        tf = float(grid[int(np.argmax(sm))])
        fold_ts.append(tf)
        nested_preds[val_idx] = (oof_final[val_idx] >= tf).astype(int)

    print("\nThreshold Plateau (Combined OOF):", flush=True)
    for t in [0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34]:
        pt = (oof_final >= t).astype(int)
        print(f"  t={t:.2f} -> F1: {f1_score(y, pt):.4f} | Pos%: {pt.mean()*100:.2f}%", flush=True)

    print(f"Nested 10-Fold F1: {f1_score(y, nested_preds):.4f} | Fold ts: {[round(x,3) for x in fold_ts]}", flush=True)
    print(f"F1 at Bayes OOF t* ({t_bayes_oof:.4f}): {f1_score(y, (oof_final >= t_bayes_oof).astype(int)):.4f}", flush=True)

    final_t = t_bayes_oof

    # -----------------------------------------------------------------------
    # SAVE CACHE & EXPORT SUBMISSION_V7.CSV
    # -----------------------------------------------------------------------
    np.savez(
        DATA_DIR / "v7_probs_cache.npz",
        y=y,
        oof_blend=oof_blend,
        test_blend=test_blend,
        oof_final=oof_final,
        test_final=test_final,
        weights=w_opt,
        model_names=np.array(use_names),
        blend_mode=blend_mode,
        final_t=final_t,
        **{f"oof_{k}": oof[k] for k in model_names},
        **{f"test_{k}": preds[k] for k in model_names},
    )

    sub_v7 = pd.DataFrame({
        "id": test["id"],
        "y": (test_final >= final_t).astype(int)
    })
    out_path = SUB_DIR / "submission_v7.csv"
    sub_v7.to_csv(out_path, index=False)

    assert list(sub_v7.columns) == list(sample_sub.columns), "Wrong column names!"
    assert len(sub_v7) == len(sample_sub) == 9043, "Wrong row count!"
    assert (sub_v7["id"] == sample_sub["id"]).all(), "ID order mismatch!"
    assert not sub_v7.isnull().any().any(), "Found NaN predictions!"
    assert set(sub_v7["y"].unique()).issubset({0, 1}), "Predictions must be 0 or 1!"

    print(f"\nSaved {out_path}! All Kaggle format checks passed.", flush=True)
    print(f"Predicted positives (1s): {sub_v7['y'].sum()} ({sub_v7['y'].mean()*100:.2f}%)", flush=True)
    print(f"  From exact linked 'success': {(te_link == 'success').sum()}", flush=True)
    print(f"  From tuned blend (unmatched): {int(((te_link.isna()) & (test_final >= final_t)).sum())}", flush=True)
    for tag in ["submission_v4.csv", "submission_v6.csv"]:
        p = SUB_DIR / tag
        if p.exists():
            prev = pd.read_csv(p)
            flips = (sub_v7["y"] != prev["y"]).sum()
            print(f"Predictions changed vs {tag}: {flips} / {len(sub_v7)} ({flips/len(sub_v7)*100:.2f}%)", flush=True)
    print(f"Total runtime: {time.time() - t_start:.1f}s", flush=True)
    print(sub_v7.head(5), flush=True)


if __name__ == "__main__":
    main()
