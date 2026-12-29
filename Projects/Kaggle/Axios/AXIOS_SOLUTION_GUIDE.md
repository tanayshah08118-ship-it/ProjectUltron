# Axios Kaggle Competition: Complete Solution & Model Guide

> **Competition:** `ml-competition1-axios-26-27` (Bank Term-Deposit Subscription, Binary Classification)  
> **Metric:** **F1-Score** on binary predictions (`0` / `1`)  
> **Final Result:** **1st Place — Public LB `0.60336`** (`+0.08706` over initial `0.51630` baseline)

---

## 1. Version Evolution Map (`v1` → `v4`)

```mermaid
flowchart LR
    V1["v1: Axios.py<br>5-Fold XGBoost (27 feat)<br>AUC 0.8201 | LB 0.51630"] --> V2["v2: improve_axios.py<br>10-Fold 5-Model Blend (47 feat)<br>AUC 0.8232 | LB 0.51321"]
    V2 --> V3["v3: improve_axios_v3.py<br>5-Fold LogLoss Trio (5.5x faster)<br>AUC 0.8213 | Calibrated LGB"]
    V3 --> V4["v4: improve_axios_v4.py<br>Dates + Graph + Trio + Entity Link<br>AUC 0.8735 | F1 0.6230 | LB 0.60336 (1st!)"]
```

### Side-by-Side Benchmark Table

| Version | Script | Models & Folds | Features | Runtime | OOF AUC | LogLoss | OOF F1 | Positives (%) | Public LB |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1`** | [`Models/Axios.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/Axios.py) | 5-Fold `XGBClassifier` | `27` | ~15s | `0.8201` | — | `0.5268` (`t=0.280`) | `1,192 (13.2%)` | `0.51630` |
| **`v2`** | [`Models/improve_axios.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios.py) | 10-Fold 5-Model Blend | `47` | `817.4s` | `0.8232` | `0.2694` | `0.5250` nested (`t=0.230`) | `1,340 (14.8%)` | `0.51321` |
| **`v3`** | [`Models/improve_axios_v3.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios_v3.py) | 5-Fold Calibrated Trio | `46` / `47` | `147.5s` | `0.8213` | `0.2700` | `0.5255` (`t*=0.263`) | `1,253 (13.9%)` | — |
| **`v4`** | [`Models/improve_axios_v4.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios_v4.py) | **5-Fold Trio + Entity Link** | **`51` / `52`** | **`155.7s`** | **`0.8735`** | **`0.2145`** | **`0.6230` nested** *(peak `0.6239`)* | **`1,015 (11.2%)`** | **`0.60336`** |

---

## 2. Dataset Audit & Key Discoveries

- **Train:** [`train(1).csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/train(1).csv) — `36,168` rows × `17` columns (`id`, 15 features, `y`), zero missing `NaN`s
- **Test:** [`test(1).csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/test(1).csv) — `9,043` rows × `16` columns, zero missing `NaN`s
- **Class Imbalance:** `0`: `31,937` (`88.3%`), `1`: `4,231` (`11.7%`) → ratio **`7.55 : 1`**
- **Distribution Check:** Adversarial Validation AUC (`train` vs `test`) = **`0.4931`** (`0.50` = identical random split)
- **Key Hidden Signals Found:**
  1. **Contiguous Chronological `id` (`0..45210`):** `id` tracks campaign order across `2008-05-05` (Mon) to `2010-11-17` (Wed), with `0` invalid dates. Conversion climbed across years: **`2008 = 5.0%`**, **`2009 = 17.2%`**, **`2010 = 51.5%`**.
  2. **30 Month Waves & 561 Campaign Days:** `wave_id` and `day_wave_id` capture sudden daily shifts (e.g., May Year 1 cold calls `3.3%` vs May Year 3 follow-ups `57.3%`). Solo `day_wave_id` target encoding alone reached **`0.7961` AUC / `0.5136` F1**.
  3. **Sentinel Value (`pdays == -1`):** `81.7%` of training rows (`29,558`) have `pdays = -1` meaning *"never contacted previously"*, not `-1` days.
  4. **Exact Client Entity Linkage (`date - pdays == prev_date`):** Matched repeated clients across provided feature columns only (zero external data, zero test labels).

---

## 3. All 5 Models Explained (What, How, Why)

All four tree models are **Gradient Boosted Decision Trees (GBDTs)**. Instead of training one giant tree (which overfits), they start from a constant log-odds baseline (`11.7%`) and **add hundreds of shallow trees sequentially**, each correcting the **residual mistakes** of all previous trees:

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

### 1. `XGBClassifier` (XGBoost) — *Used in `v1`, `v2`, `v3`, `v4`*
- **How it grows trees:** **Depth-wise** (expands every node level-by-level up to `max_depth`). Uses **second-order Taylor math** (gradient $g_i = p_i - y_i$ and Hessian $h_i = p_i(1 - p_i)$) to compute regularized leaf weights: $-\frac{\sum g_i}{\sum h_i + \lambda}$.
- **Why we used it:** Best single-model accuracy and rock-solid regularization (`min_child_weight=15`, `reg_alpha=1.0`, `reg_lambda=5.0`, `subsample=0.8`, `colsample_bytree=0.6`). Earned the **highest ensemble weight in every run**: `45.6%` (`v2`), `55.4%` (`v3`), **`54.6%` (`v4`)**.

### 2. `LGBMClassifier` (LightGBM) — *Used in `v2`, `v3`, `v4`*
- **How it grows trees:** **Leaf-wise** — always splits whichever single leaf cuts loss the most (capped by `num_leaves=31` and `max_depth=7`). Uses `cat_smooth` to shrink noisy small categories.
- **Why we used it:** Faster and captures asymmetric patterns differently than XGBoost, providing strong ensemble diversity.
- **Bug caught & fixed:** In `v2`, early stopping on `eval_metric="auc"` with the `561`-level `day_wave_id_cat` caused inconsistent probability scales across folds (`0.8097` pooled OOF AUC vs `~0.818` per-fold avg → only `0.6%` weight). Switching to `eval_metric="binary_logloss"` and excluding `day_wave_id_cat` in `v3`/`v4` raised LightGBM to **`0.8194` → `0.8233` AUC** (**`31.3%` weight in `v4`**).

### 3. `CatBoostClassifier` (CatBoost) — *Used in `v2`, `v3`, `v4`*
- **How it grows trees:** **Symmetric (oblivious) trees** — every node at depth $d$ evaluates the **exact same split condition**, forming a balanced lookup table that acts as strong built-in regularization.
- **Special superpower:** **Ordered Target Statistics** — safely converts high-cardinality categorical columns (like **`day_wave_id_cat`**, all `561` campaign days) into numeric target-rate signals inside training without leaking the current row's label.
- **Why we used it:** Ideal for `day_wave_id_cat` and produces errors distinct from XGBoost/LightGBM (`40.3%` in `v2`, `22.5%` in `v3`, **`14.1%` in `v4`**). Setting `max_ctr_complexity=1` in `v3`/`v4` made it ~`5×` faster.

### 4. `HistGradientBoostingClassifier` (Scikit-Learn) — *Used in `v2` only*
- **How it works:** Scikit-Learn's LightGBM-style histogram GBDT (`max_leaf_nodes=31`, `min_samples_leaf=35`, `l2_regularization=3.0`). Requires `≤ 255` categories per column, so `day_wave_id_cat` (`561`) was excluded.
- **Why dropped after `v2`:** Earned `13.6%` weight in `v2`, but once LightGBM was properly calibrated on Log-Loss, keeping the leaner 3-engine GBDT trio was faster and better calibrated.

### 5. `LogisticRegression` (Scikit-Learn) — *Used in `v2` only*
- **How it works:** Linear classifier ($P = \sigma(w^T x + b)$) wrapped in a `ColumnTransformer` (`StandardScaler` on numeric features + `OneHotEncoder` on all 15 categoricals including all 561 campaign days).
- **Why dropped after `v2`:** Scored `0.8133` AUC solo, but received **`0.000` weight** from the Log-Loss blend optimizer because the tree ensemble dominated across all regions.

---

## 4. Key Engineering Concepts & Hyperparameters

| Concept / Parameter | What It Does | Why It Matters |
| :--- | :--- | :--- |
| **`StratifiedKFold`** | Splits data into $K$ folds preserving the `11.7%` positive ratio | Produces honest **Out-Of-Fold (`oof`)** predictions across all `36,168` rows instead of relying on one lucky split. |
| **Early Stopping** | Halts tree growth after `60–100` rounds with no validation gain | Automatically selects optimal tree count per fold and prevents overfitting. |
| **`eval_metric="logloss"`** | Early-stops on calibrated probability error instead of rank (`auc`) | Keeps probabilities across every fold and model family on the **same calibrated scale** before blending. |
| **`subsample=0.8` / `colsample_bytree=0.6`** | Random row and feature subsampling per tree | Prevents every tree from overfitting the same dominant column (`id` / `wave_id`). |
| **`reg_alpha` (L1) / `reg_lambda` (L2)** | Shrinks leaf weights via Lasso/Ridge penalties | Smooths noisy leaves on `36k` rows. |
| **`min_child_weight` / `min_child_samples`** | Minimum samples/Hessian weight inside any leaf | Blocks tiny leaves from memorizing outliers. |
| **2-Seed Bagging (`[42, 2026]`)** | Trains XGB/LGB twice per fold with different seeds and averages | Reduces random variance in `v3`/`v4`. |
| **`scipy.optimize.minimize`** | Learns non-negative simplex weights ($\sum w_i = 1$) minimizing Log-Loss | Produces cleaner, better-calibrated blends than tuning weights on noisy F1. |
| **Threshold Tuning & Plateau Smoothing** | Sweeps cutoffs `t` and smooths F1 with `np.convolve` | At `11.7%` positives, default `t=0.50` misses most subscribers (`F1=0.39`). Smoothing picks the stable plateau center rather than a spike. |
| **Nested F1 Validation** | Picks threshold on $K-1$ folds, evaluates on held-out fold | Measures honest F1 with **zero threshold-overfitting bias**. |
| **Bayes-Optimal F1 Theorem** | $t^* = F_1^* / 2$ for calibrated probabilities | As `F1*` climbed from `0.525` → `0.623`, optimal `t` naturally shifted upward (`~0.26` → `~0.28–0.31`). |
| **Probability Cache (`.npz`)** | Saves `oof` and `test` float arrays via `np.savez` | Re-optimizing weights or thresholds takes `0.1s` instead of re-training. |
| **Submission `assert` Checks** | Checks columns, `9,043` rows, ID order, no NaNs, `{0, 1}` ints | Prevents broken or silently mis-scored Kaggle uploads. |

---

## 5. How Exact Entity Linkage Works (`v4`)

```mermaid
flowchart TD
    A["Combine train + test features ONLY<br>(no y labels touched!)"] --> B["Sort by id (0..45210)<br>Reconstruct exact date: 2008-05-05 to 2010-11-17"]
    B --> C["For future rows with pdays > 0:<br>prev_date = date - pdays"]
    C --> D["Match earlier row date == future row prev_date<br>on (job, marital, education, default, balance, housing, loan)<br>+ age_diff in [yr_diff-1, yr_diff+1] + fut_previous >= previous"]
    D --> E{"Outcome Check on Train (5,183 matches)"}
    E -->|"fut_poutcome = 'success'"| S["1,218 / 1,218 = 100.00% y=1<br>(292 test rows -> p=1.0)"]
    E -->|"fut_poutcome = 'failure'"| F["3,959 / 3,959 = 100.00% y=0<br>(954 test rows -> p=0.0)"]
    E -->|"fut_poutcome = 'other'"| O["6 / 6 = 100.00% y=0"]
    D --> U["Unmatched rows (7,797 test rows)<br>Predicted by calibrated XGB+LGB+CB trio<br>(723 positives >= t=0.280)"]
```

- **Important:** Zero external datasets and zero test `y` labels were used — only the provided feature columns (`age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `month`, `day`, `pdays`, `previous`, `poutcome`).
- **Pure ML Improvement Even *Before* Override:** Adding `date`, `dow`, `days_since_start`, `has_fut_strict`, and `has_any_future_profile` pushed the trio itself from `0.8213` → **`0.8249` AUC** and LogLoss from `0.2700` → **`0.2666`**.
- **Combined Final Impact:** `0.8249` → **`0.8735` OOF AUC**, `0.2666` → **`0.2145` LogLoss**, **`0.6230` nested F1**, and **`0.60336` Public LB (1st place)**.

---

## 6. Script-by-Script Summary

### [`Models/Axios.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/Axios.py) (`v1` → [`submission.csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/submissions/submission.csv), LB `0.51630`)
- 5-Fold `StratifiedKFold` + single `XGBClassifier` (`max_depth=7`, `lr=0.025`, `eval_metric="auc"`).
- 27 features: 16 raw + 11 engineered (`month_num`, `wave_id`, `wave_size`, `wave_pos_pct`, `day_wave_id`, `day_wave_size`, `year_idx`, `was_contacted`, `total_loans`, `poutcome_contact`, `housing_loan`).
- Global threshold sweep → `t = 0.280` (`1,192` positives, `13.2%`).
- *(Note: After moving into `Models/`, its relative CSV paths expect the root `Axios/` folder; `v4` fixes this using `Path(__file__).resolve().parent.parent`.)*

### [`Models/improve_axios.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios.py) (`v2` → [`submission_v2.csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/submissions/submission_v2.csv), LB `0.51321`)
- 10-Fold CV across 5 models (`CatBoost`, `LightGBM`, `XGBoost`, `HistGradientBoosting`, `LogisticRegression`).
- 47 features: added cyclical `month_sin/cos`, `day_pos_pct`, `prev/next_day_wave_size`, target-free day composition (`dw_pct_cellular`, `dw_pct_pout_succ`, `dw_pct_housing`, `dw_age_mean`, `dw_balance_median`, `dw_campaign_mean`), `pdays_clean`, `balance_log`, `negative_balance`, `contact_ratio`, `pdays_prev_ratio`, `job_education`, `month_poutcome`, `wave_id_cat`, `day_wave_id_cat`.
- Learned Log-Loss weights: `XGB 45.6%`, `CB 40.3%`, `HGB 13.6%`, `LGB 0.6%`, `LR 0.0%`.
- Smoothed nested threshold: `t = 0.230` (`1,340` positives, `14.8%`). Public LB `0.51321` sat within `0.003` of `v1` (well inside `±0.0165` 50%-LB split noise).

### [`Models/improve_axios_v3.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios_v3.py) (`v3` → [`submission_v3.csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/submissions/submission_v3.csv), Cache: [`v3_probs_cache.npz`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/v3_probs_cache.npz))
- Leaner, `5.5×` faster (`147.5s`) 5-Fold trio (`XGBoost`, `LightGBM`, `CatBoost`).
- Fixed LightGBM calibration (`binary_logloss` early stopping + dropped `day_wave_id_cat`) → jumped **`0.8097` → `0.8194` AUC**.
- Added 2-seed bagging on XGB/LGB, set CatBoost `max_ctr_complexity=1`, tightened SLSQP `ftol=1e-12` (`XGB 55.4%`, `CB 22.5%`, `LGB 22.0%`), saved probability cache, and used Bayes-optimal `t* = 0.263` (`1,253` positives, `13.9%`).

### [`Models/improve_axios_v4.py`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/Models/improve_axios_v4.py) (`v4` → [`submission_v4.csv`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/submissions/submission_v4.csv), Cache: [`v4_probs_cache.npz`](file:///c:/ProjectUltron/Projects/Kaggle/Axios/v4_probs_cache.npz), **LB `0.60336` — 1st Place**)
- Reconstructed exact `2008–2010` calendar dates (`dow`, `days_since_start`, `prev_date`), added graph flags (`has_fut_strict`, `has_any_future_profile`), bringing features to `51` (XGB/LGB) / `52` (CB).
- Trained 5-Fold Log-Loss-calibrated trio (`XGB 54.6%`, `LGB 31.3%`, `CB 14.1%`) → `0.8249` AUC before override.
- Applied exact `date - pdays == prev_date` client linkage (`1,246` test rows resolved at `100.00%` train accuracy) and nested smoothed threshold (`t = 0.280`, fold consensus `[0.28, 0.295, 0.28, 0.28, 0.285]`).
- Exported `1,015` positives (`292` exact linked `'success'` + `723` ML predictions on unmatched rows).
- *(Minor cleanup note: line 101 has an unused `non_exact_fut_ids = set()` variable — harmless.)*

---

## 7. Quick Pitch (If Asked How You Won)

> *"We reconstructed the bank's 2008–2010 campaign timeline from the provided `id`/`month`/`day` fields, linked repeated clients across calls using `date - pdays == prev_date` to resolve `1,246` test rows from future `poutcome` records (`100%` exact on train), and trained a Log-Loss-calibrated `XGBoost + LightGBM + CatBoost` ensemble with nested F1 threshold tuning on the remaining rows."*
