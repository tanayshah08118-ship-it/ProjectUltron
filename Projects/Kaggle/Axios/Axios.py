import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold

# 1.Loading datasets
train = pd.read_csv("train(1).csv")
test = pd.read_csv("test(1).csv")
sub = pd.read_csv("sample_submission.csv")
y = train["y"]

print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("\nFirst 3 rows of train:")
print(train.head(3))
print("\nTarget counts (0 vs 1):")
print(y.value_counts())

# 2.Feature Engineering 
full = pd.concat([
    train.drop(columns=["y"]).assign(is_tr=1, orig_idx=np.arange(len(train))),
    test.assign(is_tr=0, orig_idx=np.arange(len(test)))
], ignore_index=True)

full = full.sort_values("id").reset_index(drop=True)
month_map = {"jan":1,"feb":2,"mar":3,"apr":4,"may":5,"jun":6,"jul":7,"aug":8,"sep":9,"oct":10,"nov":11,"dec":12}
full["month_num"] = full["month"].map(month_map)
full["wave_id"] = (full["month_num"] != full["month_num"].shift(1)).astype(int).cumsum()
full["wave_size"] = full.groupby("wave_id")["id"].transform("count")
full["wave_pos_pct"] = full.groupby("wave_id").cumcount() / full["wave_size"]
full["day_wave_id"] = ((full["day"] != full["day"].shift(1)) | (full["wave_id"] != full["wave_id"].shift(1))).astype(int).cumsum()
full["day_wave_size"] = full.groupby("day_wave_id")["id"].transform("count")
full["year_idx"] = (full["month_num"] < full["month_num"].shift(1)).fillna(False).astype(int).cumsum()
full["was_contacted"] = (full["pdays"] != -1).astype(int)
full["total_loans"] = (full["housing"] == "yes").astype(int) + (full["loan"] == "yes").astype(int) + (full["default"] == "yes").astype(int)
full["poutcome_contact"] = full["poutcome"].astype(str) + "_" + full["contact"].astype(str)
full["housing_loan"] = full["housing"].astype(str) + "_" + full["loan"].astype(str)

for col in full.select_dtypes(exclude="number").columns:
    full[col] = full[col].astype("category")

X = full[full["is_tr"] == 1].sort_values("orig_idx").drop(columns=["is_tr", "orig_idx"]).reset_index(drop=True)
X_test = full[full["is_tr"] == 0].sort_values("orig_idx").drop(columns=["is_tr", "orig_idx"]).reset_index(drop=True)
print("\nEngineered X shape:", X.shape, "| X_test shape:", X_test.shape)

# 3. 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros(len(X))
test_probs = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    model = xgb.XGBClassifier(
        n_estimators=2000,
        learning_rate=0.025,
        max_depth=7,
        min_child_weight=15,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=60,
        random_state=42
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_probs[val_idx] = model.predict_proba(X_val)[:, 1]
    test_probs += model.predict_proba(X_test)[:, 1] / 5
    print(f"Fold {fold} | Best Tree: {model.best_iteration:3d} | AUC: {roc_auc_score(y_val, oof_probs[val_idx]):.4f}")

# 4. Optimization of F1 Threshold & Export Submission
best_thresh = 0.50
best_f1 = 0.0
for t in np.linspace(0.10, 0.60, 51):
    score = f1_score(y, (oof_probs >= t).astype(int))
    if score > best_f1:
        best_f1 = score
        best_thresh = t

print(f"\nOverall 5-Fold OOF AUC: {roc_auc_score(y, oof_probs):.4f}")
print(f"Default (0.50) OOF F1:  {f1_score(y, (oof_probs >= 0.50).astype(int)):.4f}")
print(f"Best ({best_thresh:.2f}) OOF F1:     {best_f1:.4f}")

test_preds = (test_probs >= best_thresh).astype(int)
submission = pd.DataFrame({
    "id": test["id"],
    "y": test_preds
})
submission.to_csv("submission.csv", index=False)
print("\nSaved submission.csv! Shape:", submission.shape)
print("Predicted positives (1s):", submission["y"].sum(), f"({submission['y'].mean()*100:.1f}%)")
print(submission.head(5))