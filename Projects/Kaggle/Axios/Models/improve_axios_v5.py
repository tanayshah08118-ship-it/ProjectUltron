import time 
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier ,ExtraTreesClassifier
from sklearn.metrics import f1_score,roc_auc_score,log_loss
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
t_start=time.time()

# Dynamic Path
BASE_DIR=Path(__file__).resolve().parent.parent
DATA_DIR=BASE_DIR
SUB_DIR=BASE_DIR/"submissions"

# 1.Loading the data
train=pd.read_csv(DATA_DIR/"train(1).csv")
test=pd.read_csv(DATA_DIR/"test(1).csv")
sample_sub=pd.read_csv(SUB_DIR/"sample_submission.csv")
y=train["y"].values

# Loading pre-saved cache data from v4
v4_cache=np.load(DATA_DIR/"v4_probs_cache.npz")
assert np.array_equal(y,v4_cache["y"]),"Target alingment mismatch!"
oof_v4_base=v4_cache["oof_base"]
test_v4_base=v4_cache["test_base"]
print(f"Train shape: {train.shape} | Test shape: {test.shape} | Pos rate: {y.mean():.4f}")
print(f"Loaded v4 Trio Cache -> Base OOF AUC: {roc_auc_score(y, oof_v4_base):.4f}")
print(f"Missing values -> Train: {train.isnull().sum().sum()} | Test: {test.isnull().sum().sum()}")

# 2 Feature Engineering
# 2a. Combining train and test inputs only
full=pd.concat([
    train.drop(columns=["y"]).assign(is_tr=1, orig_idx=np.arange(len(train))),
    test.assign(is_tr=0, orig_idx=np.arange(len(test)))
], ignore_index=True).sort_values("id").reset_index(drop=True)

# Reconstruct chronological campaign waves and historical dates
month_map={
    "jan":1,"feb":2,"mar":3,"apr":4,"may":5,"jun":6,"jul":7,"aug":8,"sep":9,"oct":10,"nov":11,"dec":12
}
full["month_num"]=full["month"].map(month_map)
full["month_sin"]=np.sin(2*np.pi*full["month_num"]/12)
full["month_cos"]=np.cos(2*np.pi*full["month_num"]/12)

full["wave_id"]=(full["month_num"]!=full["month_num"].shift(1)).astype(int).cumsum()
full["wave_size"]=(full.groupby("wave_id")["id"].transform("count"))
full["wave_pos_pct"]=full.groupby("wave_id").cumcount()/full["wave_size"]

day_change=(full["day"]!=full["day"].shift(1))|(full["wave_id"]!=full["wave_id"].shift(1))
full["day_wave_id"]=day_change.astype(int).cumsum()
full["day_wave_size"]=full.groupby("day_wave_id")["id"].transform("count")
full["day_pos_pct"]=full.groupby("day_wave_id").cumcount()/full["day_wave_size"]

full["year_idx"]=(full["month_num"]<full["month_num"].shift(1)).fillna(False).astype(int).cumsum()
full["year"]=2008+full["year_idx"]
full["date"]=pd.to_datetime(full[["year","month_num","day"]].rename(columns={"month_num":"month"}))
full["dow"]=full["date"].dt.day_of_week
full["days_since_start"]=(full["date"]-full["date"].min()).dt.days
full["prev_date"]=full["date"]-pd.to_timedelta(full["pdays"].where(full["pdays"]>0),unit="D")

# 2b. Exact client entity linkage(match earlier 'date'==later'prev_date')
base_key=["job","marital","education","default","balance","housing","loan"]
fut=full[full["pdays"]>0][base_key+["id","age","year","date","prev_date","poutcome","previous"]].rename(
    columns={
        "id":"fut_id","age":"fut_age","year":"fut_year","date":"fut_date","prev_date":"date","poutcome":"fut_poutcome","previous":"fut_previous"
    }
)
m=full[["id","age","year","date","previous"]+base_key].merge(fut,on=base_key+["date"],how="inner")
m["age_diff"]=m["fut_age"]-m["age"]
m["yr_diff"]=m["fut_year"]-m["year"]
m=m[
    (m["id"]!=m["fut_id"])
    &(m["age_diff"]>=m["yr_diff"]-1)
    &(m["age_diff"]<=m["yr_diff"]+1)
    &(m["age_diff"]>=0)
    &(m["fut_previous"]>=m["previous"])
].copy()

prio={"success":0,"failure":0,"other":1,"unknown":2}
m["prio"]=m["fut_poutcome"].map(prio)
m["age_err"]=(m["age_diff"]-m["yr_diff"]).abs()
link_map=m.sort_values(["id","prio","age_err","fut_date"]).drop_duplicates("id").set_index("id")["fut_poutcome"].to_dict()

tr_link=train["id"].map(link_map)
te_link=test["id"].map(link_map)
unm_mask=tr_link.isna().values
print(f"\nEntity links -> Train matched: {(~unm_mask).sum()} | Test matched: {te_link.notna().sum()}")

# 2c. Target-free graph flages , day audiance composition and customer ratios
full["has_fut_strict"]=full["id"].isin(link_map).astype(int)
all_c=full[["id","age","year","date"]+base_key]
mc=all_c.merge(all_c.rename(columns={"id":"fid","age":"fage","year":"fyear","date":"fdate"}),on=base_key,how="inner")
mc=mc[
    (mc["id"]!=mc["fid"])
    &(mc["fdate"]>=mc["date"])
    &(mc["fage"]-mc["age"]>=mc["fyear"]-mc["year"]-1)
    &(mc["fage"]-mc["age"]<=mc["fyear"]-mc["year"])
]
full["has_any_future_profile"]=full["id"].isin(set(mc["id"])).astype(int)
dw_sizes=full.groupby("day_wave_id")["id"].count()
full["prev_day_wave_size"]=(full["day_wave_id"]-1).map(dw_sizes).fillna(full["day_wave_size"])
full["next_day_wave_size"]=(full["day_wave_id"]+1).map(dw_sizes).fillna(full["day_wave_size"])

full["dw_pct_cellular"]=(full["contact"]=="cellular").groupby(full["day_wave_id"]).transform("mean")
full["dw_pct_pout_succ"]=(full["poutcome"]=="success").groupby(full["day_wave_id"]).transform("mean")
full["dw_pct_housing"]=(full["housing"]=="yes").groupby(full["day_wave_id"]).transform("mean")
full["dw_age_mean"]=full.groupby("day_wave_id")["age"].transform("mean")
full["dw_balance_median"]=full.groupby("day_wave_id")["balance"].transform("median")
full["dw_campaign_mean"]=full.groupby("day_wave_id")["campaign"].transform("mean")

full["was_contacted"]=(full["pdays"]!=-1).astype(int)
full["pdays_clean"]=full["pdays"].replace(-1,np.nan)
full["balance_log"]=np.sign(full["balance"])*np.log1p(np.abs(full["balance"]))
full["negative_balance"]=(full["balance"]<0).astype(int)
full["total_loans"]=(
    (full["housing"]=="yes").astype(int)
    +(full["loan"]=="yes").astype(int)
    +(full["default"]=="yes").astype(int)
)
full["contact_ratio"]=full["campaign"]/(full["previous"]+1)
full["pdays_prev_ratio"]=full["pdays_clean"]/(full["previous"]+1)

full["poutcome_contact"]=full["poutcome"].astype(str)+"_"+full["contact"].astype(str)
full["housing_loan"]=full["housing"].astype(str)+"_"+full["loan"].astype(str)
full["job_education"]=full["job"].astype(str)+"_"+full["education"].astype(str)
full["month_poutcome"]=full["month"].astype(str)+"_"+full["poutcome"].astype(str)

# 2d. Prepare numeric-only matrix from Randomforest and Extratrees
drop_cols=["is_tr","orig_idx","date","prev_date"]
feat_cols=[c for c in full.columns if c not in drop_cols]

for c in full[feat_cols].select_dtypes(exclude="number").columns:
        full[c]=full[c].astype("category").cat.codes

full["pdays_clean"]=full["pdays_clean"].fillna(-1)
full["pdays_prev_ratio"]=full["pdays_prev_ratio"].fillna(-1)

X_rf=full[full["is_tr"]==1].sort_values("orig_idx")[feat_cols].reset_index(drop=True)
X_test_rf=full[full["is_tr"]==0].sort_values("orig_idx")[feat_cols].reset_index(drop=True)

print(f"RF/ET feature matrix -> X_rf: {X_rf.shape} | X_test_rf: {X_test_rf.shape}")

# 3. 5-fold Stratified CV
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
oof_rf=np.zeros(len(X_rf))
oof_et=np.zeros(len(X_rf))
test_rf=np.zeros(len(X_test_rf))
test_et=np.zeros(len(X_test_rf))
print("\nTraining 5-Fold RandomForest & ExtraTrees...")
for fold,(tr_idx,val_idx) in enumerate(skf.split(X_rf,y),1):
        X_tr,y_tr=X_rf.iloc[tr_idx],y[tr_idx]
        X_val,y_val=X_rf.iloc[val_idx],y[val_idx]

        # Model A: Random Forest
        rf=RandomForestClassifier(
                n_estimators=400,
                max_depth=16,
                min_samples_leaf=6,
                max_features="sqrt",
                n_jobs=-1,
                random_state=42+fold
        )
        rf.fit(X_tr,y_tr)
        oof_rf[val_idx]=rf.predict_proba(X_val)[:,1]
        test_rf+=rf.predict_proba(X_test_rf)[:,1]/5

        # Model B: Extra Trees
        et=ExtraTreesClassifier(
                n_estimators=400,
                max_depth=18,
                min_samples_leaf=6,
                n_jobs=-1,
                random_state=42+fold
        )
        et.fit(X_tr,y_tr)
        oof_et[val_idx]=et.predict_proba(X_val)[:,1]
        test_et+=et.predict_proba(X_test_rf)[:,1]/5
        print(
        f"Fold {fold}/5 | "
        f"RF: {roc_auc_score(y_val, oof_rf[val_idx]):.4f} | "
        f"ET: {roc_auc_score(y_val, oof_et[val_idx]):.4f} | "
        f"v4 Trio: {roc_auc_score(y_val, oof_v4_base[val_idx]):.4f}"
        ) 
assert abs(test_rf.mean()-oof_rf.mean())<0.02,"test_rf mean mismatch!"
assert abs(test_et.mean()-oof_et.mean())<0.02,"test_et mean mismatch!"

print(f"\nSolo OOF Base AUC -> RF: {roc_auc_score(y, oof_rf):.4f} | ET: {roc_auc_score(y, oof_et):.4f} | v4 Trio: {roc_auc_score(y, oof_v4_base):.4f}")

# 4 Blend Optimization , Entity Linkage and Nested F1 threshold
# 4a. Learning optimal Log-Loss blend weights :[v4 GBDT Trio , RandomF orest , ExtraTrees]
P_oof=np.column_stack([oof_v4_base,oof_rf,oof_et])
P_test=np.column_stack([test_v4_base,test_rf,test_et])

def blend_logloss(weights):
        w=weights/np.sum(weights)
        p=np.clip(P_oof@w,1e-15,1-1e-15)
        return log_loss(y,p)

res=minimize(
        blend_logloss,
        x0=np.array([0.75,0.125,0.125]),
        bounds=[(0.0,1.0)]*3,
        constraints={"type":"eq","fun":lambda w:np.sum(w)-1.0},
        options={"ftol":1e-12}
)
w_opt=res.x/np.sum(res.x)

oof_blend=P_oof@w_opt
test_blend=P_test@w_opt

print("\n"+"="*76)
print("OPTIMAL LOG-LOSS BLEND WEIGHTS (BOOSTING + BAGGING)")
print("="*76)
print(f"v4 GBDT Trio (XGB+LGB+CB):{w_opt[0]:.3f}")
print(f"Random Forest:{w_opt[1]:.3f}")
print(f"Extra Trees:{w_opt[2]:.3f}")

# 4b. Applying exact entity-link override after blending
oof_final=oof_blend.copy()
oof_final[tr_link=="success"]=1.0
oof_final[tr_link.isin(["failure","other"])]=0.0

test_final=test_blend.copy()
test_final[te_link=="success"]=1.0
test_final[te_link.isin(["failure","other"])]=0.0

print(f"\nBefore Override -> Base AUC: {roc_auc_score(y, oof_blend):.4f} | Unmatched AUC: {roc_auc_score(y[unm_mask], oof_blend[unm_mask]):.4f}")
print(f"After Override  -> Comb AUC: {roc_auc_score(y, oof_final):.4f} | Comb LogLoss: {log_loss(y, np.clip(oof_final, 1e-15, 1 - 1e-15)):.4f}")

# 4c. Nested 5-Fold no overfitting
grid=np.linspace(0.22,0.40,37)
nested_preds=np.zeros(len(y),dtype=int)
fold_ts=[]
for _,(tr_idx, val_idx) in enumerate(skf.split(X_rf, y)):
    scores=np.array([f1_score(y[tr_idx],(oof_final[tr_idx]>=t).astype(int)) for t in grid])
    smooth=np.convolve(scores,np.ones(5)/5.0,mode="same")
    t_fold=float(grid[int(np.argmax(smooth))])
    fold_ts.append(t_fold)
    nested_preds[val_idx]=(oof_final[val_idx]>=t_fold).astype(int)

nested_f1=f1_score(y,nested_preds)
final_t=float(np.median(fold_ts))

print("\nThreshold Plateau (Combined OOF):")
for t in [0.25, 0.27, 0.28, 0.29, 0.30, 0.31, 0.33]:
    pt = (oof_final >= t).astype(int)
    print(f"  t={t:.2f} -> F1: {f1_score(y, pt):.4f} | Pos%: {pt.mean()*100:.1f}%")

print(f"\nFold thresholds: {[round(x, 3) for x in fold_ts]}")
print(f"Median robust threshold: {final_t:.3f}")
print(f"HONEST Nested 5-Fold OOF F1: {nested_f1:.4f}")

# 5a. Save probability cache so future threshold checks take 0.1s
np.savez(
    DATA_DIR / "v5_probs_cache.npz",
    y=y,
    oof_blend=oof_blend,
    test_blend=test_blend,
    oof_rf=oof_rf,
    test_rf=test_rf,
    oof_et=oof_et,
    test_et=test_et,
    oof_final=oof_final,
    test_final=test_final,
    weights=w_opt,
    final_t=final_t
)

# 5b. Convert probabilities -> 0/1 labels & export submission_v5.csv
sub_v5 = pd.DataFrame({
    "id": test["id"],
    "y": (test_final >= final_t).astype(int)
})
out_path = SUB_DIR / "submission_v5.csv"
sub_v5.to_csv(out_path, index=False)

# 5c. Strict Kaggle format checks
assert list(sub_v5.columns) == list(sample_sub.columns), "Wrong column names!"
assert len(sub_v5) == len(sample_sub) == 9043, "Wrong row count!"
assert (sub_v5["id"] == sample_sub["id"]).all(), "ID order mismatch!"
assert not sub_v5.isnull().any().any(), "Found NaN predictions!"
assert set(sub_v5["y"].unique()).issubset({0, 1}), "Predictions must be 0 or 1!"

# 5d. Compare vs v4 & summary
sub_v4 = pd.read_csv(SUB_DIR / "submission_v4.csv")
flips = (sub_v5["y"] != sub_v4["y"]).sum()

print(f"\nSaved {out_path}! All Kaggle format checks passed.")
print(f"Predicted positives (1s): {sub_v5['y'].sum()} ({sub_v5['y'].mean()*100:.1f}%)")
print(f"  From exact linked 'success': {(te_link == 'success').sum()}")
print(f"  From 5-model blend (unmatched): {int(((te_link.isna()) & (test_final >= final_t)).sum())}")
print(f"Predictions changed vs v4: {flips} / {len(sub_v5)} ({flips/len(sub_v5)*100:.2f}%)")
print(f"Total runtime: {time.time() - t_start:.1f}s")
print(sub_v5.head(5))