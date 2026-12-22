"""Final feature set (v3 + person + rate + product) and the three boosted models."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
import cv
from exp3 import X2, Xt2, y, pid
from exp2 import lgb_maker
from exp_prod import product_feats

STEP = 0.15
_F = product_feats(STEP); _n = len(X2)
X3 = pd.concat([X2, _F.iloc[:_n].reset_index(drop=True)], axis=1)
Xt3 = pd.concat([Xt2, _F.iloc[_n:].reset_index(drop=True)], axis=1)


def cat_fast(seed=42):
    def fp(Xa, ya, Xb, yb, Xt):
        cats = [c for c in Xa.columns if str(Xa[c].dtype) == "category"]
        conv = lambda d: d.assign(**{c: d[c].astype(str) for c in cats})
        m = CatBoostClassifier(iterations=3000, learning_rate=0.06, depth=6, l2_leaf_reg=5, max_ctr_complexity=2,
                               eval_metric="Logloss", od_type="Iter", od_wait=150, random_seed=seed,
                               thread_count=12, verbose=0)
        m.fit(conv(Xa), ya, cat_features=cats, eval_set=(conv(Xb), yb), use_best_model=True)
        return m.predict_proba(conv(Xb))[:, 1], m.predict_proba(conv(Xt))[:, 1]
    return fp


def xgb_fp(Xa, ya, Xb, yb, Xt):
    m = xgb.XGBClassifier(n_estimators=6000, learning_rate=0.02, max_depth=5, min_child_weight=20,
                          subsample=0.8, colsample_bytree=0.4, reg_lambda=5, tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                          early_stopping_rounds=200, n_jobs=12, random_state=42)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


LGB_FINAL = dict(cat_smooth=50, min_data_per_group=100)

if __name__ == "__main__":
    which = sys.argv[1:]
    if "lgb" in which: cv.run2(lgb_maker(**LGB_FINAL), X3, y, Xt3, pid=pid, name="lgb_prod")
    if "xgb" in which: cv.run2(xgb_fp, X3, y, Xt3, pid=pid, name="xgb_prod")
    if "cat" in which: cv.run2(cat_fast(), X3, y, Xt3, pid=pid, name="cat_prod")
