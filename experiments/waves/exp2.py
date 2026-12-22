import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
import feats, cv

X, Xt, y, ids = feats.get_data("v3")
pid = feats.get_pid()

def lgb_maker(**over):
    P = dict(objective="binary", learning_rate=0.02, num_leaves=24, min_child_samples=100,
             colsample_bytree=0.4, subsample=0.8, subsample_freq=1, reg_lambda=5, reg_alpha=1,
             n_estimators=6000, verbose=-1, n_jobs=12, random_state=42); P.update(over)
    def fp(Xa, ya, Xb, yb, Xt):
        m = lgb.LGBMClassifier(**P)
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
        return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
    return fp

def cat_fp(Xa, ya, Xb, yb, Xt):
    cats = [c for c in feats.CATS if c in Xa.columns]
    conv = lambda d: d.assign(**{c: d[c].astype(str) for c in cats})
    m = CatBoostClassifier(iterations=4000, learning_rate=0.04, depth=6, l2_leaf_reg=5, eval_metric="AUC",
                           od_type="Iter", od_wait=200, random_seed=42, thread_count=12, verbose=0)
    m.fit(conv(Xa), ya, cat_features=cats, eval_set=(conv(Xb), yb), use_best_model=True)
    return m.predict_proba(conv(Xb))[:, 1], m.predict_proba(conv(Xt))[:, 1]

def xgb_fp(Xa, ya, Xb, yb, Xt):
    m = xgb.XGBClassifier(n_estimators=6000, learning_rate=0.02, max_depth=5, min_child_weight=20,
                          subsample=0.8, colsample_bytree=0.4, reg_lambda=5, tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=1, eval_metric="auc",
                          early_stopping_rounds=200, n_jobs=12, random_state=42)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]

which = sys.argv[1:] if __name__ == "__main__" else []
if "lgb" in which: cv.run2(lgb_maker(), X, y, Xt, name="lgb_v3")
if "lgbp" in which: cv.run2(lgb_maker(), X, y, Xt, pid=pid, name="lgb_v3_pid")
if "cat" in which: cv.run2(cat_fp, X, y, Xt, pid=pid, name="cat_v3_pid")
if "xgb" in which: cv.run2(xgb_fp, X, y, Xt, pid=pid, name="xgb_v3_pid")
