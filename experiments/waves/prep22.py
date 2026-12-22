# one-time: extract ONLY the bln frame pair + pid arrays into a lean float32 cache
# so wave22a never unpickles the fat 3-frame cache (the transient that kills)
import gc, pickle
import numpy as np, pandas as pd
cache = pd.read_pickle("feat_cache.pkl")
FR = cache["frames"]; pid2 = cache["pid2"]
Xtr, Xte = FR["bln"][0], FR["bln"][1]
for df in (Xtr, Xte):
    for c in df.columns:
        if str(df[c].dtype) == "float64":
            df[c] = df[c].astype(np.float32)
out = {"Xtr": Xtr, "Xte": Xte,
       "pid_tr": np.asarray(pid2[0]), "pid_te": np.asarray(pid2[1])}
with open("bag22_cache.pkl", "wb") as f:
    pickle.dump(out, f, protocol=4)
print("saved bag22_cache.pkl", Xtr.shape, Xte.shape, flush=True)
