import warnings, traceback
warnings.filterwarnings("ignore")
import numpy as np
import benchmark_regime as R
from benchmark_pipeline import build_landmark
from benchmark_rigorous import inject_missing_explicit
from sksurv.util import Surv
from sksurv.metrics import cumulative_dynamic_auc

data = R.load_pbc2(); t0 = 0.0
d = R.subsample(data, data["idf"][data["id_col"]].values, 100, np.random.default_rng(2026))
ret = build_landmark(d, t0)
print("ret len", len(ret))
X, yt, ye, ar = ret
idx = np.where(ar)[0]
rng = np.random.default_rng(2026)
perm = rng.permutation(idx); cut = int(.7 * len(perm)); tr, te = perm[:cut], perm[cut:]
cols_last = [c for c in X.columns if c.endswith("_last")]
mask = inject_missing_explicit(X[cols_last].values, "MNAR", 0.3, beta=1.2, rng=rng)
Xm = X.copy(); Xm[cols_last] = np.where(mask, np.nan, Xm[cols_last].values)
Xmtr, Xmte = Xm.iloc[tr].copy(), Xm.iloc[te].copy()
st = Surv.from_arrays(event=ye[tr].astype(bool), time=yt[tr])
se = Surv.from_arrays(event=ye[te].astype(bool), time=yt[te])
at = min(t0 + data["horizon"], float(np.quantile(yt[tr], .95)))
for imp in ["Mean", "KNN", "MICE"]:
    try:
        Xtri, Xtei = R.impute_pair(Xmtr, Xmte, imp)
        pred = R.m_cox(Xtri, yt[tr], ye[tr])
        _, a = cumulative_dynamic_auc(st, se, pred(Xtei), [at])
        print(imp, "cox ok", round(float(a), 3))
    except Exception:
        traceback.print_exc()
