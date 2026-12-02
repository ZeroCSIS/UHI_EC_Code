import numpy as np, pandas as pd
def _codes(s):
    return pd.factorize(s, sort=False)[0]
def demean_2way(M, g1, g2, tol=1e-10, maxit=500):
    """Exact two-way within transform via alternating projections. M: (n,k) float array."""
    M = np.array(M, dtype=float, copy=True)
    n1 = g1.max()+1; n2 = g2.max()+1
    c1 = np.bincount(g1, minlength=n1).astype(float); c2 = np.bincount(g2, minlength=n2).astype(float)
    for it in range(maxit):
        maxchg = 0.0
        for g, c, ng in ((g1,c1,n1),(g2,c2,n2)):
            for j in range(M.shape[1]):
                m = np.bincount(g, weights=M[:,j], minlength=ng)/c
                d = m[g]
                M[:,j] -= d
                maxchg = max(maxchg, np.abs(d).max())
        if maxchg < tol: break
    return M, it
def ols_cluster(y, X, cl):
    """OLS with CR1 cluster-robust SE (stata-like small-sample)."""
    n,k = X.shape
    XtX = X.T@X
    XtXi = np.linalg.pinv(XtX)
    b = XtXi@(X.T@y)
    e = y - X@b
    G = cl.max()+1
    S = np.zeros((G,k))
    np.add.at(S, cl, X*e[:,None])
    meat = S.T@S
    adj = (G/(G-1))*((n-1)/(n-k))
    V = adj*XtXi@meat@XtXi
    r2 = 1 - (e@e)/((y-y.mean())@(y-y.mean()))
    return b, V, r2, e
def fit_fe(d, dep, regs, entity="mesh_id", time="time", cluster="mesh_id", exact=True):
    d = d.dropna(subset=[dep]+regs)
    g1 = _codes(d[entity].values); g2 = _codes(d[time].values)
    M = d[[dep]+regs].to_numpy(float)
    if exact:
        Mt, it = demean_2way(M, g1, g2)
    else:
        # original simple formula
        df_ = pd.DataFrame(M); Mt = (df_ - df_.groupby(g1).transform("mean") - df_.groupby(g2).transform("mean") + df_.mean()).to_numpy()
    y = Mt[:,0]; X = Mt[:,1:]
    X = np.column_stack([np.ones(len(y)), X]) if not exact else X
    names = (["const"] if not exact else []) + regs
    b, V, r2, e = ols_cluster(y, X, _codes(d[cluster].values))
    return pd.Series(b, index=names), pd.DataFrame(V, index=names, columns=names), r2, len(d), d
def cumsum_ci(b, V, names, z=1.959964):
    w = np.zeros(len(b)); idx=[list(b.index).index(n) for n in names]; w[idx]=1
    est = float(w@b.values); se = float(np.sqrt(w@V.values@w))
    return est, se, est-z*se, est+z*se
def time_lags(df, cols, K, entity="mesh_id", time="time", freq="30min"):
    """Calendar-time lags on the full (balanced) panel: value at t-k*30min for same entity (NaN if missing)."""
    out = df.copy()
    key = out.set_index([entity, time])
    for c in cols:
        s = key[c]
        for k in range(1, K+1):
            shifted = s.copy(); shifted.index = pd.MultiIndex.from_arrays([s.index.get_level_values(0), s.index.get_level_values(1)+pd.Timedelta(freq)*k])
            out[f"{c}_lag{k}"] = shifted.reindex(pd.MultiIndex.from_arrays([out[entity], out[time]])).to_numpy()
    return out
