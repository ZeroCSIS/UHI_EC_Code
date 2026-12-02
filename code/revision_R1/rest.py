"""Estimation helpers for the revised analysis: exact two-way fixed effects, calendar-time lags,
station-clustered inference through cluster-level influence values (so that differences, sums and ratios of
cumulative coefficients across models and samples get a consistent clustered standard error)."""
import numpy as np, pandas as pd
from fe import demean_2way, _codes

def add_lags(df, cols, K, entity="grid_id", nt=None):
    """Calendar-time lags on a balanced, (entity, time)-sorted panel; missing history stays missing."""
    ne = df[entity].nunique(); nt = len(df) // ne
    assert ne * nt == len(df)
    for c in cols:
        A = df[c].to_numpy(float).reshape(ne, nt)
        for k in range(1, K + 1):
            B = np.full_like(A, np.nan); B[:, k:] = A[:, :-k]
            df[f"{c}_l{k}"] = B.reshape(-1)
    return df

def L(c, K=6, k0=1): return [f"{c}_l{k}" for k in range(k0, K + 1)]

class Fit:
    def __init__(self, est, infl, n, n_ent, n_cl, n_days, n_t, r2, b=None, names=None):
        self.est, self.infl, self.n, self.n_ent, self.n_cl, self.n_days, self.n_t, self.r2, self.b, self.names = est, infl, n, n_ent, n_cl, n_days, n_t, r2, b, names
    @property
    def se(self): return se_from_infl(self.infl)
    def ci(self): s = self.se; return self.est - 1.96 * s, self.est + 1.96 * s

def se_from_infl(infl):
    """infl: pandas Series indexed by cluster id (cluster-level influence of the estimate)."""
    G = (infl != 0).sum() if len(infl) else 0
    G = max(int(G), 2)
    return float(np.sqrt(G / (G - 1) * np.sum(infl.to_numpy() ** 2)))

def fit_fe(sub, dep, sum_cols, regs, entity="grid_id", time="time", cluster="station_id", fe2=True, weights=None, twoway=False):
    """OLS of dep on regs with entity and time fixed effects (exact projection). Returns the sum of coefficients on
    sum_cols together with its cluster-level influence values."""
    regs = list(dict.fromkeys(regs))
    d = sub.dropna(subset=[dep] + regs)
    if len(d) < 200: return None
    g1 = _codes(d[entity].values); g2 = _codes(d[time].values)
    M = d[[dep] + regs].to_numpy(float)
    if fe2: M, _ = demean_2way(M, g1, g2, tol=1e-9)
    else:
        c = np.bincount(g1).astype(float)
        for j in range(M.shape[1]): M[:, j] -= (np.bincount(g1, weights=M[:, j]) / c)[g1]
    y, X = M[:, 0], M[:, 1:]
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ (X.T @ y); e = y - X @ b
    w = np.zeros(len(regs)); w[[regs.index(c) for c in sum_cols]] = 1.0
    a = X @ (XtXi @ w)                      # row-level weights of the linear combination
    cl = d[cluster].to_numpy()
    ae = pd.Series(a * e)
    infl = ae.groupby(cl).sum()
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    f = Fit(float(w @ b), infl, len(d), d[entity].nunique(), d[cluster].nunique(), d[time].dt.normalize().nunique(), d[time].nunique(), r2,
            pd.Series(b, index=regs), regs)
    if twoway:                                   # second clustering dimension: calendar day
        dd = d[time].dt.normalize().astype("int64").to_numpy()
        f.infl_d = ae.groupby(dd).sum()
        f.infl_sd = ae.groupby([cl, dd]).sum()
    return f

def combine(fits, coefs):
    """Linear combination sum_j coefs[j] * est_j with clustered SE from summed influence values."""
    est = sum(c * f.est for c, f in zip(coefs, fits))
    infl = None
    for c, f in zip(coefs, fits):
        infl = (c * f.infl) if infl is None else infl.add(c * f.infl, fill_value=0.0)
    se = se_from_infl(infl); return est, se, est - 1.96 * se, est + 1.96 * se

def ratio(num, den):
    """Delta-method ratio est_num / est_den with clustered SE."""
    r = num.est / den.est
    infl = num.infl.sub(r * den.infl, fill_value=0.0) / den.est
    se = se_from_infl(infl); return r, se, r - 1.96 * se, r + 1.96 * se


def _v(infl):
    G = max(int((infl != 0).sum()), 2)
    return G / (G - 1) * float(np.sum(infl.to_numpy() ** 2))

def se_twoway(f):
    """Two-way (station, day) clustered SE: V = V_station + V_day - V_station-day."""
    v = _v(f.infl) + _v(f.infl_d) - _v(f.infl_sd)
    return float(np.sqrt(max(v, _v(f.infl), 1e-300)))      # never below the one-way station variance

def combine_twoway(fits, coefs):
    est = sum(c * f.est for c, f in zip(coefs, fits))
    def acc(attr):
        out = None
        for c, f in zip(coefs, fits):
            x = c * getattr(f, attr); out = x if out is None else out.add(x, fill_value=0.0)
        return out
    v = _v(acc("infl")) + _v(acc("infl_d")) - _v(acc("infl_sd")); se = float(np.sqrt(max(v, _v(acc("infl")))))
    return est, se, est - 1.96 * se, est + 1.96 * se

def ratio_twoway(num, den):
    r = num.est / den.est
    def acc(attr): return getattr(num, attr).sub(r * getattr(den, attr), fill_value=0.0) / den.est
    v = _v(acc("infl")) + _v(acc("infl_d")) - _v(acc("infl_sd")); se = float(np.sqrt(max(v, _v(acc("infl")))))
    return r, se, r - 1.96 * se, r + 1.96 * se
