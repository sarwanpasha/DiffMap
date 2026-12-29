"""derive.py -- combined workflows built from two methods' outputs.

All rules use only the summary statistics and the SUPPLIED reference (no in-sample result):
  dent:A|B      use A (SuSiE) when the SLALOM/DENTIST-S test finds no variant inconsistent
                with the lead under the supplied LD, otherwise use B (DiffMap)
  veto@t:A|B    report A's PIPs, but a variant keeps its PIP only if B gives it PIP >= t
                (otherwise min of the two); A's credible sets are kept only if they contain
                a variant with B PIP >= t. DiffMap acts as a robust filter on SuSiE.
"""
import numpy as np
from scipy.stats import chi2


def n_outliers(z, R, r2_thr=0.6, p_thr=1e-4):
    lead = int(np.argmax(np.abs(z))); r = R[:, lead]
    t = (z - r * z[lead]) ** 2 / np.maximum(1 - r ** 2, 1e-6)
    bad = (r ** 2 > r2_thr) & (chi2.sf(t, 1) < p_thr); bad[lead] = False
    return int(bad.sum())


def veto(ra, rb, tau):
    pa, pb = ra[0].astype(float), rb[0].astype(float)
    pip = np.where(pb >= tau, pa, np.minimum(pa, pb))
    cs = [c for c in ra[1] if len(c) and pb[list(c)].max() >= tau]
    return (pip.astype(np.float16), cs, ra[2] + rb[2])


def add_derived(res, nout, A="susie", Bs=("dm-main", "dm-ext", "dm-var"), taus=(0.01, 0.05)):
    for B in Bs:
        if A in res and B in res:
            keys = [k for k in res[A] if k in res[B]]
            res[f"dent:{A}|{B}"] = {k: (res[A][k] if nout.get(k, 1) == 0 else res[B][k]) for k in keys}
            for t in taus:
                res[f"veto@{t}:{A}|{B}"] = {k: veto(res[A][k], res[B][k], t) for k in keys
                                             if np.all(np.isfinite(res[A][k][0].astype(float)))}
    return res
