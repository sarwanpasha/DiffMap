"""adapters_inf.py -- SuSiE-inf and FINEMAP-inf (Cui et al., Nat Genet 2024) on one locus.

Both use the eigendecomposition of the supplied LD (Dsq = n * eigenvalues), as in
fine-mapping-inf/run_fine_mapping.py. FINEMAP-inf is run with the (sigma^2, tau^2)
estimated by SuSiE-inf, exactly as the reference pipeline does.
FINEMAP-inf returns PIPs only (no credible sets).
"""
import numpy as np


def _eig(R, n):
    w, V = np.linalg.eigh(np.asarray(R, dtype=np.float64))
    return V, np.clip(w, 0, None) * n


def run_inf(method, z, R, n, src=None, L=10):
    from susieinf import cred, susie
    V, Dsq = _eig(R, n)
    s = susie(np.asarray(z, float), 1.0, n, L, LD=None, V=V, Dsq=Dsq, est_ssq=True, ssq=None,
              est_sigmasq=True, est_tausq=True, method="moments", verbose=False)
    if method == "susieinf":
        PIPm = s["PIP"]
        pip = 1 - np.prod(1 - PIPm, axis=1)
        cs = cred(PIPm, coverage=0.95, purity=0.5, LD=np.asarray(R, float))
        return pip, [list(map(int, c)) for c in cs]
    from finemapinf import finemap
    f = finemap(np.asarray(z, float), 1.0, int(round(n)), L, LD=None, V=V, Dsq=Dsq, sigmasq=s["sigmasq"], tausq=s["tausq"],
                pi0=None, S=[0.05 ** 2], sched_sss=[10000], n_conv_sss=100, nmodels=5000, prob_tol_sss=1e-3,
                seed=21, verbose=0)
    return np.asarray(f["PIP"], float).reshape(-1), []
