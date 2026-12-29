#!/usr/bin/env python
"""
evaluate.py -- run fine-mapping methods on benchmark loci; save PIPs + credible sets.

Results: <out>/<scenario>/<method>__shard<i>.pkl = {(locus_file, ref): (pip float16, [CS lists])}
analyze.py pools shards and computes every metric.

Methods (--methods, comma separated)
  susie          NumPy SuSiE-RSS (L=10) on the shown LD
  susie_avg      SuSiE on the average of {shown LD} + the 5 training panels
  susie_est      SuSiE on a likelihood-weighted combination sum_k lam_k R_k of the
                 same matrices, weights fitted per locus
  susie_qc       SLALOM/DENTIST-S outlier removal, then SuSiE
  susieR         canonical susieR (DIFFMAP_RSCRIPT)
  rsparsepro     RSparsePro (--rsparsepro-src)
  susieinf, finemapinf   SuSiE-inf / FINEMAP-inf (--inf-src: clone of FinucaneLab/fine-mapping-inf)
  carma          CARMA (R package, via DIFFMAP_RSCRIPT)
  dm:<name>      a DiffMap model given with --ckpt <name>=<path_trained_on_odd_chroms>:<path_trained_on_even_chroms>
                 (each locus is scored by the model whose training excluded its chromosome);
                 append '@oneshot' to the name to build credible sets without conditioning
"""
import argparse
import glob
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from susie_rss import credible_sets, susie_rss  # noqa: E402

TRAIN5 = ["eur200", "eur100", "eur50", "afr200", "eas200"]
ARGS = None


# ---------------------------------------------------------------- combined LD
def fit_weights(z, mats, ridge=1e-2):
    """Weights on the simplex maximising log N(z; 0, sum_k w_k R_k + ridge I)."""
    from scipy.optimize import minimize
    K = len(mats); p = len(z); I = np.eye(p)

    def nll(theta):
        w = np.exp(theta - theta.max()); w /= w.sum()
        S = sum(wk * Rk for wk, Rk in zip(w, mats)) + ridge * I
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return 1e12
        a = np.linalg.solve(L, z)
        return 0.5 * a @ a + np.log(np.diag(L)).sum()
    r = minimize(nll, np.zeros(K), method="Nelder-Mead", options=dict(maxiter=200 * K, xatol=1e-3, fatol=1e-3))
    w = np.exp(r.x - r.x.max()); return w / w.sum()


def combo_mats(d, ref):
    pool = ARGS.combo_refs.split(",") if ARGS is not None and ARGS.combo_refs else TRAIN5
    names = [ref] + [r for r in pool if r != ref and "ref__" + r in d.files]
    return [d["ref__" + r].astype(np.float64) for r in names]


# ---------------------------------------------------------------- SLALOM / DENTIST-S QC
def dentist_outliers(z, R, r2_thr=0.6, p_thr=1e-4):
    from scipy.stats import chi2
    lead = int(np.argmax(np.abs(z)))
    r = R[:, lead]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - r * z[lead]) ** 2 / np.maximum(1 - r ** 2, 1e-6)
    bad = (r ** 2 > r2_thr) & (chi2.sf(t, 1) < p_thr)
    bad[lead] = False
    return bad


def run_classical(method, z, R, n, d, ref):
    if method == "susie":
        pip, alpha = susie_rss(z, R, n, L=10); return pip, credible_sets(alpha, R)
    if method in ("susie_avg", "susie_est"):
        mats = combo_mats(d, ref)
        w = np.full(len(mats), 1 / len(mats)) if method == "susie_avg" else fit_weights(z, mats)
        Rc = sum(wk * Mk for wk, Mk in zip(w, mats))
        pip, alpha = susie_rss(z, Rc, n, L=10); return pip, credible_sets(alpha, Rc)
    if method == "susie_qc":
        bad = dentist_outliers(z, R)
        keep = np.where(~bad)[0]
        pip_k, alpha = susie_rss(z[keep], R[np.ix_(keep, keep)], n, L=10)
        pip = np.zeros(len(z)); pip[keep] = pip_k
        cs = [[int(keep[i]) for i in c] for c in credible_sets(alpha, R[np.ix_(keep, keep)])]
        return pip, cs
    if method == "susieR":
        from baselines import susieR_run
        return susieR_run(z, R, n, L=10)
    if method == "rsparsepro":
        from baselines import rsparsepro_run
        return rsparsepro_run(z, R, ARGS.rsparsepro_src)
    if method in ("susieinf", "finemapinf"):
        from adapters_inf import run_inf
        return run_inf(method, z, R, n, ARGS.inf_src)
    if method in ("carma", "carma1"):                # carma1: CARMA with its default lambda = 1
        from adapters_carma import run_carma
        return run_carma(z, R, n, lam=1.0 if method == "carma1" else None)
    raise ValueError(method)


def classical_job(job):
    method, f, refs = job
    d = np.load(f, allow_pickle=True)
    z = d["z"].astype(np.float64); n = float(d["n"])
    out = {}
    for ref in refs:
        R = d["ref__" + ref].astype(np.float64)
        t0 = time.time()
        try:
            pip, cs = run_classical(method, z, R, n, d, ref)
        except Exception as e:                       # record failures instead of crashing the shard
            print(f"FAIL {method} {os.path.basename(f)} {ref}: {e}", flush=True)
            pip, cs = np.full(len(z), np.nan), []
        out[(os.path.basename(f), ref)] = (np.asarray(pip, np.float16), cs, time.time() - t0)
    return out


def refs_of(f, allowed):
    with np.load(f, allow_pickle=True) as d:
        names = [k[5:] for k in d.files if k.startswith("ref__")]
    return [r for r in names if not allowed or r in allowed]


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="benchmark root (contains scenario folders)")
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--refs", default="", help="restrict to these shown refs (comma list)")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-loci", type=int, default=0)
    ap.add_argument("--rsparsepro-src", default="")
    ap.add_argument("--inf-src", default="")
    ap.add_argument("--combo-refs", default="", help="panels combined by susie_avg / susie_est (default: the 5 training panels)")
    ap.add_argument("--no-cs", action="store_true", help="DiffMap: one-shot PIPs only")
    ARGS = args = ap.parse_args()
    allowed = set(args.refs.split(",")) if args.refs else set()

    for scen in args.scenarios.split(","):
        files = sorted(glob.glob(os.path.join(args.bench, scen, "locus*.npz")))
        if args.max_loci:
            files = files[:args.max_loci]
        files = files[args.shard::args.nshards]
        od = os.path.join(args.out, scen); os.makedirs(od, exist_ok=True)
        for method in args.methods.split(","):
            of = os.path.join(od, f"{method.replace(':', '-')}__shard{args.shard}.pkl")
            if os.path.exists(of):
                continue
            t0 = time.time(); res = {}
            if method.startswith("dm:"):
                res = run_diffmap(method[3:], files, allowed, args)
            else:
                jobs = [(method, f, refs_of(f, allowed)) for f in files]
                with Pool(args.workers) as pool:
                    for r in pool.imap_unordered(classical_job, jobs):
                        res.update(r)
            pickle.dump(res, open(of + ".tmp", "wb")); os.replace(of + ".tmp", of)
            print(f"{scen} {method}: {len(files)} loci, {len(res)} runs, {time.time() - t0:.0f}s", flush=True)


def run_diffmap(spec, files, allowed, args):
    import torch
    from inference import cond_pip, diffmap_cs, to_tensors
    from model import load_checkpoint
    name = spec.split("@")[0]; oneshot = spec.endswith("@oneshot")
    paths = dict(c.split("=", 1) for c in args.ckpt)[name].split(":")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m_odd = load_checkpoint(paths[0], dev)[0]                   # trained on odd chromosomes
    m_even = load_checkpoint(paths[-1], dev)[0]                 # trained on even chromosomes
    res = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        chrom = int(d["chrom"]); model = m_even if chrom % 2 == 1 else m_odd
        if len(paths) == 1:
            model = m_odd
        z = d["z"]; maf = d["maf"]; n = float(d["n"])
        for ref in refs_of(f, allowed):
            R = d["ref__" + ref].astype(np.float32)
            t0 = time.time()
            zt, mt, Rt = to_tensors(z, maf, R, dev)
            pip = cond_pip(model, zt, mt, Rt, [], dev, n=n)
            cs = []
            if not args.no_cs:
                if oneshot:
                    cs = diffmap_cs(_NoCond(model), zt, mt, Rt, R.astype(np.float64), dev, n=n)
                else:
                    cs = diffmap_cs(model, zt, mt, Rt, R.astype(np.float64), dev, n=n)
            res[(os.path.basename(f), ref)] = (np.asarray(pip, np.float16), cs, time.time() - t0)
    return res


class _NoCond:
    """Wrap a model so that conditioning symbols are ignored (one-shot ablation has no conditional)."""
    def __init__(self, m):
        self.m = m

    def __call__(self, z, g, maf, R, t, n):
        import torch
        from model import MASK
        return self.m(z, torch.full_like(g, MASK), maf, R, t, n)


if __name__ == "__main__":
    main()
