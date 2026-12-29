#!/usr/bin/env python
"""
analyze.py -- metrics for every (scenario, shown reference, method) from evaluate.py results.

Outputs (in --out):
  summary.csv      one row per scenario x ref x method:
     n_loci, auprc, prec90, ncalls90, pow_fdr05/10/20 (power at empirical FDR),
     ece (10 equal-width PIP bins), cs_n_per_locus, cs_coverage, cs_power, cs_size,
     cs_purity_ok, rec_at_susieK (recall among the top-K variants where K = SuSiE's
     number of PIP>0.9 calls under the same reference: comparison at matched discovery yield),
     fp_per_locus90 (calls PIP>0.9 that are not causal, per locus), sec_per_locus,
     and 95% bootstrap intervals (over loci) for pow_fdr10, cs_coverage, cs_power, cs_size
  calibration.csv  per bin: mean predicted PIP, observed causal fraction, count
Routing methods are added on the fly:
  route@<thr>:<A>|<B>  use method A when the reference-free mismatch diagnostic of the
                        locus (corr(z, R[:,lead] z_lead), lead = argmax |z|) exceeds thr,
                        otherwise method B.
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from derive import add_derived, n_outliers


def load_results(res_dir, scen):
    out = {}
    for f in glob.glob(os.path.join(res_dir, scen, "*__shard*.pkl")):
        m = os.path.basename(f).split("__shard")[0]
        out.setdefault(m, {}).update(pickle.load(open(f, "rb")))
    return out


def power_at_fdr(P, L, alphas=(0.05, 0.1, 0.2)):
    o = np.argsort(-P); l = L[o]
    tp = np.cumsum(l); k = np.arange(1, len(l) + 1)
    fdr = 1 - tp / k
    tot = max(1, L.sum())
    res = []
    for a in alphas:
        ok = np.where(fdr <= a)[0]
        res.append(tp[ok.max()] / tot if len(ok) else 0.0)
    return res


def auprc(P, L):
    o = np.argsort(-P); l = L[o]
    tp = np.cumsum(l); prec = tp / np.arange(1, len(l) + 1)
    return float((prec * l).sum() / max(1, l.sum()))


def ece(P, L, bins=10):
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(P, e) - 1, 0, bins - 1)
    rows, tot = [], 0.0
    for b in range(bins):
        s = idx == b
        if s.sum():
            rows.append((b, float(P[s].mean()), float(L[s].mean()), int(s.sum())))
            tot += s.sum() * abs(P[s].mean() - L[s].mean())
    return tot / len(P), rows


def cs_stats(css, causal):
    n = len(css); cov = sum(1 for c in css if causal & set(c))
    cap = len(set().union(*[set(c) for c in css]) & causal) if css else 0
    return n, cov, len(causal), cap, sum(len(c) for c in css)


def diag(z, R):
    lead = int(np.argmax(np.abs(z)))
    pred = R[:, lead] * z[lead]
    return float(np.corrcoef(z, pred)[0, 1]) if np.std(pred) > 0 else 0.0


def metrics(loci, labels, runs, susieK, nboot, rng):
    """loci: list of locus names; labels: dict locus -> gamma; runs: dict locus -> (pip, cs, sec)."""
    loci = [l for l in loci if l in runs and np.all(np.isfinite(runs[l][0].astype(float)))]
    if not loci:
        return None, None
    P = [runs[l][0].astype(float) for l in loci]; L = [labels[l].astype(int) for l in loci]
    Pc, Lc = np.concatenate(P), np.concatenate(L)
    pw = power_at_fdr(Pc, Lc); e, cal = ece(Pc, Lc)
    cs = np.array([cs_stats(runs[l][1], set(np.where(labels[l] == 1)[0])) for l in loci], float)
    hi = Pc > 0.9
    rec = []
    for l, p, g in zip(loci, P, L):
        K = susieK.get(l, 0)
        if K > 0 and g.sum() > 0:
            rec.append((g[np.argsort(-p)[:K]].sum(), g.sum()))
    r = dict(n_loci=len(loci), auprc=auprc(Pc, Lc), prec90=float(Lc[hi].mean()) if hi.any() else np.nan,
             ncalls90=int(hi.sum()), pow_fdr05=pw[0], pow_fdr10=pw[1], pow_fdr20=pw[2], ece=e,
             cs_n_per_locus=cs[:, 0].sum() / len(loci),
             cs_coverage=cs[:, 1].sum() / max(1, cs[:, 0].sum()) if cs[:, 0].sum() else np.nan,
             cs_power=cs[:, 3].sum() / max(1, cs[:, 2].sum()) if cs[:, 2].sum() else np.nan,
             cs_size=cs[:, 4].sum() / cs[:, 0].sum() if cs[:, 0].sum() else np.nan,
             rec_at_susieK=(sum(a for a, b in rec) / sum(b for a, b in rec)) if rec else np.nan,
             fp_per_locus90=float((hi & (Lc == 0)).sum()) / len(loci),
             sec_per_locus=float(np.mean([runs[l][2] for l in loci])))
    if nboot:
        bs = {k: [] for k in ("pow_fdr10", "cs_coverage", "cs_power", "cs_size")}
        idx = np.arange(len(loci))
        for _ in range(nboot):
            s = rng.choice(idx, size=len(idx))
            Pb = np.concatenate([P[i] for i in s]); Lb = np.concatenate([L[i] for i in s]); cb = cs[s]
            bs["pow_fdr10"].append(power_at_fdr(Pb, Lb, (0.1,))[0])
            bs["cs_coverage"].append(cb[:, 1].sum() / cb[:, 0].sum() if cb[:, 0].sum() else np.nan)
            bs["cs_power"].append(cb[:, 3].sum() / cb[:, 2].sum() if cb[:, 2].sum() else np.nan)
            bs["cs_size"].append(cb[:, 4].sum() / cb[:, 0].sum() if cb[:, 0].sum() else np.nan)
        for k, v in bs.items():
            r[k + "_lo"], r[k + "_hi"] = np.nanpercentile(v, [2.5, 97.5])
    return r, cal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--routes", default="", help="e.g. 0.7:susie|dm-main,0.5:susie|dm-main")
    ap.add_argument("--nboot", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, cals = [], []
    for scen in args.scenarios.split(","):
        files = sorted(glob.glob(os.path.join(args.bench, scen, "locus*.npz")))
        labels, diags, nout = {}, {}, {}
        res = load_results(args.results, scen)
        if not res:
            continue
        refs = sorted({k[1] for m in res.values() for k in m})
        for f in files:
            d = np.load(f, allow_pickle=True); b = os.path.basename(f)
            labels[b] = d["gamma"].astype(int)
            zz = d["z"].astype(float)
            for rf in refs:
                if "ref__" + rf in d.files:
                    Rr = d["ref__" + rf].astype(float)
                    diags[(b, rf)] = diag(zz, Rr); nout[(b, rf)] = n_outliers(zz, Rr)
        for spec in [s for s in args.routes.split(",") if s]:
            thr, pair = spec.split(":"); A, B = pair.split("|")
            if A in res and B in res:
                name = f"route@{thr}:{A}|{B}"
                res[name] = {k: (res[A][k] if diags.get(k, 0) > float(thr) else res[B][k])
                             for k in res[A] if k in res[B]}
        add_derived(res, nout)
        loci = [os.path.basename(f) for f in files]
        for rf in refs:
            susieK = {}
            if "susie" in res:
                for l in loci:
                    if (l, rf) in res["susie"]:
                        susieK[l] = int((res["susie"][(l, rf)][0].astype(float) > 0.9).sum())
            for m, mres in res.items():
                runs = {l: mres[(l, rf)] for l in loci if (l, rf) in mres}
                r, cal = metrics(loci, labels, runs, susieK, args.nboot, rng)
                if r is None:
                    continue
                rows.append(dict(scenario=scen, ref=rf, method=m, **r))
                cals += [dict(scenario=scen, ref=rf, method=m, bin=b, mean_pip=mp, frac_causal=fc, n=n)
                         for b, mp, fc, n in cal]
        print(f"{scen}: {len(refs)} refs, {len(res)} methods", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    pd.DataFrame(cals).to_csv(os.path.join(args.out, "calibration.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 2000, "display.max_columns", 30):
        cols = ["scenario", "ref", "method", "n_loci", "auprc", "prec90", "ncalls90", "pow_fdr10", "ece",
                "cs_coverage", "cs_power", "cs_size", "rec_at_susieK", "fp_per_locus90"]
        print(df[[c for c in cols if c in df]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
