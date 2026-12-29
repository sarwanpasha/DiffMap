#!/usr/bin/env python
"""
analyze_extra.py -- additional real-data summaries.

  (1) confidently-wrong calls, precision and yield at PIP thresholds 0.5 and 0.9, recall of gold
      signals, and recall at matched yield, with bootstrap intervals over loci;
  (2) the same metrics stratified by a mismatch diagnostic that needs no gold standard:
      diag_top = corr(z, R[:, top] * z[top]) with top = argmax |z| under the supplied reference.

Usage: python analyze_extra.py --bench <real root> --results <results root> --cohorts ukb,finngen,bbj --out <dir>
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd


def load(res_dir, scen):
    out = {}
    for f in glob.glob(os.path.join(res_dir, scen, "*__shard*.pkl")):
        m = os.path.basename(f).split("__shard")[0]
        out.setdefault(m, {}).update(pickle.load(open(f, "rb")))
    return out


def diag_top(z, R):
    top = int(np.argmax(np.abs(z)))
    e = R[:, top] * z[top]
    if np.std(e) == 0 or np.std(z) == 0:
        return np.nan, top
    return float(np.corrcoef(z, e)[0, 1]), top


def tier_of(v):
    return "clean" if v > 0.7 else ("low" if v < 0.3 else "mid")


def locus_row(pip, cs, gold, lead, K):
    pip = pip.astype(float); gsig = gold > 0.5
    r = dict(gsig=float(gsig.sum()), lead_in_cs=float(any(lead in c for c in cs)),
             cs_n=float(len(cs)), cs_tot=float(sum(len(c) for c in cs)))
    for t in (0.5, 0.9):
        hi = pip > t; k = "%d" % int(t * 100)
        r["cw" + k] = float((hi & (gold < 0.1)).sum()); r["n" + k] = float(hi.sum())
        r["ok" + k] = float((hi & (gold > 0.5)).sum()); r["rec" + k] = float((gsig & hi).sum())
    r["recK"] = float(gsig[np.argsort(-pip)[:K]].sum()) if K > 0 else 0.0
    r["recK_den"] = float(gsig.sum()) if K > 0 else 0.0
    G = int(gsig.sum())
    r["recG"] = float(gsig[np.argsort(-pip)[:G]].sum()) if G > 0 else 0.0
    return r


def summ(rows):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    n = len(rows); o = dict(n_loci=n)
    for k in ("50", "90"):
        o["confwrong" + k] = s["cw" + k] / n
        o["prec" + k] = s["ok" + k] / s["n" + k] if s["n" + k] > 0 else np.nan
        o["calls" + k] = s["n" + k] / n
        o["recall" + k] = s["rec" + k] / s["gsig"] if s["gsig"] > 0 else np.nan
    o["rec_at_susieK"] = s["recK"] / s["recK_den"] if s["recK_den"] > 0 else np.nan
    o["rec_at_goldK"] = s["recG"] / s["gsig"] if s["gsig"] > 0 else np.nan
    o["lead_in_cs"] = s["lead_in_cs"] / n
    o["cs_size"] = s["cs_tot"] / s["cs_n"] if s["cs_n"] > 0 else np.nan
    return o


def boot(rows, nb, rng, keys):
    n = len(rows); acc = {k: [] for k in keys}
    for _ in range(nb):
        o = summ([rows[i] for i in rng.integers(0, n, n)])
        for k in keys:
            acc[k].append(o[k])
    out = {}
    for k in keys:
        v = np.array(acc[k], float); v = v[np.isfinite(v)]
        out[k + "_lo"], out[k + "_hi"] = (np.quantile(v, 0.025), np.quantile(v, 0.975)) if len(v) else (np.nan, np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--cohorts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    keys = ["confwrong50", "prec50", "confwrong90", "prec90", "recall50", "rec_at_susieK", "rec_at_goldK"]
    out, dg = [], []
    for coh in args.cohorts.split(","):
        res = load(args.results, coh)
        files = sorted(glob.glob(os.path.join(args.bench, coh, "locus*.npz")))
        refs = sorted({k[1] for m in res.values() for k in m})
        info = {}
        for f in files:
            d = np.load(f, allow_pickle=True); b = os.path.basename(f)
            z = d["z"].astype(float); lead = int(d["lead_idx"])
            for rf in refs:
                if "ref__" + rf not in d.files:
                    continue
                dv, top = diag_top(z, d["ref__" + rf].astype(float))
                info[(b, rf)] = (d["gold_pip"].astype(float), lead, dv)
                dg.append(dict(cohort=coh, ref=rf, locus=b, diag_top=dv, diag_lead=float(d["diag__" + rf]) if "diag__" + rf in d.files else np.nan,
                               top_is_lead=float(top == lead)))
        for rf in refs:
            for m, mres in res.items():
                rows = []
                for (b, r2), (gold, lead, dv) in info.items():
                    if r2 != rf or (b, rf) not in mres:
                        continue
                    pip, cs = mres[(b, rf)][0], mres[(b, rf)][1]
                    if not np.all(np.isfinite(pip.astype(float))):
                        continue
                    K = int((res["susie"][(b, rf)][0].astype(float) > 0.9).sum()) if "susie" in res and (b, rf) in res["susie"] else 0
                    r = locus_row(pip, cs, gold, lead, K); r["_tier"] = tier_of(dv) if np.isfinite(dv) else "mid"
                    rows.append(r)
                if not rows:
                    continue
                for tier in ("all", "clean", "mid", "low"):
                    rr = [{k: v for k, v in r.items() if k != "_tier"} for r in rows if tier == "all" or r["_tier"] == tier]
                    if not rr:
                        continue
                    s = summ(rr)
                    if tier == "all" or len(rr) >= 20:
                        s.update(boot(rr, args.nboot, rng, keys))
                    out.append(dict(cohort=coh, ref=rf, method=m, tier_top=tier, **s))
    pd.DataFrame(out).to_csv(os.path.join(args.out, "extra_summary.csv"), index=False)
    D = pd.DataFrame(dg); D.to_csv(os.path.join(args.out, "diag_top.csv"), index=False)
    for (c, r), g in D.groupby(["cohort", "ref"]):
        gg = g.dropna(subset=["diag_top", "diag_lead"])
        print(c, r, "n", len(g), "top_is_lead %.2f" % g.top_is_lead.mean(), "corr(diag_top, diag_lead) %.2f" % (np.corrcoef(gg.diag_top, gg.diag_lead)[0, 1] if len(gg) > 2 else np.nan),
              "tiers", dict(g.diag_top.map(lambda v: tier_of(v) if np.isfinite(v) else "mid").value_counts()))


if __name__ == "__main__":
    main()
