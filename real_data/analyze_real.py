#!/usr/bin/env python
"""
analyze_real.py -- real-data metrics against the in-sample-LD gold standard.

For every (cohort, reference, method) and every trait, plus pooled over traits and by
mismatch tier of the locus (diag = corr(z, R[:,lead] z_lead) under that reference;
clean > 0.7, mid 0.3-0.7, low < 0.3):
  lead_pip       PIP given to the gold lead
  top_is_lead    the method's top variant is the gold lead
  lead_in_cs     gold lead inside one of the method's credible sets
  confwrong      calls with PIP > 0.9 whose gold PIP < 0.1, per locus
  prec90         fraction of PIP > 0.9 calls with gold PIP > 0.5
  ncalls90       PIP > 0.9 calls per locus
  gold_recall    fraction of gold signals (gold PIP > 0.5) receiving PIP > 0.5
  cs_n, cs_size  credible sets per locus and mean size
  cs_gold_cov    fraction of method credible sets containing a gold variant (gold PIP > 0.1)
  rec_at_susieK  recall of gold signals among the top-K variants, K = SuSiE's PIP > 0.9 calls
  enr_<annot>    enrichment of PIP-weighted annotation (annot__* keys in locus files):
                 sum(PIP*a)/sum(PIP) / mean(a)
Bootstrap 95% intervals over loci for confwrong, prec90, lead_in_cs.
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from derive import add_derived, n_outliers  # noqa: E402


def load(res_dir, scen):
    out = {}
    for f in glob.glob(os.path.join(res_dir, scen, "*__shard*.pkl")):
        m = os.path.basename(f).split("__shard")[0]
        out.setdefault(m, {}).update(pickle.load(open(f, "rb")))
    return out


def per_locus(pip, cs, gold, lead, K, annot):
    pip = pip.astype(float); hi = pip > 0.9
    gsig = gold > 0.5
    r = dict(lead_pip=pip[lead], top_is_lead=float(int(np.argmax(pip)) == lead),
             lead_in_cs=float(any(lead in c for c in cs)), confwrong=float((hi & (gold < 0.1)).sum()),
             n90=float(hi.sum()), right90=float((hi & (gold > 0.5)).sum()),
             gsig=float(gsig.sum()), grec=float((gsig & (pip > 0.5)).sum()),
             cs_n=float(len(cs)), cs_tot=float(sum(len(c) for c in cs)),
             cs_gold=float(sum(1 for c in cs if (gold[list(c)] > 0.1).any())))
    if K > 0:
        r["recK"] = float(gsig[np.argsort(-pip)[:K]].sum()); r["recK_den"] = float(gsig.sum())
    else:
        r["recK"] = r["recK_den"] = 0.0
    for a, v in (annot or {}).items():
        r["pa_" + a] = float((pip * v).sum()); r["p_" + a] = float(pip.sum()); r["m_" + a] = float(v.mean())
    return r


def summarize(rows):
    df = pd.DataFrame(rows); s = df.sum(numeric_only=True); n = len(df)
    out = dict(n_loci=n, lead_pip=df.lead_pip.mean(), top_is_lead=df.top_is_lead.mean(),
               lead_in_cs=df.lead_in_cs.mean(), confwrong=s.confwrong / n,
               prec90=s.right90 / s.n90 if s.n90 else np.nan, ncalls90=s.n90 / n,
               gold_recall=s.grec / s.gsig if s.gsig else np.nan, cs_n=s.cs_n / n,
               cs_size=s.cs_tot / s.cs_n if s.cs_n else np.nan, cs_gold_cov=s.cs_gold / s.cs_n if s.cs_n else np.nan,
               rec_at_susieK=s.recK / s.recK_den if s.recK_den else np.nan)
    for c in df.columns:
        if c.startswith("pa_"):
            a = c[3:]
            out["enr_" + a] = (s[c] / s["p_" + a]) / df["m_" + a].mean() if s["p_" + a] else np.nan
    return out


def boot(rows, nb, rng):
    df = pd.DataFrame(rows); res = {"confwrong": [], "prec90": [], "lead_in_cs": []}
    for _ in range(nb):
        b = df.iloc[rng.integers(0, len(df), len(df))]
        res["confwrong"].append(b.confwrong.mean())
        res["prec90"].append(b.right90.sum() / b.n90.sum() if b.n90.sum() else np.nan)
        res["lead_in_cs"].append(b.lead_in_cs.mean())
    return {k + "_lo": np.nanpercentile(v, 2.5) for k, v in res.items()} | \
           {k + "_hi": np.nanpercentile(v, 97.5) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="root with one folder per cohort (real loci)")
    ap.add_argument("--results", required=True)
    ap.add_argument("--cohorts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    out = []
    for coh in args.cohorts.split(","):
        res = load(args.results, coh)
        files = sorted(glob.glob(os.path.join(args.bench, coh, "locus*.npz")))
        info = {}
        for f in files:
            d = np.load(f, allow_pickle=True); b = os.path.basename(f)
            an = {k[7:]: d[k].astype(float) for k in d.files if k.startswith("annot__")}
            info[b] = (d["gold_pip"].astype(float), int(d["lead_idx"]), str(d["trait"]),
                       {k[6:]: float(d[k]) for k in d.files if k.startswith("diag__")}, an)
        refs = sorted({k[1] for m in res.values() for k in m})
        nout = {}
        for f in files:
            d = np.load(f, allow_pickle=True); bn = os.path.basename(f); zz = d["z"].astype(float)
            for rf in refs:
                if "ref__" + rf in d.files:
                    nout[(bn, rf)] = n_outliers(zz, d["ref__" + rf].astype(float))
        add_derived(res, nout)
        for rf in refs:
            for m, mres in res.items():
                rows = []
                for b, (gold, lead, trait, dg, an) in info.items():
                    if (b, rf) not in mres:
                        continue
                    pip, cs = mres[(b, rf)][0], mres[(b, rf)][1]
                    if not np.all(np.isfinite(pip.astype(float))):
                        continue
                    K = int((res["susie"][(b, rf)][0].astype(float) > 0.9).sum()) if "susie" in res and (b, rf) in res["susie"] else 0
                    r = per_locus(pip, cs, gold, lead, K, an)
                    dv = dg.get(rf, np.nan)
                    r.update(trait=trait, tier="clean" if dv > 0.7 else ("low" if dv < 0.3 else "mid"))
                    rows.append(r)
                if not rows:
                    continue
                groups = [("ALL", "all", rows)]
                groups += [(t, "all", [r for r in rows if r["trait"] == t]) for t in sorted({r["trait"] for r in rows})]
                groups += [("ALL", tier, [r for r in rows if r["tier"] == tier]) for tier in ("clean", "mid", "low")]
                for trait, tier, rr in groups:
                    if not rr:
                        continue
                    s = summarize([{k: v for k, v in r.items() if k not in ("trait", "tier")} for r in rr])
                    if trait == "ALL" and args.nboot:
                        s |= boot(rr, args.nboot, rng)
                    out.append(dict(cohort=coh, ref=rf, method=m, trait=trait, tier=tier, **s))
        print(f"{coh}: {len(files)} loci, refs {refs}, methods {sorted(res)}", flush=True)
    df = pd.DataFrame(out); df.to_csv(os.path.join(args.out, "real_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 3000):
        cols = ["cohort", "ref", "method", "tier", "n_loci", "lead_pip", "lead_in_cs", "confwrong", "prec90",
                "ncalls90", "gold_recall", "cs_size", "cs_gold_cov", "rec_at_susieK"]
        print(df[(df.trait == "ALL")][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
