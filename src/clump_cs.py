#!/usr/bin/env python
"""
clump_cs.py -- credible sets WITHOUT conditioning (LD-clumped sets built from the one-pass PIPs),
compared with the sets obtained by iterative conditioning, from saved evaluation results.

The clumping procedure is the credible-set algorithm with the conditional PIPs replaced by the
one-pass PIPs at every step (lead threshold 0.1, LD threshold 0.4, level 0.95).
"""
import argparse, glob, os, pickle
import numpy as np
import pandas as pd


def clump(pip, R, max_signals=10, lead_thr=0.1, ld_thr=0.4, level=0.95, max_size=200):
    pip = pip.astype(float); p = len(pip); used = np.zeros(p, bool); out = []
    for _ in range(max_signals):
        cand = np.where(~used)[0]
        if len(cand) == 0:
            break
        lead = cand[np.argmax(pip[cand])]
        if pip[lead] < lead_thr:
            break
        cl = cand[np.abs(R[lead, cand]) >= ld_thr]
        if lead not in cl:
            cl = np.append(cl, lead)
        cp = pip[cl]
        if cp.sum() <= 0:
            out.append([int(lead)]); used[lead] = True; continue
        o = np.argsort(-cp, kind="stable"); cs = np.cumsum(cp[o]) / cp.sum()
        k = min(int(np.searchsorted(cs, level) + 1), len(cl), max_size)
        s = [int(cl[o[i]]) for i in range(k)]
        out.append(s); used[s] = True; used[lead] = True
    return out


def load(res_dir, scen, m):
    d = {}
    for f in glob.glob(os.path.join(res_dir, scen, m + "__shard*.pkl")):
        d.update(pickle.load(open(f, "rb")))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True); ap.add_argument("--results", required=True)
    ap.add_argument("--scenario", required=True); ap.add_argument("--methods", required=True)
    ap.add_argument("--refs", default=""); ap.add_argument("--real", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refs = set(a.refs.split(",")) if a.refs else None
    rows = []
    for m in a.methods.split(","):
        res = load(a.results, a.scenario, m)
        acc = {}
        cache = {}
        for (b, rf), v in sorted(res.items()):
            if refs and rf not in refs:
                continue
            if b not in cache:
                cache = {b: np.load(os.path.join(a.bench, a.scenario, b), allow_pickle=True)}
            d = cache[b]; pip = np.asarray(v[0], float)
            if not np.all(np.isfinite(pip)):
                continue
            R = d["ref__" + rf].astype(float)
            for kind, css in (("conditional", v[1]), ("clumped", clump(pip, R))):
                A = acc.setdefault((rf, kind), dict(n=0, ncs=0, tot=0, cov=0, hit=0, ncausal=0, lead=0))
                A["n"] += 1; A["ncs"] += len(css); A["tot"] += sum(len(c) for c in css)
                inset = set(j for c in css for j in c)
                if a.real:
                    g = d["gold_pip"].astype(float); lead = int(d["lead_idx"])
                    A["cov"] += sum(1 for c in css if (g[list(c)] > 0.1).any())
                    sig = np.where(g > 0.5)[0]; A["hit"] += sum(1 for j in sig if j in inset); A["ncausal"] += len(sig)
                    A["lead"] += int(lead in inset)
                else:
                    g = d["gamma"] > 0
                    A["cov"] += sum(1 for c in css if g[list(c)].any())
                    sig = np.where(g)[0]; A["hit"] += sum(1 for j in sig if j in inset); A["ncausal"] += len(sig)
        for (rf, kind), A in acc.items():
            rows.append(dict(scenario=a.scenario, method=m, ref=rf, sets=kind, n_loci=A["n"], cs_per_locus=A["ncs"] / A["n"],
                             coverage=A["cov"] / max(1, A["ncs"]), power=A["hit"] / max(1, A["ncausal"]),
                             size=A["tot"] / max(1, A["ncs"]), lead_in_cs=A["lead"] / A["n"]))
    D = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); D.to_csv(a.out, index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
