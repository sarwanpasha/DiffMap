#!/usr/bin/env python
"""
build_giant.py -- real meta-analysis mismatch.

GIANT height (Wood et al. 2014) is a meta-analysis of 79 cohorts imputed to HapMap2,
with variant-specific sample sizes and no UK Biobank samples. For every UK Biobank
height fine-mapping region (in-sample-LD gold standard) this script replaces the UK
Biobank z-scores by the GIANT meta-analysis z-scores of the same variants (matched by
rsID, aligned to the UK Biobank effect allele) and keeps the UK Biobank gold standard.
The output regions are then turned into loci by build_loci_multi_ref.py: methods receive
meta-analysis z-scores + an external 1000G reference and are scored against
fine-mapping of an independent, single-cohort, in-sample-LD analysis of the same trait.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--giant", required=True)
    ap.add_argument("--regions", required=True, help="UKB height region directory")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    g = pd.read_csv(args.giant, sep=r"\s+")
    g.columns = ["rsid", "A1", "A2", "freq", "b", "se", "p", "N"][:len(g.columns)]
    g = g[np.isfinite(g.b) & (g.se > 0)]
    g["z"] = g.b / g.se
    gm = {r.rsid: (str(r.A1).upper(), str(r.A2).upper(), float(r.z), float(r.N)) for r in g.itertuples(index=False)}
    print(f"GIANT variants {len(gm)}; median N {g.N.median():.0f}; N range {g.N.min():.0f}-{g.N.max():.0f}", flush=True)
    tot, kept, Ns = 0, 0, []
    for fn in sorted(glob.glob(os.path.join(args.regions, "*.npz"))):
        d = dict(np.load(fn, allow_pickle=True))
        idx, z = [], []
        for j, r in enumerate(d["rsid"]):
            rec = gm.get(str(r))
            if rec is None:
                continue
            A1, A2, zz, N = rec
            u1, u2 = str(d["a1"][j]).upper(), str(d["a2"][j]).upper()      # a2 = UKB effect allele
            if {A1, A2} == {u1, u2}:
                s = 1.0 if A1 == u2 else -1.0
            elif {COMP.get(A1), COMP.get(A2)} == {u1, u2} and {A1, A2} not in ({"A", "T"}, {"C", "G"}):
                s = 1.0 if COMP[A1] == u2 else -1.0
            else:
                continue
            idx.append(j); z.append(s * zz); Ns.append(N)
        tot += len(d["rsid"]); kept += len(idx)
        if len(idx) < 100:
            continue
        idx = np.array(idx)
        out = {k: (v[idx] if getattr(v, "shape", ()) == d["pos"].shape else v) for k, v in d.items()}
        out["z"] = np.array(z, dtype=float)
        np.savez(os.path.join(args.out, os.path.basename(fn)), **out)
    print(f"regions {len(glob.glob(os.path.join(args.out, '*.npz')))}; variants kept {kept}/{tot}; median N {np.median(Ns):.0f}", flush=True)


if __name__ == "__main__":
    main()
