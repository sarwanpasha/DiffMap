#!/usr/bin/env python
"""
annotate_loci.py -- add functional annotations (hg19) to real-data loci, for the
functional-enrichment analysis of fine-mapping results (an evaluation that
is independent of the in-sample-LD gold standard).

Annotations (UCSC hg19 tables):
  coding      variant inside a RefSeq coding exon (refGene exons clipped to cdsStart..cdsEnd)
  utr         inside a RefSeq exon but outside the CDS
  conserved   inside a phastCons 100-way conserved element
Adds annot__<name> (uint8 per variant) to every locus file in place.
"""
import argparse
import glob
import gzip
import os
from collections import defaultdict

import numpy as np


def load_intervals(refgene, phast):
    cds, utr, cons = defaultdict(list), defaultdict(list), defaultdict(list)
    with gzip.open(refgene, "rt") as f:
        for line in f:
            x = line.rstrip("\n").split("\t")
            ch = x[2].replace("chr", "")
            if not ch.isdigit():
                continue
            cs, ce = int(x[6]), int(x[7])
            for s, e in zip(x[9].strip(",").split(","), x[10].strip(",").split(",")):
                s, e = int(s), int(e)
                a, b = max(s, cs), min(e, ce)
                if a < b:
                    cds[ch].append((a, b))
                if s < min(e, cs):
                    utr[ch].append((s, min(e, cs)))
                if max(s, ce) < e:
                    utr[ch].append((max(s, ce), e))
    with gzip.open(phast, "rt") as f:
        for line in f:
            x = line.split("\t")
            ch = x[1].replace("chr", "")
            if ch.isdigit():
                cons[ch].append((int(x[2]), int(x[3])))
    out = {}
    for name, d in (("coding", cds), ("utr", utr), ("conserved", cons)):
        out[name] = {}
        for ch, iv in d.items():
            iv = np.array(sorted(iv), dtype=np.int64)
            out[name][ch] = (iv[:, 0], iv[:, 1])
    return out


def hit(starts_ends, pos0):
    s, e = starts_ends
    i = np.searchsorted(s, pos0, side="right") - 1
    ok = i >= 0
    res = np.zeros(len(pos0), dtype=bool)
    # intervals may overlap: check the interval found and a cumulative-max end
    emax = np.maximum.accumulate(e)
    res[ok] = emax[i[ok]] > pos0[ok]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loci", required=True, help="glob of locus files")
    ap.add_argument("--refgene", required=True)
    ap.add_argument("--phastcons", required=True)
    args = ap.parse_args()
    iv = load_intervals(args.refgene, args.phastcons)
    n = 0
    for f in sorted(glob.glob(args.loci)):
        d = dict(np.load(f, allow_pickle=True))
        if "annot__coding" in d:
            continue
        ch = str(int(d["chrom"])); pos0 = d["pos"].astype(np.int64) - 1
        for name, tab in iv.items():
            d["annot__" + name] = (hit(tab[ch], pos0) if ch in tab else np.zeros(len(pos0), bool)).astype(np.uint8)
        tmp = f + ".tmp.npz"; np.savez_compressed(tmp, **d); os.replace(tmp, f); n += 1
    print(f"annotated {n} loci")


if __name__ == "__main__":
    main()
