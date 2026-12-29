#!/usr/bin/env python
"""
build_loci_multi_ref.py -- real-data loci with SEVERAL external 1000 Genomes references.

Generalises real_data/build_real_loci.py of the paper. For every confident
gold-standard lead (gold PIP > 0.9 inside a 95% credible set; a lead seen in
several overlapping regions is built from the region where its PIP is highest):
  1. query 1000G within +/- 1.5 Mb of the lead;
  2. match variants on position AND allele pair; z is sign-aligned to the 1000G ALT
     allele (cohort effect allele = allele2);
  3. keep biallelic SNPs with no missing genotype and MAF >= 0.01 in the PRIMARY
     reference population (--pop);
  4. keep the --window variants nearest the lead (the model is trained on 1000-SNP loci);
  5. store the LD of every population in --refs over those variants.
Output (one file per lead, evaluate.py-compatible):
  z, maf, n, chrom, pos, rsid, gold_pip, gold_cs, lead_idx, trait, cohort,
  ref__<POP> (float16 LD for each reference population), diag__<POP>
Resumable.
"""
import argparse
import glob
import os
import sys

import numpy as np
from cyvcf2 import VCF

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

TPL = "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz"


def corr_clean(D):
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(D)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(R, 1.0)
    return R.astype(np.float32)


def align_sign(a1, a2, ref, alt):
    a1, a2, ref, alt = a1.upper(), a2.upper(), ref.upper(), alt.upper()
    if {a1, a2} != {ref, alt}:
        return None
    return 1.0 if a2 == alt else -1.0


def diag(z, R, lead):
    pred = R[:, lead].astype(float) * z[lead]
    return float(np.corrcoef(z, pred)[0, 1]) if np.std(pred) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", required=True, help="glob of region directories, e.g. 'DATA/ukb/*_regions'")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--n", type=float, required=True, help="GWAS sample size of the cohort")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vcf-dir", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--pop", default="EUR")
    ap.add_argument("--refs", default="EUR,FIN,EAS,AFR,SAS,AMR")
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--half-width", type=int, default=1_500_000)
    ap.add_argument("--maf", type=float, default=0.01)
    ap.add_argument("--traits", default="", help="restrict to these region-dir prefixes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    panel = [l.split() for l in open(args.panel).readlines()[1:]]
    v0 = VCF(os.path.join(args.vcf_dir, TPL.format(c=22)))
    sidx = {s: i for i, s in enumerate(v0.samples)}; v0.close()
    def cols(name):
        return np.array([sidx[p[0]] for p in panel if p[0] in sidx and (p[2] == name or p[1] == name)], dtype=int)
    refs = {r: cols(r) for r in args.refs.split(",")}
    prim = cols(args.pop)
    used = np.unique(np.concatenate([prim] + list(refs.values())))
    print(f"primary {args.pop} n={len(prim)} | " + " ".join(f"{k}:{len(v)}" for k, v in refs.items()), flush=True)

    want = set(t.lower() for t in args.traits.split(",") if t)
    leads = {}
    for rd in sorted(glob.glob(args.regions)):
        trait = os.path.basename(rd).replace("_regions", "")
        if want and trait not in want:
            continue
        for fn in sorted(glob.glob(os.path.join(rd, "*.npz"))):
            d = dict(np.load(fn, allow_pickle=True))   # load every array once (NpzFile re-reads on each access)
            gp, cs = d["gold_pip"], d["gold_cs"]
            for i in np.where((gp > 0.9) & (cs > 0))[0]:
                key = f"{trait}_{int(d['chrom'][i])}_{int(d['pos'][i])}_{d['a1'][i]}_{d['a2'][i]}"
                if key not in leads or gp[i] > leads[key][0]:
                    leads[key] = (float(gp[i]), fn, int(d["chrom"][i]), int(d["pos"][i]), trait,
                                  f"{int(d['chrom'][i])}:{int(d['pos'][i])}:{d['a1'][i]}:{d['a2'][i]}")
    print(f"{args.cohort}: {len(leads)} confident leads", flush=True)

    built = 0
    for key, (_, fn, chrom, lpos, trait, vid) in sorted(leads.items()):
        of = os.path.join(args.out, f"locus_{key.replace('/', '-')}.npz")
        if os.path.exists(of):
            continue
        d = dict(np.load(fn, allow_pickle=True))   # load every array once (NpzFile re-reads on each access)
        umap = {}
        for j in range(len(d["pos"])):
            ak = frozenset([str(d["a1"][j]).upper(), str(d["a2"][j]).upper()])
            rec = (str(d["a1"][j]), str(d["a2"][j]), float(d["z"][j]), float(d["gold_pip"][j]),
                   int(d["gold_cs"][j]), str(d["rsid"][j]))
            cur = umap.get((int(d["pos"][j]), ak))
            if cur is None or rec[3] > cur[3]:
                umap[(int(d["pos"][j]), ak)] = rec
        start = max(int(d["pos"].min()), lpos - args.half_width)
        end = min(int(d["pos"].max()), lpos + args.half_width)
        vcf = VCF(os.path.join(args.vcf_dir, TPL.format(c=chrom)))
        rows = []
        for v in vcf(f"{chrom}:{start}-{end}"):
            if not v.is_snp or len(v.ALT) != 1:
                continue
            rec = umap.get((v.POS, frozenset([v.REF.upper(), v.ALT[0].upper()])))
            if rec is None:
                continue
            a1, a2, z, gp, cs, rsid = rec
            s = align_sign(a1, a2, v.REF, v.ALT[0])
            if s is None:
                continue
            g = v.genotype.array()[:, :2]
            if (g[used] < 0).any():
                continue
            ds = g.sum(1).astype(np.float32)
            af = ds[prim].mean() / 2
            if min(af, 1 - af) < args.maf:
                continue
            rows.append((v.POS, ds, s * z, gp, cs, rsid, min(af, 1 - af), f"{chrom}:{v.POS}:{a1}:{a2}"))
        vcf.close()
        li = [i for i, r in enumerate(rows) if r[7] == vid]
        if not li or len(rows) < 100:
            print(f"  skip {key}: lead not in reference", flush=True); continue
        rows.sort(key=lambda r: abs(r[0] - lpos))
        rows = sorted(rows[:args.window], key=lambda r: r[0])
        lead = [i for i, r in enumerate(rows) if r[7] == vid][0]
        D = np.array([r[1] for r in rows], dtype=np.float32)
        z = np.array([r[2] for r in rows], dtype=np.float32)
        out = dict(z=z, maf=np.array([r[6] for r in rows], np.float32), n=np.float64(args.n), chrom=chrom,
                   pos=np.array([r[0] for r in rows], np.int64), rsid=np.array([r[5] for r in rows]),
                   gold_pip=np.array([r[3] for r in rows], np.float32), gold_cs=np.array([r[4] for r in rows], np.int64),
                   lead_idx=lead, trait=trait, cohort=args.cohort, vid=np.array([r[7] for r in rows]))
        for name, c in refs.items():
            R = corr_clean(D[:, c])
            out["ref__" + name] = R.astype(np.float16)
            out["diag__" + name] = diag(z, R, lead)
        np.savez_compressed(of, **out)
        built += 1
        if built % 25 == 0:
            print(f"  built {built}", flush=True)
    print(f"{args.cohort}: built {built} new loci -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
