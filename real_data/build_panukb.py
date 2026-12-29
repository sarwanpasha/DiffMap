#!/usr/bin/env python
"""
build_panukb.py -- real-data loci for the non-European (and European) ancestry groups of
the Pan-UK Biobank, with an IN-SAMPLE-LD gold standard computed here.

Data
  * per-ancestry GWAS summary statistics (Pan-UKB flat files; alt = effect allele);
  * in-sample LD matrices of each ancestry group (Zenodo 14614207, magenpy zarr format,
    HapMap3+ variants, LD stored within LDetect blocks, int8-quantised upper triangle).
For one ancestry group and one chromosome, every LD block that contains a variant with
-log10 p >= --min-nlp for a trait becomes a candidate locus:
  1. variants = block variants with a usable summary statistic that are biallelic SNPs in
     1000 Genomes with matching alleles;
  2. z is oriented to the 1000G ALT allele; the in-sample LD is re-oriented the same way;
  3. gold standard = SuSiE-RSS (L = 10) with the in-sample LD and the ancestry sample size;
     the locus is kept if SuSiE returns at least one 95% credible set;
  4. external references = LD of the 1000G AFR, EUR, EAS, SAS and AMR samples.
Output (evaluate.py / analyze_real.py compatible): z, maf, n, chrom, pos, rsid, gold_pip,
gold_cs, lead_idx, trait, cohort, ref__INSAMPLE, ref__AFR, ..., diag__<ref>.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import zarr
from cyvcf2 import VCF

HERE = os.path.dirname(os.path.abspath(__file__))
from susie_rss import credible_sets, susie_rss  # noqa: E402

TPL = "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz"
SUPERS = ["AFR", "EUR", "EAS", "SAS", "AMR"]


def corr_clean(D):
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(D)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(R, 1.0)
    return R.astype(np.float32)


def dense_block(indptr, data, i0, i1):
    """Dense symmetric LD of panel variants i0..i1-1 (upper triangle stored row-wise, no diagonal)."""
    p = i1 - i0
    R = np.zeros((p, p), dtype=np.float32)
    for i in range(i0, i1):
        s, e = int(indptr[i]), int(indptr[i + 1])
        k = min(e - s, i1 - i - 1)
        if k > 0:
            R[i - i0, i - i0 + 1:i - i0 + 1 + k] = data[s:s + k].astype(np.float32) / 127.0
    R = R + R.T
    np.fill_diagonal(R, 1.0)
    return R


def diag(z, R, lead):
    pred = R[:, lead].astype(float) * z[lead]
    return float(np.corrcoef(z, pred)[0, 1]) if np.std(pred) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anc", required=True, help="AFR, CSA, EAS or EUR")
    ap.add_argument("--chrom", type=int, required=True)
    ap.add_argument("--ld-dir", required=True, help="extracted Pan-UKB LD (contains <ANC>/chr_<c>)")
    ap.add_argument("--sumstats", required=True, help="directory with per-trait parquet files (prep_panukb_sumstats.py)")
    ap.add_argument("--vcf-dir", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-nlp", type=float, default=7.3)
    ap.add_argument("--block-mod", type=int, default=1, help="keep every k-th block (to cap the number of loci)")
    ap.add_argument("--min-snps", type=int, default=150)
    ap.add_argument("--max-snps", type=int, default=3000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    anc, c = args.anc, args.chrom
    path = os.path.join(args.ld_dir, anc, f"chr_{c}")
    g = zarr.open_group(path, mode="r")
    indptr, data = g["matrix/indptr"][:], g["matrix/data"][:]
    bp = g["metadata/bp"][:].astype(np.int64); a1 = g["metadata/a1"][:]; a2 = g["metadata/a2"][:]
    rs = g["metadata/snps"][:]; af = g["metadata/maf"][:].astype(float)
    at = json.load(open(os.path.join(path, ".zattrs")))
    n = float(at["Sample size"]); blocks = at["Estimator properties"]["LD blocks"]

    panel = [l.split() for l in open(args.panel).readlines()[1:]]
    vcf_path = os.path.join(args.vcf_dir, TPL.format(c=c))
    v0 = VCF(vcf_path); sidx = {s: i for i, s in enumerate(v0.samples)}; v0.close()
    cols = {sp: np.array([sidx[p[0]] for p in panel if p[0] in sidx and p[2] == sp], dtype=int) for sp in SUPERS}

    ss = {}
    for f in sorted(glob.glob(os.path.join(args.sumstats, "*.parquet"))):
        d = pd.read_parquet(f); d = d[d.chr == c]
        d = d[["pos", "ref", "alt", f"beta_{anc}", f"se_{anc}", f"nlp_{anc}", f"lc_{anc}"]].copy()
        d.columns = ["pos", "ref", "alt", "beta", "se", "nlp", "lc"]
        d = d[np.isfinite(d.beta) & np.isfinite(d.se) & (d.se > 0) & (d.lc != True)]
        ss[os.path.basename(f).replace(".parquet", "")] = d
    conv_votes = []
    built = 0
    for bi, (b0, b1) in enumerate(blocks):
        if bi % args.block_mod:
            continue
        i0, i1 = int(np.searchsorted(bp, b0)), int(np.searchsorted(bp, b1))
        if i1 - i0 < args.min_snps or i1 - i0 > args.max_snps:
            continue
        hits = [t for t, d in ss.items() if (d[(d.pos >= b0) & (d.pos < b1)].nlp.max() if len(d) else 0) >= args.min_nlp]
        hits = [t for t in hits if not os.path.exists(os.path.join(args.out, f"locus_{t}_{c}_{b0}.npz"))]
        if not hits:
            continue
        # 1000G genotypes of the block's panel variants
        pmap = {}
        for i in range(i0, i1):
            pmap[(int(bp[i]), frozenset([str(a1[i]).upper(), str(a2[i]).upper()]))] = i
        vcf = VCF(vcf_path); G = {}
        for v in vcf(f"{c}:{b0}-{b1}"):
            if not v.is_snp or len(v.ALT) != 1:
                continue
            i = pmap.get((v.POS, frozenset([v.REF.upper(), v.ALT[0].upper()])))
            if i is None:
                continue
            gt = v.genotype.array()[:, :2]
            if (gt < 0).any():
                continue
            G[i] = (gt.sum(1).astype(np.float32), v.REF.upper(), v.ALT[0].upper())
        vcf.close()
        Rfull = dense_block(indptr, data, i0, i1)
        for t in hits:
            d = ss[t]; d = d[(d.pos >= b0) & (d.pos < b1)]
            smap = {(int(r.pos), frozenset([str(r.ref).upper(), str(r.alt).upper()])): (float(r.beta / r.se), str(r.alt).upper())
                    for r in d.itertuples(index=False)}
            keep, z, sg = [], [], []
            for i in range(i0, i1):
                if i not in G:
                    continue
                key = (int(bp[i]), frozenset([str(a1[i]).upper(), str(a2[i]).upper()]))
                if key not in smap:
                    continue
                m = min(af[i], 1 - af[i])
                if m < 0.01:
                    continue
                zz, alt_s = smap[key]; _, ref_v, alt_v = G[i]
                z.append(zz if alt_s == alt_v else -zz)            # z for the 1000G ALT allele
                sg.append(1.0 if str(a1[i]).upper() == alt_v else -1.0)   # panel a1 vs 1000G ALT
                keep.append(i)
            if len(keep) < args.min_snps:
                continue
            keep = np.array(keep); z = np.array(z, dtype=np.float64); sg = np.array(sg)
            Rin = Rfull[np.ix_(keep - i0, keep - i0)] * np.outer(sg, sg)
            lead0 = int(np.argmax(np.abs(z)))
            conv_votes.append(diag(z, Rin, lead0))
            pip, alpha = susie_rss(z, Rin.astype(np.float64), n, L=10)
            css = credible_sets(alpha, Rin.astype(np.float64))
            if not css:
                continue
            gold_cs = -np.ones(len(z), dtype=np.int64)
            for k, cs in enumerate(css):
                gold_cs[list(cs)] = k + 1
            incs = np.where(gold_cs > 0)[0]
            lead = int(incs[np.argmax(pip[incs])])
            D = np.array([G[i][0] for i in keep], dtype=np.float32)
            out = dict(z=z.astype(np.float32), maf=np.minimum(af[keep], 1 - af[keep]).astype(np.float32),
                       n=np.float64(n), chrom=c, pos=bp[keep], rsid=np.array([str(x) for x in rs[keep]]),
                       gold_pip=pip.astype(np.float32), gold_cs=gold_cs, lead_idx=lead, trait=t,
                       cohort="panukb_" + anc.lower())
            out["ref__INSAMPLE"] = Rin.astype(np.float16); out["diag__INSAMPLE"] = diag(z, Rin, lead)
            for sp in SUPERS:
                R = corr_clean(D[:, cols[sp]])
                out["ref__" + sp] = R.astype(np.float16); out["diag__" + sp] = diag(z, R, lead)
            np.savez_compressed(os.path.join(args.out, f"locus_{t}_{c}_{b0}.npz"), **out)
            built += 1
    cv = np.array(conv_votes)
    print(f"{anc} chr{c}: built {built} loci; in-sample consistency diag median "
          f"{np.median(cv) if len(cv) else float('nan'):.3f} over {len(cv)} candidate loci", flush=True)


if __name__ == "__main__":
    main()
