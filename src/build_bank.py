#!/usr/bin/env python
"""
build_bank.py -- LD-block bank with multi-ancestry references and haplotypes.

Extends code/src/build_ld_refs.py:
  * any GWAS population (--gwas-pop EUR/AFR/EAS/SAS/AMR): variants are filtered
    and blocks are cut on that population's common SNPs, so non-EUR GWAS
    simulations use ancestry-specific blocks;
  * every block also stores the phased haplotypes of all 2504 1000G samples
    (bit-packed), so new reference panels and synthetic "mosaic" populations of
    any size can be generated later without re-reading the VCFs;
  * reference matrices: the paper's panels (eur200/100/50, afr200, eas200,
    amr200, sas200) plus fin99 (Finnish subset), full-population panels of every
    other super-population (eur/afr/eas/amr/sas_all), and, for a non-EUR GWAS
    population, its own 200/100/50 subsets.

Keys written to each block .npz
  R, maf, pos, rsid, a1, a2, chrom, n          (as in build_ld_refs.py)
  ref_*                                       (reference LD matrices, float16)
  hap                                         uint8 (p, ceil(5008/8)) packbits of haplotypes
Bank-level files: samples.tsv (sample, pop, super_pop, column order of hap = 2*i, 2*i+1).
"""
import argparse
import csv
import os

import numpy as np
from cyvcf2 import VCF

SUPERS = ["EUR", "AFR", "EAS", "AMR", "SAS"]


def read_panel_full(panel):
    rows = []
    with open(panel) as f:
        f.readline()
        for line in f:
            p = line.split()
            if len(p) >= 3:
                rows.append((p[0], p[1], p[2]))
    return rows


def corr_clean(D):
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(D)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(R, 1.0)
    return R.astype(np.float32)


def parse_chroms(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def flush(H, meta, args, chrom, idx, mw, gcols, ref_cfg):
    H = np.asarray(H, dtype=np.uint8)                       # (p, 2N) haplotypes
    G = H[:, 0::2].astype(np.float32) + H[:, 1::2]          # (p, N) dosages
    af = G[:, gcols].mean(1) / 2
    maf = np.minimum(af, 1 - af).astype(np.float32)
    out = dict(R=corr_clean(G[:, gcols]), maf=maf,
               pos=np.array([m[1] for m in meta], dtype=np.int64),
               rsid=np.array([m[2] for m in meta]), a1=np.array([m[3] for m in meta]),
               a2=np.array([m[4] for m in meta]), chrom=str(chrom), n=len(gcols),
               gwas_pop=args.gwas_pop)
    if not args.no_hap:
        out["hap"] = np.packbits(H, axis=1)
    for name, cols in ref_cfg.items():
        out["ref_" + name] = corr_clean(G[:, cols]).astype(np.float16)
    fn = os.path.join(args.out_dir, f"chr{chrom}_block{idx:04d}.npz")
    np.savez_compressed(fn, **out)
    mw.writerow([fn, chrom, int(meta[0][1]), int(meta[-1][1]), H.shape[0]])


def process_chrom(args, chrom, gcols, ref_cfg):
    vcf = VCF(os.path.join(args.vcf_dir, args.vcf_tpl.format(c=chrom)))
    mf = open(os.path.join(args.out_dir, f"manifest_chr{chrom}.csv"), "w", newline="")
    mw = csv.writer(mf); mw.writerow(["path", "chrom", "start", "end", "p"])
    H, meta, idx, seen = [], [], 0, 0
    stride = max(1, args.stride)
    for v in vcf(str(chrom)):
        if not v.is_snp or len(v.ALT) != 1:
            continue
        a = v.genotype.array()                              # (N, 3): allele0, allele1, phased
        h = a[:, :2]
        if (h < 0).any():
            continue
        h = h.reshape(-1).astype(np.uint8)                  # sample-major: s0a, s0b, s1a, ...
        af = h.reshape(-1, 2)[gcols].mean()
        if min(af, 1 - af) < args.maf:
            continue
        H.append(h); meta.append((v.CHROM, v.POS, v.ID or ".", v.REF, v.ALT[0]))
        if len(H) >= args.block_size:
            if seen % stride == 0:
                flush(H, meta, args, chrom, idx, mw, gcols, ref_cfg); idx += 1
            seen += 1
            H, meta = [], []
            if args.max_blocks and idx >= args.max_blocks:
                break
    mf.close(); vcf.close()
    print(f"chr{chrom}: {idx} blocks", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vcf-dir", required=True)
    ap.add_argument("--vcf-tpl", default="ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz")
    ap.add_argument("--panel", required=True)
    ap.add_argument("--gwas-pop", default="EUR")
    ap.add_argument("--chroms", default="3-22")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--block-size", type=int, default=1000)
    ap.add_argument("--maf", type=float, default=0.01)
    ap.add_argument("--max-blocks", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="keep every k-th block (spreads blocks along the chromosome)")
    ap.add_argument("--ref-seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--refs", default="", help="comma list of reference names to keep (default: all)")
    ap.add_argument("--no-hap", action="store_true", help="do not store haplotypes")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    chroms = parse_chroms(args.chroms)

    panel = read_panel_full(args.panel)
    v0 = VCF(os.path.join(args.vcf_dir, args.vcf_tpl.format(c=chroms[0])))
    samples = list(v0.samples); v0.close()
    info = {s: (p, sp) for s, p, sp in panel}
    with open(os.path.join(args.out_dir, "samples.tsv"), "w") as f:
        f.write("sample\tpop\tsuper_pop\n")
        for s in samples:
            p, sp = info.get(s, ("NA", "NA")); f.write(f"{s}\t{p}\t{sp}\n")
    col = lambda pred: np.array([i for i, s in enumerate(samples) if s in info and pred(info[s])], dtype=int)
    sup = {sp: col(lambda x, sp=sp: x[1] == sp) for sp in SUPERS}
    gcols = sup[args.gwas_pop]

    rng = np.random.default_rng(args.ref_seed)
    sub = lambda c, k: np.sort(rng.choice(c, size=min(k, len(c)), replace=False))
    # same draw order as build_ld_refs.py so the EUR panels are identical to the paper's
    ref_cfg = {"eur200": sub(sup["EUR"], 200), "eur100": sub(sup["EUR"], 100), "eur50": sub(sup["EUR"], 50),
               "afr200": sub(sup["AFR"], 200), "eas200": sub(sup["EAS"], 200),
               "amr200": sub(sup["AMR"], 200), "sas200": sub(sup["SAS"], 200)}
    ref_cfg["fin99"] = col(lambda x: x[0] == "FIN")
    for sp in SUPERS:
        if sp != args.gwas_pop:
            ref_cfg[sp.lower() + "_all"] = sup[sp]
    if args.gwas_pop != "EUR":
        g = args.gwas_pop.lower()
        for k in (200, 100, 50):
            ref_cfg[f"{g}{k}_m"] = sub(gcols, k)         # ancestry-matched small panels
    if args.refs:
        keep = set(args.refs.split(","))
        ref_cfg = {k: v for k, v in ref_cfg.items() if k in keep}
    print(f"samples {len(samples)} | gwas {args.gwas_pop} n={len(gcols)} | refs "
          + ", ".join(f"{k}:{len(v)}" for k, v in ref_cfg.items()), flush=True)

    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            pool.starmap(process_chrom, [(args, c, gcols, ref_cfg) for c in chroms])
    else:
        for c in chroms:
            process_chrom(args, c, gcols, ref_cfg)


if __name__ == "__main__":
    main()
