#!/usr/bin/env python
"""
make_benchmarks.py -- simulation benchmark sets.

Each scenario writes <out>/<scenario>/locusXXXX.npz with
  z, gamma, n, maf, chrom, block, scen, level
  ref__<name> : LD matrices shown to the methods (float16); ref__TRUE is the LD
                that generated z (for reference / oracle runs)
Test loci come from blocks of the requested chromosomes (all blocks, including
those reserved for tuning are excluded via --exclude-tune).

Scenarios (--scenarios, comma separated)
  refs        paper setting: 1000G EUR LD generates z; shown: matched, EUR 200/100/50,
              FIN 99, AFR/EAS/AMR/SAS 200 (+ all train panels for combined-LD baselines)
  panel       synthetic EUR GWAS of 15,000 (mosaic); shown: matched, disjoint
              ancestry-matched panels m = 200 ... 10,000, and real 1000G EUR (503)
  imp_lo/mid/hi    imputation noise in 10/30/60% of variants (INFO ~ U(0.3, 0.9))
  flip_lo/mid/hi   allele flips in 0.5/2/5% of variants
  meta_lo/mid/hi   meta-analysis of 3 structured EUR cohorts, missingness 5/20/40%
  k_hi        6, 8 or 10 causal variants (outside the training prior)
  ncp_lo      weak signals, |ncp| ~ U(2, 4);  ncp_hi: strong, U(15, 30)
  null        no causal variant
  anc         the bank's own GWAS population (use with an AFR/EAS bank);
              shown: matched, matched-ancestry 200/100/50 panels, other ancestries
  size        same as refs but intended for banks with other block sizes
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mechanisms import draw_config, z_flips, z_imputation, z_meta, z_standard  # noqa: E402
from sim import psd_sqrt  # noqa: E402
from blocks import block_index, parse_chroms, block_chrom  # noqa: E402

BASE_K = (1, 2, 3, 4, 5)


def refs_from_bank(d, names):
    return {n: d["ref_" + n] for n in names if "ref_" + n in d.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--packs", default="")
    ap.add_argument("--chroms", default="1-22")
    ap.add_argument("--exclude-tune", type=int, default=10, help="skip blocks with index %% m == 0 (0 = keep all)")
    ap.add_argument("--tune-only", action="store_true", help="use ONLY the tuning blocks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--n-loci", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    blocks = [f for f in sorted(glob.glob(os.path.join(args.bank, "chr*_block*.npz")))
              if block_chrom(f) in parse_chroms(args.chroms)]
    if args.tune_only:
        blocks = [f for f in blocks if block_index(f) % args.exclude_tune == 0]
    elif args.exclude_tune:
        blocks = [f for f in blocks if block_index(f) % args.exclude_tune != 0]
    if not blocks:
        raise SystemExit("no blocks")
    print(f"{len(blocks)} candidate blocks", flush=True)

    for scen in args.scenarios.split(","):
        od = os.path.join(args.out, scen); os.makedirs(od, exist_ok=True)
        rng = np.random.default_rng([args.seed, sum(map(ord, scen))])
        need_pack = scen.startswith(("panel", "meta"))
        cand = [b for b in blocks if not need_pack or os.path.exists(os.path.join(args.packs, os.path.basename(b)))]
        picks = rng.choice(len(cand), size=args.n_loci, replace=len(cand) < args.n_loci)
        for i, bi in enumerate(picks):
            fn = os.path.join(od, f"locus{i:04d}.npz")
            if os.path.exists(fn):
                continue
            f = cand[bi]
            d = np.load(f, allow_pickle=True)
            R = d["R"].astype(np.float64); p = R.shape[0]; maf = d["maf"]
            k_choices, ncp_rng = BASE_K, (3.0, 15.0)
            if scen == "k_hi": k_choices = (6, 8, 10)
            if scen == "ncp_lo": ncp_rng = (2.0, 4.0)
            if scen == "ncp_hi": ncp_rng = (15.0, 30.0)
            if scen == "null": k_choices = (0,)
            gamma, ncp, n = draw_config(p, rng, k_choices, ncp_rng, (1e4, 1e6))
            shown, level = {}, 0.0
            train5 = refs_from_bank(d, ["eur200", "eur100", "eur50", "afr200", "eas200"])
            if scen in ("refs", "k_hi", "ncp_lo", "ncp_hi", "null", "size"):
                z = z_standard(R, psd_sqrt(R), ncp, rng)
                shown = refs_from_bank(d, ["eur200", "eur100", "eur50", "fin99", "afr200", "eas200", "amr200", "sas200"])
                if scen != "refs":
                    shown = refs_from_bank(d, ["eur100", "afr200"])
                shown["TRUE"] = d["R"]
                for k, v in train5.items():
                    shown.setdefault(k, v)
            elif scen == "anc":
                z = z_standard(R, psd_sqrt(R), ncp, rng)
                shown = {k[4:]: d[k] for k in d.files if k.startswith("ref_")}
                shown["TRUE"] = d["R"]
            elif scen == "panel":
                pk = np.load(os.path.join(args.packs, os.path.basename(f)))
                Rm = pk["R_mos"].astype(np.float64); maf = pk["maf_mos"]
                z = z_standard(Rm, pk["Rh_mos"].astype(np.float64), ncp, rng)
                shown = {k: pk[k] for k in pk.files if k.startswith("P_")}
                shown["TRUE"] = pk["R_mos"]; shown["kg_eur503"] = d["R"]
                for k, v in train5.items():
                    shown.setdefault(k, v)
            elif scen.startswith("imp"):
                level = {"imp_lo": 0.1, "imp_mid": 0.3, "imp_hi": 0.6}[scen]
                z, _ = z_imputation(R, psd_sqrt(R), ncp, rng, frac=level)
                shown = {"TRUE": d["R"], **refs_from_bank(d, ["eur200", "eur100"])}
                for k, v in train5.items():
                    shown.setdefault(k, v)
            elif scen.startswith("flip"):
                level = {"flip_lo": 0.005, "flip_mid": 0.02, "flip_hi": 0.05}[scen]
                z, _ = z_flips(z_standard(R, psd_sqrt(R), ncp, rng), rng, frac=level)
                shown = {"TRUE": d["R"], **refs_from_bank(d, ["eur200", "eur100"])}
                for k, v in train5.items():
                    shown.setdefault(k, v)
            elif scen.startswith("meta"):
                level = {"meta_lo": 0.05, "meta_mid": 0.2, "meta_hi": 0.4}[scen]
                pk = np.load(os.path.join(args.packs, os.path.basename(f)))
                z, _ = z_meta([pk[f"C{c}_R"] for c in range(3)],
                              [pk[f"C{c}_Rh"].astype(np.float64) for c in range(3)],
                              rng.dirichlet([2, 2, 2]), ncp, rng, miss=level)
                shown = {"kg_eur503": d["R"], "mos_eur15k": pk["R_mos"], **refs_from_bank(d, ["eur200", "eur100"])}
                for k, v in train5.items():
                    shown.setdefault(k, v)
            else:
                raise SystemExit(f"unknown scenario {scen}")
            out = dict(z=np.asarray(z, np.float32), gamma=gamma, n=np.float64(n), maf=np.asarray(maf, np.float32),
                       chrom=block_chrom(f), block=os.path.basename(f), scen=scen, level=level)
            for k, v in shown.items():
                out["ref__" + k] = np.asarray(v, dtype=np.float16)
            np.savez_compressed(fn, **out)
        print(f"{scen}: {args.n_loci} loci -> {od}", flush=True)


if __name__ == "__main__":
    main()
