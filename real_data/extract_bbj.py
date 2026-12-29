#!/usr/bin/env python
"""
extract_bbj.py -- Biobank Japan in-sample-LD SuSiE fine-mapping (Kanai et al. 2021,
NBDC hum0197.v5) -> region .npz files in the format used by build_loci_multi_ref.py.

Input: hum0197.v5.finemap.<TRAIT>.v*.zip files, each holding
BBJ.<TRAIT>.Kanai2021.SuSiE.tsv.gz with columns chromosome, position (hg19), allele1,
allele2 (effect allele), rsid, af_allele2, beta_marginal, se_marginal, region, pip, cs_id.
For every region with a confident gold signal (pip > 0.9 inside a credible set)
one .npz is written to <out>/<trait>_regions/.
"""
import argparse
import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd

COLS = ["chromosome", "position", "allele1", "allele2", "rsid", "af_allele2", "beta_marginal",
        "se_marginal", "region", "pip", "cs_id"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="directory with the BBJ zip files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--traits", default="", help="comma list (default: all)")
    ap.add_argument("--min-snps", type=int, default=100)
    args = ap.parse_args()
    want = set(t for t in args.traits.split(",") if t)
    print(f"{'trait':10s}{'regions':>9s}{'conf>0.9':>9s}{'testReg':>9s}", flush=True)
    for zf in sorted(glob.glob(os.path.join(args.src, "hum0197.v5.finemap.*.zip"))):
        trait = os.path.basename(zf).split(".finemap.")[1].split(".v")[0]
        if want and trait not in want:
            continue
        out = os.path.join(args.out, trait.lower() + "_regions")
        if os.path.isdir(out) and os.listdir(out):
            continue                                         # already extracted
        try:
            with zipfile.ZipFile(zf) as z:
                names = [n for n in z.namelist() if n.endswith("SuSiE.tsv.gz")]
                if not names:
                    print(f"{trait}: no SuSiE file", flush=True); continue
                df = pd.read_csv(io.BytesIO(z.read(names[0])), sep="\t", compression="gzip", usecols=COLS)
        except zipfile.BadZipFile:
            print(f"{trait}: bad zip, skipped", flush=True); continue
        df = df[df.chromosome.astype(str).isin([str(i) for i in range(1, 23)])].copy()
        df["chromosome"] = df.chromosome.astype(int)
        df["z"] = df.beta_marginal / df.se_marginal
        df["maf"] = np.minimum(df.af_allele2, 1 - df.af_allele2)
        conf = df[(df.pip > 0.9) & (df.cs_id > 0)]
        os.makedirs(out, exist_ok=True)
        written = 0
        for rg in sorted(conf.region.unique()):
            g = df[df.region == rg].sort_values("position")
            g = g[np.isfinite(g.z)]
            if len(g) < args.min_snps:
                continue
            np.savez(os.path.join(out, str(rg).replace(":", "_").replace("-", "_") + ".npz"),
                     rsid=g.rsid.values.astype(str), chrom=g.chromosome.values.astype(np.int64),
                     pos=g.position.values.astype(np.int64), a1=g.allele1.values.astype(str),
                     a2=g.allele2.values.astype(str), maf=g.maf.values.astype(float), z=g.z.values.astype(float),
                     gold_pip=g.pip.values.astype(float), gold_cs=g.cs_id.values.astype(np.int64), region=str(rg))
            written += 1
        print(f"{trait:10s}{df.region.nunique():9d}{len(conf):9d}{written:9d}", flush=True)


if __name__ == "__main__":
    main()
