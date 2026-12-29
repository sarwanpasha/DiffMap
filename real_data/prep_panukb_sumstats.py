#!/usr/bin/env python
"""prep_panukb_sumstats.py -- reduce one Pan-UKB flat file to the HapMap3+ variants of the
LD panels and to the per-ancestry columns needed by build_panukb.py (written as parquet)."""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import zarr

ANC = ["AFR", "CSA", "EAS", "EUR"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True); ap.add_argument("--ld-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    keys = []
    for anc in ANC:
        for p in glob.glob(os.path.join(a.ld_dir, anc, "chr_*")):
            c = int(p.split("chr_")[1])
            keys.append(c * 10 ** 10 + zarr.open_group(p, mode="r")["metadata/bp"][:].astype(np.int64))
    keys = np.unique(np.concatenate(keys))
    use = ["chr", "pos", "ref", "alt"] + [f"{k}_{x}" for x in ANC for k in ("beta", "se", "neglog10_pval", "low_confidence")]
    parts = []
    for ch in pd.read_csv(a.src, sep="\t", compression="gzip", usecols=lambda c: c in use, dtype={"chr": str},
                          chunksize=2_000_000, na_values=["NA"], low_memory=False):
        ch = ch[ch.chr.str.isdigit()].copy(); ch["chr"] = ch.chr.astype(int)
        ch = ch[np.isin(ch.chr.values.astype(np.int64) * 10 ** 10 + ch.pos.values.astype(np.int64), keys)]
        parts.append(ch)
    d = pd.concat(parts)
    d = d.rename(columns={f"neglog10_pval_{x}": f"nlp_{x}" for x in ANC} | {f"low_confidence_{x}": f"lc_{x}" for x in ANC})
    for x in ANC:
        for k in ("beta", "se", "nlp"):
            if f"{k}_{x}" not in d: d[f"{k}_{x}"] = np.nan
            d[f"{k}_{x}"] = pd.to_numeric(d[f"{k}_{x}"], errors="coerce")
        if f"lc_{x}" not in d: d[f"lc_{x}"] = False
        d[f"lc_{x}"] = d[f"lc_{x}"].astype(str).str.lower().eq("true")
    os.makedirs(a.out, exist_ok=True)
    d.to_parquet(os.path.join(a.out, a.name + ".parquet"), index=False)
    print(a.name, len(d), {x: int((d[f"nlp_{x}"] >= 7.3).sum()) for x in ANC}, flush=True)


if __name__ == "__main__":
    main()
