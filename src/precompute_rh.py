#!/usr/bin/env python
"""precompute_rh.py -- PSD square roots of the LD matrices of a bank (float32 .npy per block),
used by train_var.py to simulate z-scores for large loci without an eigendecomposition per batch."""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from sim import psd_sqrt  # noqa: E402


def work(job):
    f, out = job
    of = os.path.join(out, os.path.basename(f).replace(".npz", ".npy"))
    if not os.path.exists(of):
        R = np.load(f, allow_pickle=True)["R"]
        np.save(of + ".tmp.npy", psd_sqrt(R).astype(np.float32)); os.replace(of + ".tmp.npy", of)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(f, a.out) for f in sorted(glob.glob(os.path.join(a.bank, "chr*_block*.npz")))]
    with Pool(a.workers) as p:
        print(sum(p.imap_unordered(work, jobs)), "blocks ->", a.out, flush=True)
