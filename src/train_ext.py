#!/usr/bin/env python
"""
train_ext.py -- DiffMap training (all model variants).

Model variants (--mode, --matched-prob, --ext-*):
  main      : diffusion training, diverse references (paper recipe) with the
              broadened causal prior below
  oneshot   : SAME network and simulations, but no diffusion: every coordinate is
              always masked (t = 1), i.e. a direct PIP regressor
  matched   : diffusion, but only the matched LD is ever shown (--matched-prob 1);
              isolates the effect of reference diversity
  ext       : main + the explicit mismatch mechanisms of mechanisms.py
              (finite ancestry-matched panels, imputation noise, allele flips,
              heterogeneous meta-analysis)

Prior over training loci (this is the prior under which the PIPs are posterior probabilities):
  block  ~ uniform over training blocks (chromosome fold, tuning blocks excluded)
  k      ~ uniform over --k-choices (default 0..5 causal variants)
  causal ~ uniform without replacement over the p variants
  ncp_j  ~ U(--ncp-min, --ncp-max) with a random sign   (ncp = sqrt(n) beta)
  n      ~ log-uniform(--n-min, --n-max)
  shown LD: matched with prob --matched-prob, otherwise uniform over --train-refs
  z      ~ N(R ncp, R)  (+ mechanisms for the ext model)
Loss: absorbing-diffusion bound, BCE on masked coordinates weighted 1/t.
"""
import argparse
import glob
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mechanisms import draw_config, z_flips, z_imputation, z_meta, z_standard  # noqa: E402
from model import MASK, DiffMap, count_parameters  # noqa: E402
from sim import psd_sqrt  # noqa: E402


def block_index(fn):
    return int(os.path.basename(fn).split("block")[1].split(".")[0])


def block_chrom(fn):
    return int(os.path.basename(fn).split("_")[0][3:])


def parse_chroms(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return set(out)


def select_blocks(bank, chroms, tune_mod, role):
    """role 'train': blocks on 'chroms' with index % tune_mod != 0;
    role 'tune': blocks on 'chroms' with index % tune_mod == 0; role 'test': all blocks on 'chroms'."""
    fs = [f for f in sorted(glob.glob(os.path.join(bank, "chr*_block*.npz"))) if block_chrom(f) in chroms]
    if role == "train":
        return [f for f in fs if block_index(f) % tune_mod != 0]
    if role == "tune":
        return [f for f in fs if block_index(f) % tune_mod == 0]
    return fs


class Stream(IterableDataset):
    def __init__(self, files, a, packs):
        self.files, self.a, self.packs = files, a, packs
        self.refs = [r for r in a.train_refs.split(",") if r]
        self.k_choices = tuple(int(x) for x in a.k_choices.split(","))

    def _load(self, cache, f):
        if f in cache:
            cache.move_to_end(f); return cache[f]
        d = np.load(f, allow_pickle=True)
        R = d["R"].astype(np.float64)
        e = dict(R=R, Rh=psd_sqrt(R), maf=d["maf"].astype(np.float32),
                 refs={r: d["ref_" + r].astype(np.float32) for r in self.refs})
        if self.packs:
            pk = np.load(os.path.join(self.packs, os.path.basename(f)))
            e["mos"] = {k: pk[k].astype(np.float32) for k in pk.files}
        cache[f] = e
        if len(cache) > self.a.cache_size:
            cache.popitem(last=False)
        return e

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng([self.a.seed, wid, int(time.time())])
        cache = OrderedDict(); a = self.a
        while True:
            b = self._load(cache, self.files[rng.integers(len(self.files))])
            p = b["R"].shape[0]
            gamma, ncp, n = draw_config(p, rng, self.k_choices, (a.ncp_min, a.ncp_max), (a.n_min, a.n_max))
            u = rng.random()
            if "mos" in b and u < a.p_mosaic:                     # finite ancestry-matched panel world
                M = b["mos"]
                z = z_standard(M["R_mos"], M["Rh_mos"], ncp, rng); maf = M["maf_mos"]
                opts = ["R_mos"] + [k for k in M if k.startswith("P_")]
                pick = opts[rng.integers(len(opts))] if rng.random() > a.matched_prob else "R_mos"
                Rshow = M[pick]
            elif "mos" in b and u < a.p_mosaic + a.p_meta:        # heterogeneous meta-analysis world
                M = b["mos"]
                z, _ = z_meta([M["C0_R"], M["C1_R"], M["C2_R"]], [M["C0_Rh"], M["C1_Rh"], M["C2_Rh"]],
                              rng.dirichlet([2, 2, 2]), ncp, rng, miss=rng.uniform(0, 0.4))
                maf = b["maf"]
                Rshow = [b["R"].astype(np.float32), M["R_mos"]] + [b["refs"][r] for r in self.refs]
                Rshow = Rshow[rng.integers(len(Rshow))]
            else:                                                 # 1000G reference-panel world (paper)
                maf = b["maf"]
                if rng.random() < a.p_imp:
                    z, _ = z_imputation(b["R"], b["Rh"], ncp, rng, frac=rng.uniform(0.05, 0.5))
                else:
                    z = z_standard(b["R"], b["Rh"], ncp, rng)
                if rng.random() < a.matched_prob or not self.refs:
                    Rshow = b["R"].astype(np.float32)
                else:
                    Rshow = b["refs"][self.refs[rng.integers(len(self.refs))]]
            if rng.random() < a.p_flip:
                z, _ = z_flips(z, rng, frac=rng.uniform(0.002, 0.05))
            yield (torch.from_numpy(z.astype(np.float32)), torch.from_numpy(gamma.astype(np.int64)),
                   torch.from_numpy(np.asarray(maf, np.float32)), torch.from_numpy(np.asarray(Rshow, np.float32)),
                   torch.tensor(n, dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--packs", default="", help="mosaic packs (make_packs.py); needed for --p-mosaic/--p-meta > 0")
    ap.add_argument("--chroms", required=True, help="training chromosomes, e.g. 1,3,5,...")
    ap.add_argument("--tune-mod", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["diffusion", "oneshot"], default="diffusion")
    ap.add_argument("--train-refs", default="eur200,eur100,eur50,afr200,eas200")
    ap.add_argument("--matched-prob", type=float, default=0.2)
    ap.add_argument("--p-mosaic", type=float, default=0.0)
    ap.add_argument("--p-meta", type=float, default=0.0)
    ap.add_argument("--p-imp", type=float, default=0.0)
    ap.add_argument("--p-flip", type=float, default=0.0)
    ap.add_argument("--k-choices", default="0,1,2,3,4,5")
    ap.add_argument("--ncp-min", type=float, default=3.0)
    ap.add_argument("--ncp-max", type=float, default=15.0)
    ap.add_argument("--n-min", type=float, default=1e4)
    ap.add_argument("--n-max", type=float, default=1e6)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--t-min", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda" and torch.cuda.is_bf16_supported()

    files = select_blocks(args.bank, parse_chroms(args.chroms), args.tune_mod, "train")
    ps = {}
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            ps.setdefault(d["maf"].shape[0], []).append(f)
    p_mode = max(ps, key=lambda k: len(ps[k])); files = ps[p_mode]
    if args.packs:
        files = [f for f in files if os.path.exists(os.path.join(args.packs, os.path.basename(f)))]
    print(f"device {dev} amp {amp} | {len(files)} training blocks p={p_mode} | args {vars(args)}", flush=True)
    with open(os.path.join(args.out, "train_blocks.txt"), "w") as fh:
        fh.write("\n".join(os.path.basename(f) for f in files))

    dl = DataLoader(Stream(files, args, args.packs or None), batch_size=args.batch_size,
                    num_workers=args.workers, pin_memory=dev == "cuda", persistent_workers=True, prefetch_factor=4)
    model = DiffMap(args.d, args.heads, args.layers).to(dev)
    print(f"params {count_parameters(model) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    save = lambda step, name: torch.save({"model": model.state_dict(), "args": vars(args), "step": step},
                                         os.path.join(args.out, name))
    model.train(); step, t0 = 0, time.time()
    for z, gamma, maf, R, n in dl:
        z, gamma, maf, R, n = (x.to(dev, non_blocking=True) for x in (z, gamma, maf, R, n))
        B, P = gamma.shape
        if args.mode == "oneshot":
            t = torch.ones(B, device=dev); mask = torch.ones(B, P, dtype=torch.bool, device=dev)
        else:
            t = args.t_min + (1 - args.t_min) * torch.rand(B, device=dev)
            mask = torch.rand(B, P, device=dev) < t[:, None]
            mask[torch.arange(B, device=dev), torch.randint(0, P, (B,), device=dev)] = True
        g = torch.where(mask, torch.full_like(gamma, MASK), gamma)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(z, g, maf, R, t, n)
        bce = F.binary_cross_entropy_with_logits(logits.float(), gamma.float(), reduction="none")
        loss = ((bce * mask).sum(1) / (t * P)).mean()
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); continue
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % args.log_every == 0:
            with torch.no_grad():
                pr = torch.sigmoid(logits.float()); c = mask & (gamma == 1); nc = mask & (gamma == 0)
            print(f"step {step} loss {loss.item():.4f} P(causal)~{pr[c].mean().item() if c.any() else float('nan'):.3f} "
                  f"P(non)~{pr[nc].mean().item():.4f} {step / (time.time() - t0):.1f} it/s", flush=True)
        if step % args.save_every == 0:
            save(step, f"step{step}.pt")
        if step >= args.steps:
            break
    save(step, "final.pt")
    print("done", os.path.join(args.out, "final.pt"), flush=True)


if __name__ == "__main__":
    main()
