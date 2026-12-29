#!/usr/bin/env python
"""
train_var.py -- DiffMap-var: fine-tune a DiffMap-ext checkpoint on loci of VARIABLE size
(200 to 5,000 variants), addressing the locus-size limitation.

Every batch has one locus size p:
  with prob --p-1k : p ~ U{200..1000}, a contiguous window of a 1,000-SNP block of the main
                     bank, with all mismatch mechanisms of the ext model (train_ext.py);
  with prob --p-2k : p ~ U{1000..2000}, window of a 2,000-SNP block;
  otherwise        : p ~ U{2000..5000}, window of a 5,000-SNP block.
z-scores are simulated on the full block (causal variants inside the window) and then
cropped, which gives exactly z_window ~ N(R_window ncp, R_window). The batch size shrinks
with p so that memory stays bounded. Chromosome folds are respected for every bank.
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
from blocks import block_chrom, block_index, parse_chroms  # noqa: E402
from mechanisms import draw_config, z_flips, z_imputation, z_meta, z_standard  # noqa: E402
from model import MASK, DiffMap, count_parameters  # noqa: E402
from sim import psd_sqrt  # noqa: E402

REFS1K = ["eur200", "eur100", "eur50", "afr200", "eas200"]


class VarStream(IterableDataset):
    def __init__(self, a, f1k, f2k, f5k):
        self.a, self.f1k, self.f2k, self.f5k = a, f1k, f2k, f5k
        self.kc = tuple(int(x) for x in a.k_choices.split(","))

    def load1k(self, cache, f):
        if f in cache:
            cache.move_to_end(f); return cache[f]
        d = np.load(f, allow_pickle=True); R = d["R"].astype(np.float64)
        e = dict(R=R, Rh=psd_sqrt(R), maf=d["maf"].astype(np.float32),
                 refs={r: d["ref_" + r].astype(np.float32) for r in REFS1K})
        pk = np.load(os.path.join(self.a.packs, os.path.basename(f)))
        e["mos"] = {k: pk[k].astype(np.float32) for k in pk.files}
        cache[f] = e
        if len(cache) > 12:
            cache.popitem(last=False)
        return e

    def loadbig(self, cache, f, rh_dir):
        if f in cache:
            cache.move_to_end(f); return cache[f]
        d = np.load(f, allow_pickle=True)
        e = dict(R=d["R"].astype(np.float32), Rh=np.load(os.path.join(rh_dir, os.path.basename(f).replace(".npz", ".npy"))),
                 maf=d["maf"].astype(np.float32),
                 refs={k[4:]: d[k].astype(np.float32) for k in d.files if k.startswith("ref_")})
        cache[f] = e
        if len(cache) > 2:
            cache.popitem(last=False)
        return e

    def one1k(self, b, p, rng):
        a = self.a; P = b["R"].shape[0]; s = int(rng.integers(0, P - p + 1)); w = slice(s, s + p)
        gamma, ncp_c, n = draw_config(p, rng, self.kc, (a.ncp_min, a.ncp_max), (a.n_min, a.n_max))
        ncp = np.zeros(P); ncp[w] = ncp_c
        u = rng.random(); M = b["mos"]
        if u < 0.25:
            z = z_standard(M["R_mos"], M["Rh_mos"], ncp, rng); maf = M["maf_mos"]
            opts = ["R_mos"] + [k for k in M if k.startswith("P_")]
            Rs = M[opts[rng.integers(len(opts))] if rng.random() > a.matched_prob else "R_mos"]
        elif u < 0.35:
            z, _ = z_meta([M["C0_R"], M["C1_R"], M["C2_R"]], [M["C0_Rh"], M["C1_Rh"], M["C2_Rh"]],
                          rng.dirichlet([2, 2, 2]), ncp, rng, miss=rng.uniform(0, 0.4))
            maf = b["maf"]; opts = [b["R"].astype(np.float32), M["R_mos"]] + [b["refs"][r] for r in REFS1K]
            Rs = opts[rng.integers(len(opts))]
        else:
            maf = b["maf"]
            if rng.random() < 0.15:
                z, _ = z_imputation(b["R"], b["Rh"], ncp, rng, frac=rng.uniform(0.05, 0.5))
            else:
                z = z_standard(b["R"], b["Rh"], ncp, rng)
            Rs = b["R"].astype(np.float32) if rng.random() < a.matched_prob else b["refs"][REFS1K[rng.integers(5)]]
        if rng.random() < 0.1:
            z, _ = z_flips(z, rng, frac=rng.uniform(0.002, 0.05))
        return z[w].astype(np.float32), gamma.astype(np.int64), np.asarray(maf[w], np.float32), np.ascontiguousarray(Rs[w, w], dtype=np.float32), n

    def onebig(self, b, p, rng):
        a = self.a; P = b["R"].shape[0]; s = int(rng.integers(0, P - p + 1)); w = slice(s, s + p)
        gamma, ncp_c, n = draw_config(p, rng, self.kc, (a.ncp_min, a.ncp_max), (a.n_min, a.n_max))
        ncp = np.zeros(P, dtype=np.float32); ncp[w] = ncp_c
        z = b["R"] @ ncp + b["Rh"] @ rng.standard_normal(P).astype(np.float32)
        if rng.random() < 0.1:
            z, _ = z_flips(z, rng, frac=rng.uniform(0.002, 0.05))
        names = list(b["refs"])
        Rs = b["R"] if (rng.random() < a.matched_prob or not names) else b["refs"][names[rng.integers(len(names))]]
        return z[w].astype(np.float32), gamma.astype(np.int64), b["maf"][w], np.ascontiguousarray(Rs[w, w], dtype=np.float32), n

    def __iter__(self):
        info = torch.utils.data.get_worker_info(); wid = info.id if info is not None else 0
        rng = np.random.default_rng([self.a.seed, wid, int(time.time())]); a = self.a
        c1, c2, c5 = OrderedDict(), OrderedDict(), OrderedDict()
        while True:
            u = rng.random()
            if u < a.p_1k:
                p = int(rng.integers(200, 1001))
                items = [self.one1k(self.load1k(c1, self.f1k[rng.integers(len(self.f1k))]), p, rng) for _ in range(a.batch_size)]
            elif u < a.p_1k + a.p_2k:
                p = int(rng.integers(1000, 2001))
                items = [self.onebig(self.loadbig(c2, self.f2k[rng.integers(len(self.f2k))], a.rh2k), p, rng) for _ in range(2)]
            else:
                p = int(rng.integers(2000, 5001))
                items = [self.onebig(self.loadbig(c5, self.f5k[rng.integers(len(self.f5k))], a.rh5k), p, rng)]
            yield tuple(torch.from_numpy(np.stack([np.asarray(it[j]) for it in items])) for j in range(4)) + \
                (torch.tensor([it[4] for it in items], dtype=torch.float32),)


def fold(bank, chroms, full_p):
    fs = [f for f in sorted(glob.glob(os.path.join(bank, "chr*_block*.npz"))) if block_chrom(f) in chroms]
    out = []
    for f in fs:
        with np.load(f, allow_pickle=True) as d:
            if d["maf"].shape[0] == full_p:
                out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True); ap.add_argument("--packs", required=True)
    ap.add_argument("--bank2k", required=True); ap.add_argument("--rh2k", required=True)
    ap.add_argument("--bank5k", required=True); ap.add_argument("--rh5k", required=True)
    ap.add_argument("--chroms", required=True); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--p-1k", type=float, default=0.6); ap.add_argument("--p-2k", type=float, default=0.25)
    ap.add_argument("--matched-prob", type=float, default=0.2)
    ap.add_argument("--k-choices", default="0,1,2,3,4,5")
    ap.add_argument("--ncp-min", type=float, default=3.0); ap.add_argument("--ncp-max", type=float, default=15.0)
    ap.add_argument("--n-min", type=float, default=1e4); ap.add_argument("--n-max", type=float, default=1e6)
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--t-min", type=float, default=0.02); ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=5000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; amp = dev == "cuda" and torch.cuda.is_bf16_supported()
    ch = parse_chroms(args.chroms)
    f1k = [f for f in fold(args.bank, ch, 1000) if block_index(f) % 10 != 0 and os.path.exists(os.path.join(args.packs, os.path.basename(f)))]
    f2k, f5k = fold(args.bank2k, ch, 2000), fold(args.bank5k, ch, 5000)
    print(f"device {dev} amp {amp} | blocks 1k {len(f1k)} 2k {len(f2k)} 5k {len(f5k)} | {vars(args)}", flush=True)
    ck = torch.load(args.init, map_location="cpu", weights_only=False); ia = ck["args"]
    model = DiffMap(ia["d"], ia["heads"], ia["layers"]).to(dev); model.load_state_dict(ck["model"])
    print(f"params {count_parameters(model) / 1e6:.2f}M (init {args.init})", flush=True)
    dl = DataLoader(VarStream(args, f1k, f2k, f5k), batch_size=None, num_workers=args.workers,
                    pin_memory=dev == "cuda", persistent_workers=True, prefetch_factor=2)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    sargs = dict(ia); sargs.update(var_args=vars(args))
    save = lambda step, name: torch.save({"model": model.state_dict(), "args": sargs, "step": step}, os.path.join(args.out, name))
    model.train(); step, oom, t0 = 0, 0, time.time()
    for z, gamma, maf, R, n in dl:
        try:
            z, gamma, maf, R, n = (x.to(dev, non_blocking=True) for x in (z, gamma, maf, R, n))
            B, P = gamma.shape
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
        except torch.OutOfMemoryError:
            oom += 1; opt.zero_grad(set_to_none=True); del z, gamma, maf, R, n
            torch.cuda.empty_cache(); continue
        if step % args.log_every == 0:
            print(f"step {step} p {P} loss {loss.item():.4f} {step / (time.time() - t0):.2f} it/s oom {oom}", flush=True)
        if step % args.save_every == 0:
            save(step, f"step{step}.pt")
        if step >= args.steps:
            break
    save(step, "final.pt"); print("done", os.path.join(args.out, "final.pt"), "oom", oom, flush=True)


if __name__ == "__main__":
    main()
