"""blocks.py -- helpers for bank block file names (no torch dependency)."""
import os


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
