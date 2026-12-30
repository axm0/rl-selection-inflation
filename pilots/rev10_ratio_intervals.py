"""Environment-resampled intervals of the ratio "formula's median / measured median" (Section 3.2:
"ranges ... between 0.6 and 1.6").

Reads only
pilots/out/rev7_inflation_rl12.json (the per-landscape measured and formula values behind Table 2). For each
collection and each of the six cells (best of 4, 8, 16 on 3 and 5 seeds), whole environments are resampled with
replacement B times; in each resample the ratio of the median formula value to the median measured value over the
resampled landscapes is recomputed; the interval is the 2.5th to 97.5th percentile. Seeded; no data needed.

Run:  python -I pilots/rev10_ratio_intervals.py      (writes pilots/out/rev10_ratio_intervals.{json,log}; a few seconds)
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json
import numpy as np

SRC = "pilots/out/rev7_inflation_rl12.json"; OUT = "pilots/out/rev10_ratio_intervals"; B = 10000; SEED = 1001
CELLS = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]
_lines = []


def log(s=""): print(s); _lines.append(s)


def main():
    PL = json.load(open(SRC))["per_landscape"]; rng = np.random.default_rng(SEED); res = {"source": SRC, "B": B, "seed": SEED, "cells": {}}
    log(f"rev10_ratio_intervals.py  numpy {np.__version__}; {B} resamples of whole environments per cell; seed {SEED}; source {SRC}")
    log("\n| Collection | Search | Seeds | formula median / measured median | 95% interval, environments resampled |\n|---|---|---|---|---|")
    for coll in ("RL-1", "RL-2"):
        L = PL[coll]; envs = sorted({r["env"] for r in L}); idx = [np.array([i for i, r in enumerate(L) if r["env"] == e]) for e in envs]
        for k, n in CELLS:
            m = np.array([r["cells"][f"k{k}_n{n}"]["meas"] for r in L]); f = np.array([r["cells"][f"k{k}_n{n}"]["formula"] for r in L]); bs = np.empty(B)
            for b in range(B):
                ii = np.concatenate([idx[j] for j in rng.integers(0, len(envs), len(envs))]); bs[b] = np.median(f[ii]) / np.median(m[ii])
            lo, hi = np.percentile(bs, [2.5, 97.5]); point = float(np.median(f) / np.median(m))
            res["cells"][f"{coll}|k{k}_n{n}"] = {"ratio": point, "lo": float(lo), "hi": float(hi), "environments": len(envs), "landscapes": len(L)}
            log(f"| {coll} | best of {k} | {n} | {point:.2f} | [{lo:.2f}, {hi:.2f}] |")
    los = [c["lo"] for c in res["cells"].values()]; his = [c["hi"] for c in res["cells"].values()]; pts = [c["ratio"] for c in res["cells"].values()]
    res["range"] = {"ratio": [min(pts), max(pts)], "lowest_interval_end": min(los), "highest_interval_end": max(his)}
    log(f"\nover the twelve cells: ratios {min(pts):.2f} to {max(pts):.2f}; interval ends from {min(los):.2f} to {max(his):.2f}")
    json.dump(res, open(OUT + ".json", "w"), indent=1); open(OUT + ".log", "w").write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
