"""The same algorithm against itself (a clean null).

Two independent random searches on ONE landscape: disjoint draws of configurations (two random searches of a
continuous space never share a configuration), each search with its own ordering of the non-truth seeds, common
truth seeds. Search A is best of kA on n seeds and search B best of kB on n seeds, kA >= kB. Nothing but the search
size distinguishes "method A" from "method B", so
  * with kA = kB the two procedures are identical and every "significant difference" is a false positive at the level
    of the claim "A is the better method";
  * with kA > kB the true difference between the two winners (held-out means) is the genuine gain from searching
    more, and what the reported difference shows beyond it is inflation.

Run:  python -I pilots/rev8_null.py RL-2 [R]
Writes pilots/out/rev8_null_<collection>.json and .log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6, rev8_common as c8

COLL = sys.argv[1] if len(sys.argv) > 1 else "RL-2"
R = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
SEED = {"RL-1": 84, "RL-2": 85}[COLL]
OUT = "pilots/out/rev8_null_" + COLL.replace("-", "").lower()
COMBOS = [(4, 4), (8, 8), (16, 16), (8, 4), (16, 8), (16, 4)]


def main():
    log = c6.Log(OUT + ".log"); t0 = time.time(); L = c6.load(COLL); npool = c8.NPOOL[COLL]
    log(f"{COLL}: {len(L)} landscapes; R = {R}; non-truth seeds {npool}, truth seeds {L[0][2].shape[1] - npool}")
    res = {"coll": COLL, "R": R, "npool": npool, "combos": COMBOS, "ns": c8.NS, "margins": c8.MARGINS, "landscapes": {}}
    for i, (name, env, Y) in enumerate(L):
        u = c8.units(Y); tol = c8.tol_of(Y)
        g, _ = c8.simulate(Y, R, np.random.default_rng([SEED, i, 1]), npool, n_groups=2)
        rng = np.random.default_rng([SEED, i, 2]); cells = {}
        for n in c8.NS:
            for kA, kB in COMBOS:
                cells[f"{kA}|{kB}|{n}"] = c8.compare(g[0][(kA, n)], g[1][(kB, n)], n, n, tol, u["s_top"], rng)
        res["landscapes"][name] = {"env": env, "algo": c6.algo_of(COLL, name), "units": u, "cells": cells}
        a, b = cells["16|16|3"], cells["16|4|3"]
        log(f"  {name:34s} 16v16 n=3: sig naive {a['sig_naive'][0]:.3f} ({a['sig_naive'][1]:.3f})" + (f" fresh {a['sig_fresh'][0]:.3f}" if "sig_fresh" in a else "")
            + f" | 16v4: reported gap {b['d_naive'][0] / u['s_pool']:.3f} true {b['d_true'][0] / u['s_pool']:.3f} pooled SDs; win naive {b['win_naive'][0]:.3f} true {b['win_true'][0]:.3f}; sigA naive {b['sigA_naive'][0]:.3f}   [{time.time() - t0:.0f}s]")
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"))
    log(f"wrote {OUT}.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
