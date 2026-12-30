"""Two algorithms on one environment, each tuned independently, winners compared.

For every environment that has two algorithms in a collection (RL-1: all 21; RL-2: 9 of 10), every pair of search
sizes k1 >= k2 in {4, 8, 16} and every n in {1, 3, 5}: the FIRST algorithm is tuned by best of k1 on n seeds, the
SECOND by best of k2 on n seeds (independent draws and independent seed permutations), and the two winners are
compared by their naive (search-time), fresh, pooled and oracle-deflated scores; truth = held-out means (rev8_common).
Cells are keyed "<orient>|k1|k2|n". Orientation AB: first = A, the alphabetically first algorithm of the environment;
BA: first = B. With k1 = k2 the two orientations are mirror images and only AB is stored; with k1 > k2 both are
stored: the first algorithm is the one "tuned more" (the favoured method), the second the baseline.

Layouts: RL-1 (5 non-truth, 5 truth seeds), RL-2 (20, 30), and RL-1b = RL-1 with 6 non-truth and 4 truth seeds, which
gives fresh seeds at n = 3 on RL-1 at the price of a noisier truth (a sensitivity layout).

Run:  python -I pilots/rev8_pairs.py RL-2 [R]
Writes pilots/out/rev8_pairs_<layout>.json and .log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6, rev8_common as c8

LAYOUT = sys.argv[1] if len(sys.argv) > 1 else "RL-2"
R = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
COLL = "RL-1" if LAYOUT.startswith("RL-1") else "RL-2"
NPOOL = 6 if LAYOUT == "RL-1b" else c8.NPOOL[COLL]
SEED = {"RL-1": 81, "RL-2": 82, "RL-1b": 83}[LAYOUT]
OUT = "pilots/out/rev8_pairs_" + LAYOUT.replace("-", "").lower()


def main():
    log = c6.Log(OUT + ".log"); t0 = time.time()
    L = c6.load(COLL); envs = {}
    for i, (name, env, Y) in enumerate(L): envs.setdefault(env, []).append((c6.algo_of(COLL, name), name, i, Y))
    pairs = {e: sorted(v) for e, v in envs.items() if len(v) == 2}
    assert all(len(v) <= 2 for v in envs.values())
    log(f"{LAYOUT}: {len(L)} landscapes, {len(envs)} environments, {len(pairs)} with two algorithms; R = {R}; non-truth seeds {NPOOL}, truth seeds {L[0][2].shape[1] - NPOOL}")
    log("single-algorithm environments:", [e for e, v in envs.items() if len(v) == 1])
    res = {"layout": LAYOUT, "R": R, "npool": NPOOL, "ks": c8.KS, "ns": c8.NS, "margins": c8.MARGINS, "pairs": {}}
    for e, ((algA, nameA, iA, YA), (algB, nameB, iB, YB)) in sorted(pairs.items()):
        ua, ub = c8.units(YA), c8.units(YB); tol = max(c8.tol_of(YA), c8.tol_of(YB))
        gA, _ = c8.simulate(YA, R, np.random.default_rng([SEED, iA, 1]), NPOOL)
        gB, _ = c8.simulate(YB, R, np.random.default_rng([SEED, iB, 1]), NPOOL)
        rng = np.random.default_rng([SEED, iA, iB, 2]); s_unit = c8.pair_unit(ua, ub, "s_top")
        cells = {}
        for n in c8.NS:
            for k1 in c8.KS:
                for k2 in c8.KS:
                    if k2 > k1: continue
                    cells[f"AB|{k1}|{k2}|{n}"] = c8.compare(gA[0][(k1, n)], gB[0][(k2, n)], n, n, tol, s_unit, rng)
                    if k1 > k2: cells[f"BA|{k1}|{k2}|{n}"] = c8.compare(gB[0][(k1, n)], gA[0][(k2, n)], n, n, tol, s_unit, rng)
        res["pairs"][e] = {"A": nameA, "B": nameB, "algA": algA, "algB": algB, "units_A": ua, "units_B": ub,
                           "s_top_pair": s_unit, "s_pool_pair": c8.pair_unit(ua, ub, "s_pool"), "cells": cells}
        c = cells["AB|16|16|3"]
        log(f"  {e:30s} {algA} vs {algB}  16v16 n=3: infl A {c['infl_a'][0] / ua['s_pool']:.3f} B {c['infl_b'][0] / ub['s_pool']:.3f} pooled SDs; "
            f"flip naive {c['flip_naive'][0]:.3f} ({c['flip_naive'][1]:.3f}) defl {c['flip_defl'][0]:.3f}"
            + (f" fresh {c['flip_fresh'][0]:.3f} pooled {c['flip_pooled'][0]:.3f}" if "flip_fresh" in c else "")
            + f" floor {c['floor'][0]:.3f}; sig naive {c['sig_naive'][0]:.3f} wrong {c['sigwrong_naive'][0]:.4f}   [{time.time() - t0:.0f}s]")
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"))
    log(f"wrote {OUT}.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
