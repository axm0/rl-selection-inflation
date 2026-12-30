"""The pair comparisons of rev8_pairs.py with exact ties kept as their own outcome.

An extended COPY of pilots/rev8_pairs.py (that file, rev8_common.py and their outputs are not edited). rev8_pairs.py
draws a random sign when two reported scores are exactly equal, so every tie is charged as half a wrong ranking
(found in an internal check). Here nothing is drawn: each comparison of two winners falls in exactly one of

  tie       the two REPORTED scores are equal (within 1e-9 of the pair's range): no ranking is reported
  wrong     the reported scores differ, the truths differ, and the two differences have opposite signs
  right     the reported scores differ, the truths differ, and the two differences have the same sign
  truthtie  the reported scores differ and the two TRUTHS are equal (neither right nor wrong; rare)

for the search-time report (naive), the fresh-seed report (fresh) and the pooled report, in every cell of
rev8_pairs.py ("<orient>|k1|k2|n"; the first algorithm is tuned by best of k1, the second by best of k2).
Also stored per report: ahead (first algorithm strictly ahead), behind, falsewin (first strictly ahead in the report
and strictly behind in truth) and falseloss; and for the truth: true_ahead, true_behind, tie_true.

The searches use the generators of rev8_pairs.py (same seeds, same calls into rev8_common.simulate), so the winners
are the same repetitions as in pilots/out/rev8_pairs_<layout>.json: `tie_<report>` and `tie_true` must reproduce the
saved values exactly, and the saved coin-flip rate must equal wrong + (tie + truthtie) / 2 up to the coin's own
Monte Carlo error. Both are checked at the end and written to the log.

Monte Carlo error: every share is stored as [mean, mcse], the standard error from 20 batch means (rev8_common.bm),
with R = 100,000 repetitions per cell. The binomial bound is sqrt(p (1 - p) / R) <= 0.0016.

Run:  python -I pilots/rev8b_ties.py RL-2 [R]
Writes pilots/out/rev8b_ties_<layout>.json and .log. CPU only.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6, rev8_common as c8

LAYOUT = sys.argv[1] if len(sys.argv) > 1 else "RL-2"
R = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
COLL = "RL-1" if LAYOUT.startswith("RL-1") else "RL-2"
NPOOL = 6 if LAYOUT == "RL-1b" else c8.NPOOL[COLL]
SEED = {"RL-1": 81, "RL-2": 82, "RL-1b": 83}[LAYOUT]                      # the seeds of rev8_pairs.py
OUT = "pilots/out/rev8b_ties_" + LAYOUT.replace("-", "").lower()
SAVED = "pilots/out/rev8_pairs_" + LAYOUT.replace("-", "").lower() + ".json"


def three_way(a, b, tol):
    """Outcome shares for winner a against winner b. No random numbers are used."""
    o = {}; dt = a["t"] - b["t"]; tt = np.abs(dt) <= tol; st = np.where(tt, 0, np.sign(dt))
    o["tie_true"] = c8.bm(tt); o["true_ahead"] = c8.bm(st > 0); o["true_behind"] = c8.bm(st < 0)
    o["d_true"] = c8.bm(dt); o["absd_true"] = c8.bm(np.abs(dt))
    reps = [("naive", a["x"] - b["x"])]
    if "f" in a and "f" in b: reps += [("fresh", a["f"] - b["f"]), ("pooled", a["p"] - b["p"])]
    for name, d in reps:
        tie = np.abs(d) <= tol; s = np.where(tie, 0, np.sign(d))
        wrong = (s != 0) & (st != 0) & (s != st); right = (s != 0) & (st != 0) & (s == st); ttonly = (s != 0) & (st == 0)
        assert np.all(tie.astype(int) + wrong + right + ttonly == 1)
        o[f"tie_{name}"] = c8.bm(tie); o[f"wrong_{name}"] = c8.bm(wrong); o[f"right_{name}"] = c8.bm(right)
        o[f"truthtie_{name}"] = c8.bm(ttonly)
        o[f"ahead_{name}"] = c8.bm(s > 0); o[f"behind_{name}"] = c8.bm(s < 0)
        o[f"falsewin_{name}"] = c8.bm((s > 0) & (st < 0)); o[f"falseloss_{name}"] = c8.bm((s < 0) & (st > 0))
        nt = float((~tie).mean())                                           # wrong among comparisons with a reported ranking
        o[f"wrong_given_ranked_{name}"] = c8.ratio(wrong, ~tie) if nt > 0 else [float("nan"), float("nan")]
    return o


def main():
    log = c6.Log(OUT + ".log"); t0 = time.time()
    L = c6.load(COLL); envs = {}
    for i, (name, env, Y) in enumerate(L): envs.setdefault(env, []).append((c6.algo_of(COLL, name), name, i, Y))
    pairs = {e: sorted(v) for e, v in envs.items() if len(v) == 2}
    assert all(len(v) <= 2 for v in envs.values())
    log(f"{LAYOUT}: {len(L)} landscapes, {len(envs)} environments, {len(pairs)} with two algorithms; R = {R}; non-truth seeds {NPOOL}, truth seeds {L[0][2].shape[1] - NPOOL}")
    res = {"layout": LAYOUT, "R": R, "npool": NPOOL, "ks": c8.KS, "ns": c8.NS, "nb": c8.NB, "pairs": {},
           "outcomes": "tie / wrong / right / truthtie are disjoint and sum to 1 for each report; [mean, mcse from 20 batches]"}
    for e, ((algA, nameA, iA, YA), (algB, nameB, iB, YB)) in sorted(pairs.items()):
        ua, ub = c8.units(YA), c8.units(YB); tol = max(c8.tol_of(YA), c8.tol_of(YB))
        gA, _ = c8.simulate(YA, R, np.random.default_rng([SEED, iA, 1]), NPOOL)
        gB, _ = c8.simulate(YB, R, np.random.default_rng([SEED, iB, 1]), NPOOL)
        s_unit = c8.pair_unit(ua, ub, "s_top"); cells = {}
        for n in c8.NS:
            for k1 in c8.KS:
                for k2 in c8.KS:
                    if k2 > k1: continue
                    cells[f"AB|{k1}|{k2}|{n}"] = three_way(gA[0][(k1, n)], gB[0][(k2, n)], tol)
                    if k1 > k2: cells[f"BA|{k1}|{k2}|{n}"] = three_way(gB[0][(k1, n)], gA[0][(k2, n)], tol)
        res["pairs"][e] = {"A": nameA, "B": nameB, "algA": algA, "algB": algB, "s_top_pair": s_unit, "cells": cells}
        c = cells["AB|16|16|3"]; f = lambda a: f"{100 * c[a][0]:5.1f} ({100 * c[a][1]:.2f})" if a in c else "   n/a"
        log(f"  {e:28s} {algA} v {algB}  16 v 16, n = 3, % (mcse): search-time wrong {f('wrong_naive')} tie {f('tie_naive')} right {f('right_naive')}"
            f" | fresh wrong {f('wrong_fresh')} tie {f('tie_fresh')} right {f('right_fresh')} | truth tie {f('tie_true')}   [{time.time() - t0:.0f}s]")
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"))
    log(f"wrote {OUT}.json in {time.time() - t0:.0f}s")

    # Checks against the saved coin-flip run (read only).
    try: old = json.load(open(SAVED))
    except OSError: log(f"check skipped: {SAVED} not found"); return
    if old["R"] != R: log(f"check skipped: saved run has R = {old['R']}"); return
    worst_tie = 0.0; worst_z = 0.0; ncell = 0; maxse = 0.0
    for e, p in res["pairs"].items():
        for key, c in p["cells"].items():
            oc = old["pairs"][e]["cells"][key]
            for rep in ("naive", "fresh", "pooled"):
                if f"tie_{rep}" not in c: continue
                ncell += 1; worst_tie = max(worst_tie, abs(c[f"tie_{rep}"][0] - oc[f"tie_{rep}"][0]))
                # the saved rate flips a coin when either the report or the truth is tied (both coins if both are)
                tied_any = 1 - c[f"wrong_{rep}"][0] - c[f"right_{rep}"][0]
                expect = c[f"wrong_{rep}"][0] + tied_any / 2; se = math.sqrt(max(tied_any, 1e-12) / 4 / R)
                worst_z = max(worst_z, abs(oc[f"flip_{rep}"][0] - expect) / se if tied_any > 0 else 0.0)
                maxse = max(maxse, max(c[a][1] for a in (f"wrong_{rep}", f"tie_{rep}", f"right_{rep}")))
            worst_tie = max(worst_tie, abs(c["tie_true"][0] - oc["tie_true"][0]))
    log(f"check, {ncell} report-cells: largest |tie rate - saved tie rate| = {worst_tie:.2e} (expected 0: same repetitions)")
    log(f"check: largest |saved coin-flip rate - (wrong + ties / 2)| in units of the coin's standard error = {worst_z:.2f}")
    log(f"largest Monte Carlo standard error of a wrong, tie or right share: {100 * maxse:.2f} points")


if __name__ == "__main__":
    main()
