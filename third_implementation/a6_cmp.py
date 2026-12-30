"""Separate check, statements (f), (g), (h), (i): comparisons of tuned winners. Own loader, own explicit loops, own tie rule.
Layout per repetition and landscape: one seed permutation. Positions [0, NPOOL) are non-truth, [NPOOL, S) truth
(NPOOL 5 on RL-1, 20 on RL-2; 'rl1b': 6). A search selects on n non-truth seeds in its own random order; its fresh
seeds are the next n (when 2n <= NPOOL). Truth = winner's mean on the truth seeds; truth prefixes T_m (first m truth
seeds) and, for analysis 'pairs', the extended truth (truth seeds plus the non-truth seeds the winner did not use)
are kept to measure what truth noise alone does.
Ties between two scores count one half (the expectation of a random sign).
usage: a6_cmp.py pairs|null|default RL-1|RL-2|rl1b [R] [seed] [floor: own|common]
"""
import json, math, sys, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_load, a6_core as co

what, lay = sys.argv[1], sys.argv[2]; R = int(sys.argv[3]) if len(sys.argv) > 3 else 60000; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
FLOOR = sys.argv[5] if len(sys.argv) > 5 else "own"
COLL = "RL-2" if lay == "RL-2" else "RL-1"; NPOOL = {"RL-1": 5, "RL-2": 20, "rl1b": 6}[lay]; KS = (4, 8, 16); NS = (3, 5) if lay != "rl1b" else (3,)
CH = 5000; NB = 20; T0 = time.time()
MS = {"RL-1": (1, 2, 3, 5), "rl1b": (1, 2, 4), "RL-2": (1, 2, 3, 5, 10, 20, 30)}[lay]


def units(Y):
    v = Y.var(1, ddof=1); top = np.argsort(-Y.mean(1), kind="stable")[: Y.shape[0] // 4]
    return float(np.sqrt(v.mean())), float(np.sqrt(v[top].mean()))


def half(d, tol):
    """indicator that d > 0, a tie counting one half."""
    return np.where(d > tol, 1.0, np.where(d < -tol, 0.0, 0.5))


def one_search(Y, cf, perm, rng, n, tol, ext=False):
    """cf (r, 16) configurations; perm (r, S) seed permutation (positions < NPOOL non-truth). The search orders the
    non-truth seeds in its own random order. returns per k a dict of winner records."""
    r, S = perm.shape; own = np.argsort(rng.random((r, NPOOL)), axis=1); nt = np.take_along_axis(perm[:, :NPOOL], own, 1); tr = perm[:, NPOOL:]
    G = Y[cf[:, :, None], nt[:, None, :n]]; X = G.mean(2); out = {}; rows = np.arange(r)
    for k in KS:
        w = co.first_max(X[:, :k], tol); c = cf[rows, w]; g = Y[c[:, None], nt]; t = Y[c[:, None], tr]
        rec = {"x": g[:, :n].mean(1), "v": g[:, :n].var(1, ddof=1), "c": c, "tc": np.cumsum(t, 1)}
        if 2 * n <= NPOOL: rec["f"] = g[:, n:2 * n].mean(1); rec["vf"] = g[:, n:2 * n].var(1, ddof=1)
        if ext:                                       # extended truth: truth seeds + the winner's unused non-truth seeds
            used = 2 * n if 2 * n <= NPOOL else n
            rec["text"] = np.concatenate([t, g[:, used:]], 1).mean(1) if used < NPOOL else t.mean(1); rec["mext"] = t.shape[1] + NPOOL - used
        out[k] = rec
    return out


def fixed_cfg(Y, c, perm, rng, n):
    r = len(c); own = np.argsort(rng.random((r, NPOOL)), axis=1); nt = np.take_along_axis(perm[:, :NPOOL], own, 1); tr = perm[:, NPOOL:]
    g = Y[c[:, None], nt]; t = Y[c[:, None], tr]; rec = {"x": g[:, :n].mean(1), "v": g[:, :n].var(1, ddof=1), "c": c, "tc": np.cumsum(t, 1)}
    if 2 * n <= NPOOL: rec["f"] = g[:, n:2 * n].mean(1); rec["vf"] = g[:, n:2 * n].var(1, ddof=1)
    return rec


class Acc:
    def __init__(self): self.d = {}
    def add(self, key, v): self.d.setdefault(key, []).append(np.asarray(v, float))
    def get(self, key): return np.concatenate(self.d[key])
    def ms(self, key):
        v = self.get(key); return [float(v.mean()), co.bse(v, NB)]
    def keys(self): return list(self.d)


def compare(acc, pre, a, b, n, tol, s_top):
    """a, b: winner records (a = first / favoured / tuned). Adds per-repetition vectors under keys (pre, name)."""
    m_full = a["tc"].shape[1]; ta = a["tc"][:, -1] / m_full; tb = b["tc"][:, -1] / m_full; dt = ta - tb; dx = a["x"] - b["x"]
    wt = half(dt, tol); wx = half(dx, tol)
    acc.add(pre + ("win_true",), wt); acc.add(pre + ("win_naive",), wx)
    acc.add(pre + ("flip_naive",), np.where((wx == 0.5) | (wt == 0.5), 0.5, (wx != wt).astype(float)))
    acc.add(pre + ("falsewin_naive",), (wx == 1.0) * (wt == 0.0))                      # strict: reported ahead and truly behind, ties excluded
    acc.add(pre + ("falsewin_naive_coin",), wx * (1.0 - wt))                           # ties broken by a fair coin (expectation), as the main code does
    acc.add(pre + ("tie_naive",), wx == 0.5); acc.add(pre + ("tie_true",), wt == 0.5)
    acc.add(pre + ("d_naive",), dx); acc.add(pre + ("d_true",), dt); acc.add(pre + ("infl_a",), a["x"] - ta); acc.add(pre + ("infl_b",), b["x"] - tb)
    acc.add(pre + ("abs_dtrue_top",), np.abs(dt) / s_top)
    for m in MS:                                     # truth prefixes: what a noisier truth does to the same comparisons
        if m > m_full: continue
        dm = a["tc"][:, m - 1] / m - b["tc"][:, m - 1] / m; wm = half(dm, tol)
        acc.add(pre + (f"flip_naive_T{m}",), np.where((wx == 0.5) | (wm == 0.5), 0.5, (wx != wm).astype(float))); acc.add(pre + (f"win_true_T{m}",), wm)
        acc.add(pre + (f"falsewin_naive_T{m}",), (wx == 1.0) * (wm == 0.0))
    if m_full >= 4:                                  # two disjoint halves of the truth against each other (main 'floor'), and a half against the other half as reference
        h = m_full // 2; d1 = a["tc"][:, h - 1] / h - b["tc"][:, h - 1] / h; d2 = (a["tc"][:, -1] - a["tc"][:, h - 1]) / (m_full - h) - (b["tc"][:, -1] - b["tc"][:, h - 1]) / (m_full - h)
        w1, w2 = half(d1, tol), half(d2, tol); acc.add(pre + ("halves_disagree",), np.where((w1 == 0.5) | (w2 == 0.5), 0.5, (w1 != w2).astype(float)))
    if "text" in a and "text" in b:
        de = a["text"] - b["text"]; we = half(de, tol); acc.add(pre + ("flip_naive_Text",), np.where((wx == 0.5) | (we == 0.5), 0.5, (wx != we).astype(float))); acc.add(pre + ("win_true_Text",), we)
    # Welch on the selection seeds
    p, ok = co.welch_p(dx, a["v"], b["v"], n, n); sig_t = np.where(ok, p < 0.05, np.abs(dx) > tol); sig_s = np.where(ok, p < 0.05, False)      # main: zero s.e. -> significant iff different; strict: never
    wrong = ((wx == 1.0) & (wt == 0.0)) | ((wx == 0.0) & (wt == 1.0))
    acc.add(pre + ("sig_naive",), sig_t); acc.add(pre + ("sigwrong_naive",), sig_t & wrong); acc.add(pre + ("sigwrong_naive_strict",), sig_s & wrong); acc.add(pre + ("zero_se",), ~ok)
    acc.add(pre + ("sigA_naive",), sig_t & (wx == 1.0))
    if "f" in a and "f" in b:
        df = a["f"] - b["f"]; wf = half(df, tol)
        acc.add(pre + ("win_fresh",), wf); acc.add(pre + ("flip_fresh",), np.where((wf == 0.5) | (wt == 0.5), 0.5, (wf != wt).astype(float))); acc.add(pre + ("falsewin_fresh",), (wf == 1.0) * (wt == 0.0))
        p, ok = co.welch_p(df, a["vf"], b["vf"], n, n); sf = np.where(ok, p < 0.05, np.abs(df) > tol); acc.add(pre + ("sig_fresh",), sf); acc.add(pre + ("sigwrong_fresh",), sf & (((wf == 1.0) & (wt == 0.0)) | ((wf == 0.0) & (wt == 1.0))))


def finish(acc):
    return {"|".join(str(x) for x in k): acc.ms(k) for k in acc.keys()}


def common_floor(YA, YB):
    """sensitivity: one floor per ENVIRONMENT (the lower of the two landscapes' own floors is already applied; here both
    are clipped at the HIGHER of the two minima, so that a failed run scores the same for both algorithms)."""
    fl = max(YA.min(), YB.min()); return np.maximum(YA, fl), np.maximum(YB, fl)


def run_pairs():
    L = a6_load.load(COLL); envs = {}
    for name, env, algo, Y in L: envs.setdefault(env, []).append((algo, name, Y))
    if FLOOR == "own10" and COLL == "RL-2":           # the tenth RL-2 environment: DQN on door_key exists and scores zero in every run (dropped as 'constant' by the main loader)
        raw = np.load(a6_load.SCR + "/a6_raw.npz"); envs["xland_door_key"].append(("dqn", "dqn_xland_door_key", raw["RL-2|dqn_xland_door_key"]))
    pairs = {e: sorted(v, key=lambda t: t[0]) for e, v in envs.items() if len(v) == 2}; res = {}
    if FLOOR == "common":                              # one floor per environment: the LOWER of the two landscapes' floors, for missing runs and for clipping, on the raw returns
        raw = np.load(a6_load.SCR + "/a6_raw.npz"); meta = json.load(open(a6_load.SCR + "/a6_cache_meta.json")); fk = "floor_all" if COLL == "RL-1" else "floor"
        for e, v in pairs.items():
            fl = min(meta[f"{COLL}|{nm}"][fk] for _, nm, _ in v); v2 = []
            for algo, nm, _ in v:
                Z = raw[f"{COLL}|{nm}"]; v2.append((algo, nm, np.maximum(np.where(np.isfinite(Z), Z, fl), fl)))
            pairs[e] = v2
    print(lay, "pairs:", {e: [v[0][1], v[1][1]] for e, v in pairs.items()}, "singletons:", [e for e, v in envs.items() if len(v) != 2], flush=True)
    for ei, (e, ((algA, nameA, YA), (algB, nameB, YB))) in enumerate(sorted(pairs.items())):
        rng = np.random.default_rng([SEED, 64, ei, NPOOL]); tol = 1e-9 * max(np.ptp(YA), np.ptp(YB)); ua, ub = units(YA), units(YB); s_top = math.sqrt((ua[1] ** 2 + ub[1] ** 2) / 2); acc = Acc()
        for c0 in range(0, R, CH):
            for n in NS:
                cA = co.draw_cfgs(rng, CH, YA.shape[0], 16); cB = co.draw_cfgs(rng, CH, YB.shape[0], 16)
                pA = co.draw_seeds(rng, CH, YA.shape[1]); pB = co.draw_seeds(rng, CH, YB.shape[1])
                sA = one_search(YA, cA, pA, rng, n, tol, ext=True); sB = one_search(YB, cB, pB, rng, n, tol, ext=True)
                for k in KS: compare(acc, ("eq", k, k, n), sA[k], sB[k], n, tol, s_top)
                compare(acc, ("AB", 16, 4, n), sA[16], sB[4], n, tol, s_top); compare(acc, ("BA", 16, 4, n), sB[16], sA[4], n, tol, s_top)
        res[e] = {"A": nameA, "B": nameB, "s_top": s_top, "sd_pool": [ua[0], ub[0]], "mean_all": [float(YA.mean()), float(YB.mean())], "cells": finish(acc)}
        c = res[e]["cells"]; print(f"{e:28s} {algA} v {algB} 16v16 n3 flip naive {c['eq|16|16|3|flip_naive'][0]:.4f} ({c['eq|16|16|3|flip_naive'][1]:.4f}) sigwrong {c['eq|16|16|3|sigwrong_naive'][0]:.4f} [{time.time() - T0:.0f}s]", flush=True)
    json.dump(res, open(f"{a6_load.SCR}/a6_pairs_{lay}_{FLOOR}_s{SEED}.json", "w"))


def run_null():
    L = a6_load.load(COLL); res = {}
    for li, (name, env, algo, Y) in enumerate(L):
        rng = np.random.default_rng([SEED, 65, li]); tol = 1e-9 * np.ptp(Y); u = units(Y); acc = Acc(); C, S = Y.shape
        for c0 in range(0, R, CH):
            for n in NS:
                cf = co.draw_cfgs(rng, CH, C, 32); perm = co.draw_seeds(rng, CH, S)                      # disjoint configurations, common truth seeds
                sA = one_search(Y, cf[:, :16], perm, rng, n, tol); sB = one_search(Y, cf[:, 16:], perm, rng, n, tol)
                compare(acc, ("null", 16, 4, n), sA[16], sB[4], n, tol, u[1]); compare(acc, ("null", 16, 16, n), sA[16], sB[16], n, tol, u[1])
        res[name] = {"env": env, "sd_pool": u[0], "s_top": u[1], "cells": finish(acc)}
        c = res[name]["cells"]; print(f"{name:34s} 16v4 n3 win naive {c['null|16|4|3|win_naive'][0]:.4f} true {c['null|16|4|3|win_true'][0]:.4f} ({c['null|16|4|3|win_true'][1]:.4f}) [{time.time() - T0:.0f}s]", flush=True)
    json.dump(res, open(f"{a6_load.SCR}/a6_null_{lay}_s{SEED}.json", "w"))


BANDS = {"q50": (0.45, 0.55), "q75": (0.70, 0.80), "q80_90": (0.80, 0.90), "q90": (0.85, 0.95), "q875_925": (0.875, 0.925), "q90_100": (0.90, 1.00), "p90_single": None, "q90_heldout": "heldout"}


def run_default():
    L = a6_load.load(COLL); res = {}
    for li, (name, env, algo, Y) in enumerate(L):
        rng = np.random.default_rng([SEED, 66, li]); tol = 1e-9 * np.ptp(Y); u = units(Y); acc = Acc(); C, S = Y.shape
        mu = Y.mean(1); o = rng.permutation(C); o = o[np.argsort(mu[o], kind="stable")]; pr = np.empty(C); pr[o] = np.arange(C) / (C - 1)       # percentile rank by all-seed mean, ties in random order
        cand = {a: np.flatnonzero((pr >= b[0]) & (pr <= b[1])) for a, b in BANDS.items() if isinstance(b, tuple)}
        cand["p90_single"] = np.array([o[int(round(0.9 * (C - 1)))]])
        for c0 in range(0, R, CH):
            for n in NS:
                cf17 = co.draw_cfgs(rng, CH, C, 17); perm = co.draw_seeds(rng, CH, S); rows = np.arange(CH)
                for a in BANDS:
                    if BANDS[a] == "heldout":            # band by the mean of the TRUTH seeds of this repetition only (not by seeds the reports use)
                        tm = Y[:, perm[:, NPOOL:]].mean(2).T; rk = np.argsort(np.argsort(tm + 1e-12 * np.ptp(Y) * rng.random(tm.shape), axis=1), axis=1) / (C - 1)
                        ok = (rk >= 0.85) & (rk <= 0.95); key = np.where(ok, rng.random(ok.shape), -1.0); d = np.argmax(key, 1)
                    else: d = rng.choice(cand[a], CH)
                    cf = cf17[:, :16].copy(); hit = cf == d[:, None]; rr, cc = np.nonzero(hit); cf[rr, cc] = cf17[rr, 16]         # the default is never among the 16 searched
                    sW = one_search(Y, cf, perm, rng, n, tol); dr = fixed_cfg(Y, d, perm, rng, n)
                    for k in KS:
                        compare(acc, (a, k, n), sW[k], dr, n, tol, u[1])
                        if a == "q90": acc.add((a, k, n, "winner_pr"), pr[sW[k]["c"]])
        res[name] = {"env": env, "sd_pool": u[0], "s_top": u[1], "cells": finish(acc), "band_n": {a: int(len(v)) for a, v in cand.items()}}
        c = res[name]["cells"]; print(f"{name:34s} q90 16 n3: reported {c['q90|16|3|d_naive'][0] / u[0]:.3f} true {c['q90|16|3|d_true'][0] / u[0]:.3f} pooled SDs; winner percentile {c['q90|16|3|winner_pr'][0]:.3f} [{time.time() - T0:.0f}s]", flush=True)
    json.dump(res, open(f"{a6_load.SCR}/a6_default_{lay}_s{SEED}.json", "w"))


{"pairs": run_pairs, "null": run_null, "default": run_default}[what]()
