"""Tuned against default.

Neither collection marks a default configuration (checked: the CSV columns of data/arlbench/landscapes/*.csv and of
data/risk_arlbench/dataset/*.csv, and data/risk_arlbench/README.md; the ARLBench code is not on disk). Two stand-ins:

  bands   the default is a configuration drawn, per repetition, from a fixed band of the landscape's configurations
          ranked by their mean over ALL seeds: q50 = 45th to 55th percentile, q75 = 70th to 80th, q90 = 85th to 95th
          (the bands of an earlier internal pilot). Ties in the ranking are ordered at random once (seeded).
          Because seeds are permuted at random in every repetition, a fixed configuration's expected score on any
          subset of seeds equals its all-seed mean, so choosing the band on all seeds biases neither its reported nor
          its true score inside the replay.
  near    the configuration whose hyperparameters are nearest to conventional defaults (`near`: the single nearest;
          `near5`: one of the five nearest, drawn per repetition). THE DEFAULT VALUES BELOW WERE WRITTEN FROM MEMORY OF
          THE STABLE-BASELINES3 DEFAULTS AND COULD NOT BE CHECKED OFFLINE; several lie outside the sampled ranges
          (e.g. entropy coefficient 0, SAC tau 0.005), and in 9 to 11 dimensions the nearest of 256 to 512 random
          configurations is not near. This variant is an illustration, not a measurement of "the" default.

The default is excluded from the search of its repetition (each stand-in has its own simulation, so nothing else is
excluded) and is scored on n seeds like the tuned winner (naive: both
on n seeds; fresh: both on n further seeds; pooled: both on 2n). A fixed configuration is not selected, so its
reported score is unbiased and the winner's inflation enters the reported improvement in full.

Run:  python -I pilots/rev8_default.py RL-2 [R]
Writes pilots/out/rev8_default_<collection>.json and .log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys, time
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6, rev8_common as c8
from rl2_files import rl2_files

COLL = sys.argv[1] if len(sys.argv) > 1 else "RL-2"
R = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
SEED = {"RL-1": 86, "RL-2": 87}[COLL]
OUT = "pilots/out/rev8_default_" + COLL.replace("-", "").lower()
BANDS = {"q50": (0.45, 0.55), "q75": (0.70, 0.80), "q90": (0.85, 0.95)}
QS = (0.25, 0.5, 0.75, 0.9, 0.95, 1.0)

# (value, scale) per hyperparameter; FROM MEMORY of Stable-Baselines3 defaults, unverified (see the docstring).
DEFAULTS = {
    "ppo": {"learning_rate": (3e-4, "log"), "clip_eps": (0.2, "lin"), "ent_coef": (0.0, "lin"), "gae_lambda": (0.95, "lin"), "max_grad_norm": (0.5, "lin"),
            "minibatch_size": (64, "log"), "normalize_advantage": (True, "cat"), "vf_coef": (0.5, "lin")},
    "dqn": {"learning_rate": (1e-4, "log"), "buffer_batch_size": (32, "log"), "buffer_size": (1e6, "log"), "learning_starts": (100, "log"), "initial_epsilon": (1.0, "lin"),
            "target_epsilon": (0.05, "lin"), "use_target_network": (True, "cat"), "buffer_prio_sampling": (False, "cat"), "target_update_interval": (10000, "log"), "tau": (1.0, "lin")},
    "sac": {"learning_rate": (3e-4, "log"), "buffer_batch_size": (256, "log"), "buffer_size": (1e6, "log"), "learning_starts": (100, "log"), "tau": (0.005, "log"),
            "use_target_network": (True, "cat"), "buffer_prio_sampling": (False, "cat"), "reward_scale": (1.0, "log"), "alpha_auto": (True, "cat"), "target_update_interval": (1, "log")},
}


def hp_table(coll, name):
    """Hyperparameters, one row per configuration in the order of the loader's array."""
    if coll == "RL-1":
        d = pd.read_csv(_paths.DATA + f"/arlbench/landscapes/{name}.csv", usecols=lambda c: c == "config_id" or c.startswith("hp_config."))
        d = d.drop_duplicates("config_id").sort_values("config_id")
    else:
        f = [g for g in rl2_files() if os.path.basename(g)[:-4] == name][0]; d = pd.read_csv(f, usecols=lambda c: c.startswith("hp_config."))
    return d[[c for c in d.columns if c.startswith("hp_config.")]].rename(columns=lambda c: c.split(".", 1)[1]).reset_index(drop=True)


def distance(hp, algo):
    """Euclidean distance to DEFAULTS[algo] over the hyperparameters present; each numeric dimension is scaled by the
    sampled range (log10 where marked); a categorical mismatch, or an inactive (NaN) conditional hyperparameter, is 1."""
    d2 = np.zeros(len(hp)); used = []
    for h, (val, scale) in DEFAULTS[algo].items():
        if h not in hp.columns: continue
        used.append(h); x = hp[h]
        if scale == "cat":
            d2 += (x.astype(str).str.lower() != str(val).lower()).to_numpy(float); continue
        x = x.to_numpy(float); u = np.log10(np.maximum(x, 1e-300)) if scale == "log" else x; ud = np.log10(val) if scale == "log" else val
        rngu = np.nanmax(u) - np.nanmin(u); dd = np.abs(u - ud) / (rngu if rngu > 0 else 1.0)
        d2 += np.where(np.isfinite(dd), dd, 1.0) ** 2
    return np.sqrt(d2), used


def main():
    log = c6.Log(OUT + ".log"); t0 = time.time(); L = c6.load(COLL); npool = c8.NPOOL[COLL]
    log(f"{COLL}: {len(L)} landscapes; R = {R}; non-truth seeds {npool}, truth seeds {L[0][2].shape[1] - npool}")
    res = {"coll": COLL, "R": R, "npool": npool, "ks": c8.KS, "ns": c8.NS, "bands": BANDS, "margins": c8.MARGINS, "defaults_from_memory": c6.jsonable(DEFAULTS), "landscapes": {}}
    for i, (name, env, Y) in enumerate(L):
        algo = c6.algo_of(COLL, name); u = c8.units(Y); tol = c8.tol_of(Y); C = Y.shape[0]; mu = Y.mean(1)
        r0 = np.random.default_rng([SEED, i, 0]); order = np.lexsort((r0.random(C), mu)); pr = np.empty(C); pr[order] = np.arange(C) / (C - 1)
        hp = hp_table(COLL, name); assert len(hp) == C, (name, len(hp), C)
        dist, used = distance(hp, algo); near = np.argsort(dist, kind="stable")[:5]
        defaults = {a: np.flatnonzero((pr >= lo) & (pr <= hi)) for a, (lo, hi) in BANDS.items()}; defaults["near"] = near[:1]; defaults["near5"] = near
        rng = np.random.default_rng([SEED, i, 2]); cells = {}
        for j, a in enumerate(defaults):                    # one simulation per stand-in, so that a search excludes only its own default
            g, dfl = c8.simulate(Y, R, np.random.default_rng([SEED, i, 1, j]), npool, defaults={a: defaults[a]})
            for n in c8.NS:
                for k in c8.KS:
                    cells[f"{a}|{k}|{n}"] = c8.compare(g[0][(k, n)], dfl[a][n], n, n, tol, u["s_top"], rng)
        res["landscapes"][name] = {"env": env, "algo": algo, "units": u, "cells": cells, "mu_quantiles": {str(q): float(np.quantile(mu, q)) for q in QS},
                                   "band_sizes": {a: int(len(v)) for a, v in defaults.items()}, "near_idx": near, "near_dist": dist[near], "near_rank": pr[near],
                                   "near_hp": hp.iloc[near[0]].to_dict(), "hp_used": used, "dist_median": float(np.median(dist))}
        c = cells["q75|16|3"]; cn = cells["near|16|3"]
        log(f"  {name:34s} nearest-default rank {pr[near[0]]:.2f} (distance {dist[near[0]]:.2f}, median {np.median(dist):.2f}) | 16 on 3 vs q75: reported improvement {c['d_naive'][0] / u['s_pool']:.3f} true {c['d_true'][0] / u['s_pool']:.3f} "
            f"inflation share {c['gaperr_naive'][0] / c['d_naive'][0]:.2f}; sigA naive {c['sigA_naive'][0]:.3f} bad {c['sigAbad0.25_naive'][0]:.3f} | vs near: share {cn['gaperr_naive'][0] / cn['d_naive'][0]:.2f}   [{time.time() - t0:.0f}s]")
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"))
    log(f"wrote {OUT}.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
