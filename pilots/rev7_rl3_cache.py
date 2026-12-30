"""cache the RL-3 (HPO-RL-Bench) arrays produced by the corrected loader hporl_v4.load_env.

Run:  python -I -B pilots/rev7_rl3_cache.py
Writes pilots/out/rev7_rl3_cache_main.npz, pilots/out/rev7_rl3_cache_missing_failed.npz and pilots/out/rev7_rl3_cache.log.
One process.

The loader is imported unchanged. For every (algorithm, environment) that hporl_v4's main program visits, the array
returned by load_env (configurations x seeds x 10 checkpoints, NaN = failed or missing run) is stored under the key
"ALG|ENV", once with missing="drop" (the 'main' variant of pilots/out/hporl_v4.json) and once with missing="fail"
(the 'missing_failed' variant). The floor rule is NOT applied here; it is applied by the analysis scripts
(rev7_common.floor_all_checkpoints: Q1 - 3 IQR over all ten checkpoints, the rule of hporl_v3.analyse).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_hporl()
import glob, os, sys, time
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import hporl_v4 as h4

OUT = "pilots/out/rev7_rl3_cache"


def main():
    t0 = time.time(); logf = open(OUT + ".log", "w")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    store = {"main": {}, "missing_failed": {}}
    for alg in ("PPO", "DQN", "SAC"):
        for env in sorted({os.path.basename(d)[:-2] for d in glob.glob(f"{h4.ROOT}/{alg}/*_[0-9]")}):
            for name, missing in (("main", "drop"), ("missing_failed", "fail")):
                Y, note = h4.load_env(alg, env, missing=missing)
                if Y is None:
                    log(f"{name:14s} {alg:4s} {env:18s} skipped: {note}   [{time.time() - t0:.0f}s]"); continue
                store[name][f"{alg}|{env}"] = Y
                log(f"{name:14s} {alg:4s} {env:18s} shape {Y.shape} failed-at-end {np.isnan(Y[:, :, -1]).mean() * 100:.1f}% | {note}   [{time.time() - t0:.0f}s]")
            for name in store: np.savez_compressed(f"{OUT}_{name}.npz", **store[name])
    log(f"done: main {len(store['main'])} landscapes, missing_failed {len(store['missing_failed'])}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
