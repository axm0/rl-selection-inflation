"""Separate check: separate loader. Imports nothing from pilots/. Builds a cache (npz) of final-return landscapes.
RL-1: data/arlbench/landscapes/*.csv, (config_id, seed, training_steps) -> performance; final checkpoint.
RL-2: data/risk_arlbench/dataset/*.csv (processed), 'performance' column = list of 50 returns.
Floor rule (paper Section 2): non-finite -> Q1 - 3 IQR; values below are clipped to it.
  floor_scope 'all'  : quartiles over every value in the file (all checkpoints for RL-1)   [what pilots/arl_v2.load does]
  floor_scope 'final': quartiles over final returns only
"""
import csv, glob, hashlib, json, os, re, sys
import numpy as np

import os as _os
SCR = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SCR)      # this directory; the repository root
DATA = _os.path.abspath(_os.environ.get("DATA_DIR") or ROOT + "/data")                          # datasets: $DATA_DIR, else <repository>/data


def _floor(vals):
    v = vals[np.isfinite(vals)]
    q1, q3 = np.percentile(v, [25, 75])
    return q1 - 3.0 * (q3 - q1)


def read_rl1(path):
    rows = []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            try: p = float(r["performance"])
            except ValueError: p = float("nan")
            rows.append((int(float(r["config_id"])), int(float(r["seed"])), int(float(r["training_steps"])), p))
    a = np.array(rows, float)
    cfgs = np.unique(a[:, 0]); seeds = np.unique(a[:, 1]); steps = np.unique(a[:, 2])
    Y = np.full((len(cfgs), len(seeds), len(steps)), np.nan)
    ci = np.searchsorted(cfgs, a[:, 0]); si = np.searchsorted(seeds, a[:, 1]); ti = np.searchsorted(steps, a[:, 2])
    cnt = np.zeros(Y.shape, int); np.add.at(cnt, (ci, si, ti), 1)
    Y[ci, si, ti] = a[:, 3]
    info = {"n_cfg": len(cfgs), "n_seed": len(seeds), "n_step": len(steps), "steps": [int(steps[0]), int(steps[-1])], "dup": int((cnt > 1).sum()), "missing": int((cnt == 0).sum()),
            "nonfinite_final": int((~np.isfinite(Y[:, :, -1])).sum()), "seeds": seeds.astype(int).tolist()}
    return Y, info


NUM = re.compile(r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf)", re.I)


def read_rl2(path):
    out = []
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            s = r["performance"]
            vals = [float(x) for x in NUM.findall(s)]
            out.append(vals)
    L = {len(v) for v in out}
    assert len(L) == 1, (path, L)
    return np.array(out, float)


def need_data():
    """Stop before a saved file is overwritten if the datasets are missing or incomplete."""
    if len(glob.glob(DATA + "/arlbench/landscapes/*.csv")) < 42 or len(glob.glob(DATA + "/risk_arlbench/dataset/*.csv")) < 22:
        raise SystemExit("ARLBench or Risk-Aware ARLBench is missing. Run: python data/fetch.py   (or set DATA_DIR)")


def build():
    need_data()
    out = {}; meta = {}
    for f in sorted(glob.glob(DATA + "/arlbench/landscapes/*.csv")):
        name = os.path.basename(f)[:-4]; Y, info = read_rl1(f)
        fin = Y[:, :, -1]
        for scope, fl in (("all", _floor(Y)), ("final", _floor(fin))):
            Z = np.where(np.isfinite(fin), fin, fl); Z = np.maximum(Z, fl); out[f"RL-1|{scope}|{name}"] = Z
            info[f"floor_{scope}"] = float(fl); info[f"clipped_{scope}"] = int((fin[np.isfinite(fin)] < fl).sum())
        meta["RL-1|" + name] = info; print(name, info, flush=True)
    seen = {}
    files = sorted(g for g in glob.glob(DATA + "/risk_arlbench/dataset/*.csv"))
    for f in files:
        name = os.path.basename(f)[:-4]; h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        Y = read_rl2(f); info = {"shape": list(Y.shape), "nonfinite": int((~np.isfinite(Y)).sum()), "sha": h[:12]}
        if h in seen: info["duplicate_of"] = seen[h]
        seen.setdefault(h, name)
        fl = _floor(Y); Z = np.maximum(np.where(np.isfinite(Y), Y, fl), fl); info["floor"] = float(fl); info["clipped"] = int((Y[np.isfinite(Y)] < fl).sum())
        info["constant"] = bool(np.ptp(Z.mean(1)) < 1e-9)
        out[f"RL-2|final|{name}"] = Z; meta["RL-2|" + name] = info; print(name, info, flush=True)
    np.savez_compressed(SCR + "/a6_cache.npz", **out); json.dump(meta, open(SCR + "/a6_cache_meta.json", "w"), indent=1)


def load(coll, scope=None):
    """[(name, env, algo, Y)]. RL-1: 42 landscapes; RL-2: 19 (duplicate file and constant landscapes dropped)."""
    z = np.load(SCR + "/a6_cache.npz"); meta = json.load(open(SCR + "/a6_cache_meta.json")); res = []
    scope = scope or ("all" if coll == "RL-1" else "final")
    for key in sorted(z.files):
        c, s, name = key.split("|")
        if c != coll or s != scope: continue
        m = meta[c + "|" + name]
        if coll == "RL-2":
            if m.get("constant"): continue
            if "duplicate_of" in m or any(v.get("duplicate_of") == name for v in meta.values() if isinstance(v, dict)):
                # of a byte-identical pair keep the xland-named file (the dataset paper lists xland environments)
                if "minigrid" in name: continue
            algo, env = name.split("_", 1)
        else:
            env, algo = name.rsplit("_", 1)
        res.append((name, env, algo, z[key]))
    return res


if __name__ == "__main__":
    build()
