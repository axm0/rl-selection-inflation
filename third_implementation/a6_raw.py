"""Separate check: raw final returns (NaN kept, nothing clipped) for the common-floor sensitivity of the algorithm pairs."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_load as L
L.need_data()
out = {}
for f in sorted(glob.glob(L.DATA + "/arlbench/landscapes/*.csv")):
    Y, info = L.read_rl1(f); out["RL-1|" + os.path.basename(f)[:-4]] = Y[:, :, -1]
for f in sorted(glob.glob(L.DATA + "/risk_arlbench/dataset/*.csv")):
    out["RL-2|" + os.path.basename(f)[:-4]] = L.read_rl2(f)
np.savez_compressed(L.SCR + "/a6_raw.npz", **out)
meta = json.load(open(L.SCR + "/a6_cache_meta.json"))
for coll in ("RL-1", "RL-2"):
    envs = {}
    for k, Y in out.items():
        c, name = k.split("|")
        if c != coll: continue
        env, algo = (name.rsplit("_", 1) if coll == "RL-1" else name.split("_", 1)[::-1]); envs.setdefault(env, []).append((algo, name, Y))
    print("\n", coll)
    for env, v in sorted(envs.items()):
        if len(v) != 2: continue
        s = []
        for algo, name, Y in sorted(v):
            m = meta[coll + "|" + name]; fl = m["floor_all"] if coll == "RL-1" else m["floor"]; fin = Y[np.isfinite(Y)]
            s.append(f"{algo}: floor {fl:.4g}, min {fin.min():.4g}, max {fin.max():.4g}, non-finite {100 * (~np.isfinite(Y)).mean():.1f}%, below floor {100 * (fin < fl).mean():.1f}%, at exact max {100 * (fin == fin.max()).mean():.1f}%")
        print(f"{env:28s} " + " | ".join(s))
