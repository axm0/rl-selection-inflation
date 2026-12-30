"""Separate check: separate loader for RL-1 and RL-2. Writes .npz caches into this directory. Reads data only.
RL-1: final checkpoint; floor = Q1 - 3 IQR computed (i) over all checkpoints (original rule for curve scripts), (ii) over final returns only.
RL-2: 'performance' column parsed with ast-free split; floor over the final returns.
Also stores the raw (pre-floor) final array with NaN where missing/non-finite."""
import csv, glob, hashlib, os, sys, math
import numpy as np
import os as _os
SC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SC)      # this directory; the repository root
DATA = _os.path.abspath(_os.environ.get("DATA_DIR") or ROOT + "/data")                          # datasets: $DATA_DIR, else <repository>/data

if __name__ == "__main__" and (len(glob.glob(DATA + "/arlbench/landscapes/*.csv")) < 42 or len(glob.glob(DATA + "/risk_arlbench/dataset/*.csv")) < 22):
    raise SystemExit("ARLBench or Risk-Aware ARLBench is missing. Run: python data/fetch.py   (or set DATA_DIR)")

def floor_of(v):
    v = v[np.isfinite(v)]; q1, q3 = np.percentile(v, [25, 75]); return q1 - 3 * (q3 - q1)

def apply(raw, fl):
    return np.maximum(np.where(np.isfinite(raw), raw, fl), fl)

def rl1():
    out = {}
    for f in sorted(glob.glob(DATA + "/arlbench/landscapes/*.csv")):
        name = os.path.basename(f)[:-4]; rows = []
        with open(f) as fh:
            rd = csv.DictReader(fh)
            for r in rd: rows.append((int(float(r["config_id"])), int(float(r["seed"])), float(r["training_steps"]), float(r["performance"]) if r["performance"] not in ("", "nan", "NaN") else float("nan")))
        cs = sorted({r[0] for r in rows}); ss = sorted({r[1] for r in rows}); ts = sorted({r[2] for r in rows})
        ci = {c: i for i, c in enumerate(cs)}; si = {s: i for i, s in enumerate(ss)}; ti = {t: i for i, t in enumerate(ts)}
        Y = np.full((len(cs), len(ss), len(ts)), np.nan); cnt = np.zeros(Y.shape, int)
        for c, s, t, p in rows: Y[ci[c], si[s], ti[t]] = p; cnt[ci[c], si[s], ti[t]] += 1
        raw = Y[:, :, -1].copy(); fl_all = floor_of(Y.ravel()); fl_fin = floor_of(raw.ravel())
        out[name] = dict(raw=raw, fl_all=fl_all, fl_fin=fl_fin, dup=int((cnt > 1).sum()), seeds=np.array(ss), nT=len(ts))
    return out

def parse_list(s):
    s = s.strip().lstrip("[").rstrip("]").replace("\n", " ")
    toks = [t for t in s.replace(",", " ").split() if t]
    return [float(t) for t in toks]

def rl2():
    out = {}; seen = {}
    files = sorted(g for g in glob.glob(DATA + "/risk_arlbench/dataset/*.csv") if not g.endswith("_raw.csv"))
    for f in files:
        name = os.path.basename(f)[:-4]; h = hashlib.sha1(open(f, "rb").read()).hexdigest()
        with open(f) as fh:
            rd = csv.DictReader(fh); rows = [parse_list(r["performance"]) for r in rd]
        L = {len(r) for r in rows}; assert len(L) == 1, (name, L)
        raw = np.array(rows, float)
        out[name] = dict(raw=raw, sha=h, fl_fin=floor_of(raw.ravel()) if np.isfinite(raw).any() else np.nan)
    return out

if __name__ == "__main__":
    a = rl1(); b = rl2()
    print("RL-1", len(a)); 
    for n, d in a.items():
        r = d["raw"]; print(f"  {n:40s} {r.shape} T={d['nT']} nan={np.isnan(r).sum():5d} dup={d['dup']} floor_all={d['fl_all']:.4g} floor_fin={d['fl_fin']:.4g} clipped_all={(r < d['fl_all']).sum()} clipped_fin={(r < d['fl_fin']).sum()} nan_by_seed={np.isnan(r).sum(0).tolist()}")
    print("RL-2", len(b))
    for n, d in b.items():
        r = d["raw"]; print(f"  {n:40s} {r.shape} nan={np.isnan(r).sum():5d} inf={np.isinf(r).sum()} floor={d['fl_fin']:.4g} clipped={(r < d['fl_fin']).sum()} ptp_means={np.ptp(np.nanmean(r,1)):.4g} sha={d['sha'][:8]} nan_by_seed_max={np.isnan(r).sum(0).max()}")
    np.savez(SC + "/rl1.npz", **{n + "|raw": d["raw"] for n, d in a.items()}, **{n + "|fl": np.array([d["fl_all"], d["fl_fin"]]) for n, d in a.items()})
    np.savez(SC + "/rl2.npz", **{n + "|raw": d["raw"] for n, d in b.items()}, **{n + "|fl": np.array([d["fl_fin"]]) for n, d in b.items()}, **{n + "|sha": np.array(d["sha"]) for n, d in b.items()})
