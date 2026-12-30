"""HPO-RL-Bench (Stable-Baselines3 PPO) replication across environments, v2.

Fixes over the first version of this script, which is not in the repository: (a) also reads the Atari layout (static lr/gamma/clip grid, fixed network, files end in
_eval.json), (b) never caches partial directories, (c) one directory per environment (Acrobot-v1_1/_2 are extra seed
sets of the same environment and are skipped), (d) keeps per-replicate paired differences so every difference gets an
interval, (e) successive-halving budgets are dropped when the starting pool would exceed the number of configurations,
(f) environment-clustered bootstrap for cross-environment means.

Protocol per replicate: split 5 seeds into 3 selection seeds and 2 held-out truth seeds; truth = held-out mean at the
final checkpoint; scores are truth rank percentiles of the selected configuration (1 = best).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_hporl()
import glob, json, os, re, sys
import numpy as np
from scipy.stats import rankdata

ROOT = _paths.DATA + "/hpo_rl_bench/data_hpo_rl_bench/PPO"
P_MLP = re.compile(r"(.+)_PPO_lr_(-?\d+)_gamma_(0\.\d+|1\.0)_clip_(0\.\d+)_layers_(\d+)_units_(\d+)_seed(\d+)\.json$")
P_ATARI = re.compile(r"(.+)_PPO_random_lr_(-?\d+)_gamma_(0\.\d+|1\.0)_clip_(0\.\d+)_seed(\d+)_eval\.json$")
FAMILY = {"Acrobot": "classic", "CartPole": "classic", "Ant": "mujoco", "Hopper": "mujoco", "Humanoid": "mujoco"}
R = 400


def load_dir(d):
    names = os.listdir(d)
    use_mlp = any(P_MLP.match(n) for n in names)
    pat = P_MLP if use_mlp else P_ATARI
    runs = {}
    for n in names:
        m = pat.match(n)
        if not m:
            continue
        try:
            r = json.load(open(os.path.join(d, n)))["returns_eval"]
        except Exception:
            continue
        if len(r) < 20:
            continue
        idx = np.linspace(len(r) / 10 - 1, len(r) - 1, 10).round().astype(int)
        g = m.groups()
        runs.setdefault(g[1:-1], {})[int(g[-1])] = np.asarray(r, float)[idx]
    cfgs = sorted(c for c, s in runs.items() if all(k in s for k in range(5)))
    return np.array([[runs[c][s] for s in range(5)] for c in cfgs]), ("mlp" if use_mlp else "atari")


def sp(x, y):
    return np.nan if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12 else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def argmax_rand(v, rng):
    """argmax with random tie-breaking (CartPole has many configurations tied at the return ceiling)."""
    v = np.asarray(v); m = np.flatnonzero(v >= v.max() - 1e-12)
    return int(rng.choice(m))


def analyse(Y, rng):
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    Y = np.maximum(np.where(np.isfinite(Y), Y, fl), fl); C, S, T = Y.shape
    F = Y[:, :, -1]

    def icc(F):
        msb = S * F.mean(1).var(ddof=1); msw = F.var(1, ddof=1).mean(); sb = max((msb - msw) / S, 0)
        return sb / (sb + msw + 1e-12)
    top = np.argsort(-F.mean(1))[: C // 4]
    out = {"n_cfg": C, "icc_all": icc(F), "icc_topq": icc(F[top]),
           "frac_at_max": float((F.mean(1) >= F.mean(1).max() - 1e-9).mean())}
    acc = {}
    budgets = [b for b in (15, 30, 60) if int(b / (0.1 + 0.2 / 3 + 0.7 / 9)) <= C]
    out["budgets"] = budgets
    for _ in range(R):
        perm = rng.permutation(S); A, B = perm[:3], perm[3:]
        truth = Y[:, B, -1].mean(1); pr = (rankdata(truth) - 1) / (C - 1)
        scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        for t in (0, 2, 4, 9):
            acc.setdefault(f"rank_t{t+1}", []).append(sp(Y[:, A[0], t], truth))
        order = rng.permutation(C)
        for k in (8, 16, 64):
            idx = order[:k]
            for n in (1, 3):
                X = Y[idx][:, A[:n], -1]; b = argmax_rand(X.mean(1), rng)
                acc.setdefault(f"infl_k{k}_n{n}", []).append((X[b].mean() - truth[idx[b]]) / scale)
        for Bud in budgets:
            sel = {}
            for n in (1, 2, 3):
                idx = order[: Bud // n]; sel[n] = pr[idx[argmax_rand(Y[idx][:, A[:n], -1].mean(1), rng)]]
            k0 = int(Bud / (0.1 + 0.2 / 3 + 0.7 / 9)); idx = order[:k0]
            for r in (1, 3):  # keep top third at 10% and at 30% of training, on one seed
                sc = Y[idx, A[0], r - 1] + 1e-9 * rng.standard_normal(len(idx))
                idx = idx[np.argsort(-sc)[: max(1, len(idx) // 3)]]
            sh = pr[idx[argmax_rand(Y[idx, A[0], -1], rng)]]
            acc.setdefault(f"RS1_B{Bud}", []).append(sel[1])
            acc.setdefault(f"SHmRS1_B{Bud}", []).append(sh - sel[1])
            acc.setdefault(f"n2m1_B{Bud}", []).append(sel[2] - sel[1])
            acc.setdefault(f"n3m1_B{Bud}", []).append(sel[3] - sel[1])
    for k, v in acc.items():
        v = np.asarray(v, float); out[k] = float(np.nanmean(v)); out[k + "_se"] = float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()))
    return out


def boot(vals, rng, n=5000):
    vals = np.asarray(vals, float); m = vals[rng.integers(0, len(vals), (n, len(vals)))].mean(1)
    return float(vals.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


if __name__ == "__main__":
    rng = np.random.default_rng(2027); res = {}
    for d in sorted(glob.glob(ROOT + "/*_0/")):
        name = os.path.basename(d.rstrip("/"))[:-2]
        Y, layout = load_dir(d)
        if Y.ndim != 3 or Y.shape[0] < 100:
            print(f"{name:14s} skipped (complete 5-seed configurations: {Y.shape[0] if Y.ndim == 3 else 0})"); continue
        r = analyse(Y, rng); r["layout"] = layout; r["family"] = FAMILY.get(name.split("-")[0], "atari"); res[name] = r
        sh = " ".join(f"B{b}:{r[f'SHmRS1_B{b}']:+.3f}±{1.96*r[f'SHmRS1_B{b}_se']:.3f}" for b in r["budgets"])
        n2 = " ".join(f"B{b}:{r[f'n2m1_B{b}']:+.3f}±{1.96*r[f'n2m1_B{b}_se']:.3f}" for b in r["budgets"])
        print(f"{name:14s} {r['family']:7s} C={r['n_cfg']:4d} tie@max={r['frac_at_max']:.2f} ICC all/top={r['icc_all']:.2f}/{r['icc_topq']:.2f} "
              f"rank@10/30/50/100%={r['rank_t1']:.2f}/{r['rank_t3']:.2f}/{r['rank_t5']:.2f}/{r['rank_t10']:.2f} "
              f"infl k8 n1/n3={r['infl_k8_n1']:.2f}/{r['infl_k8_n3']:.2f} k64 n1/n3={r['infl_k64_n1']:.2f}/{r['infl_k64_n3']:.2f} | SH-RS1 {sh} | 2-1 seeds {n2}", flush=True)
    json.dump(res, open("pilots/out/hporl_v2.json", "w"), indent=1)
    print("\nAcross environments (mean, 95% bootstrap over environments):")
    for label, keep in (("all", lambda r: True), ("no-ceiling", lambda r: r["frac_at_max"] < 0.05), ("atari", lambda r: r["family"] == "atari"), ("non-atari", lambda r: r["family"] != "atari")):
        sub = [r for r in res.values() if keep(r)]
        if len(sub) < 3: continue
        line = [f"{label:10s} n={len(sub):2d}"]
        for k in ("icc_all", "icc_topq", "rank_t1", "rank_t5", "rank_t10", "infl_k8_n1", "infl_k8_n3", "infl_k64_n1", "infl_k64_n3", "SHmRS1_B15", "SHmRS1_B30", "SHmRS1_B60", "n2m1_B15", "n2m1_B30", "n3m1_B15"):
            vals = [r[k] for r in sub if k in r]
            if len(vals) >= 3:
                m, lo, hi = boot(vals, rng); line.append(f"{k}={m:+.3f}[{lo:+.3f},{hi:+.3f}](n={len(vals)}, pos={sum(v > 0 for v in vals)})")
        print("\n  ".join(line))
