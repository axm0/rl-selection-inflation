"""Reporting the winner's score, extended: small searches, more estimators, interval coverage, failure cases.

Collections: RL-2 (Risk-aware ARLBench, 50 seeds: 10 selection, 15 "fresh", 25 held-out truth) and, as a
second-codebase check of bias only, RL-3 (HPO-RL-Bench, all three algorithms: 3 selection seeds, 2 held-out truth seeds).

Estimators of the selected configuration's true mean (best of k on n seeds):
  naive       mean over its n selection seeds
  loso        leave-one-seed-out selection, scored on the left-out seed
  tt          Tibshirani-Tibshirani style: naive minus the mean over seeds j of [max_c X[c, j] - X[pick, j]]
  shrink      grand mean + B (winner mean - grand mean), B = s_c^2 / (s_c^2 + s_e^2 / n), from the search itself
  shrink_top  same, variances and grand mean from the better half of the searched configurations
  fresh3      three fresh seeds for the winner (costs three runs; RL-2 only)
Intervals (nominal 95%): naive t-interval from the winner's own seeds; shrink posterior interval
est +/- 1.96 sqrt(B s_e^2 / n).  Coverage is against the held-out truth mean. Baseline for coverage (RL-2): the same
t-interval for the same configuration on n further seeds that played no part in selection (fresh seeds 4..3+n, disjoint
from the three used by fresh3/pooled). Zero-width intervals (all n seeds identical) are counted and reported.
Errors are in units of (95th percentile - median) of true configuration quality.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, re, sys
sys.path.insert(0, "pilots")
import numpy as np, pandas as pd
from scipy import stats
num = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf"); rng = np.random.default_rng(67); R = 1000
KS, NS = (4, 8, 16, 64), (2, 3, 5)


def load_rl2(f):
    d = pd.read_csv(f); Y = np.array([np.array(num.findall(s), dtype=float) for s in d.performance])
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)


def shrink(X, pick, pool):
    n = X.shape[1]; m = X[pool].mean(1); se2 = X[pool].var(1, ddof=1).mean() / n
    sc2 = max(m.var(ddof=1) - se2, 0.0); B = sc2 / (sc2 + se2 + 1e-12)
    est = m.mean() + B * (X[pick].mean() - m.mean())
    return est, 1.96 * np.sqrt(B * se2)


def estimators(X):
    k, n = X.shape; pick = int(np.argmax(X.mean(1))); e = {"naive": X[pick].mean()}
    e["loso"] = np.mean([X[np.argmax(np.delete(X, j, 1).mean(1)), j] for j in range(n)])
    e["tt"] = e["naive"] - np.mean(X.max(0) - X[pick])
    e["shrink"], hw = shrink(X, pick, np.arange(k))
    top = np.argsort(-X.mean(1))[: max(3, k // 2)]; e["shrink_top"], _ = shrink(X, pick, top)
    hw_naive = stats.t.ppf(0.975, n - 1) * X[pick].std(ddof=1) / np.sqrt(n) if n >= 3 else np.nan
    return pick, e, hw, hw_naive


def props(Y):
    """landscape properties that might explain where shrinkage fails"""
    m = Y.mean(1); v = Y.var(1, ddof=1); S = Y.shape[1]
    msw = v.mean(); sb = max(m.var(ddof=1) - msw / S, 0)
    return {"icc": sb / (sb + msw + 1e-12), "skew_cfg_means": float(stats.skew(m)),
            "frac_cfg_below_mid": float((m < (m.min() + m.max()) / 2).mean()),
            "corr_mean_var": float(stats.spearmanr(m, v)[0]),
            "top_var_over_pooled": float(v[np.argsort(-m)[: len(m) // 10]].mean() / (msw + 1e-12))}


def run(Y, n_sel, truth_idx, fresh_idx, ks, ns):
    C, S = Y.shape; acc = {}; cov = {}
    for _ in range(R):
        perm = rng.permutation(S); A = perm[:n_sel]; Bt = perm[truth_idx]; F = perm[fresh_idx] if fresh_idx is not None else None
        truth = Y[:, Bt].mean(1); scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        for k in ks:
            idx = rng.choice(C, k, replace=False)
            for n in ns:
                X = Y[idx][:, A[:n]]; pick, e, hw, hwn = estimators(X); tr = truth[idx[pick]]
                if F is not None:
                    e["fresh3"] = Y[idx[pick], F[:3]].mean()
                    e["pooled"] = (n * e["naive"] + 3 * e["fresh3"]) / (n + 3)          # all n + 3 seeds of the winner
                    e["shrink_fresh"] = (n * e["shrink"] + 3 * e["fresh3"]) / (n + 3)    # shrunk search estimate pooled with fresh seeds
                    if n >= 3:   # baseline: the same t-interval for the SAME configuration on n seeds not used to select it
                        fn = Y[idx[pick], F[3:3 + n]]; hwf = stats.t.ppf(0.975, n - 1) * fn.std(ddof=1) / np.sqrt(n)
                        cov.setdefault((k, n, "unselected"), []).append(abs(fn.mean() - tr) <= hwf)
                        cov.setdefault((k, n, "zero_width_fresh"), []).append(hwf < 1e-12)
                if n >= 3:
                    cov.setdefault((k, n, "zero_width_naive"), []).append(hwn < 1e-12)
                for name, v in e.items():
                    acc.setdefault((k, n, name), []).append((v - tr) / scale)
                cov.setdefault((k, n, "shrink"), []).append(abs(e["shrink"] - tr) <= hw)
                if n >= 3:
                    cov.setdefault((k, n, "naive"), []).append(abs(e["naive"] - tr) <= hwn)
    o = {f"{k}|{n}|{e}": [float(np.mean(v)), float(np.sqrt(np.mean(np.square(v))))] for (k, n, e), v in acc.items()}
    o.update({f"cov|{k}|{n}|{e}": float(np.mean(v)) for (k, n, e), v in cov.items()})
    return o


def table(out, ks, ns, ests, title):
    L = list(out); print(f"\n{title}: {len(L)} landscapes; median over landscapes of bias / RMSE; (w) = landscapes where RMSE is below naive")
    for k in ks:
        for n in ns:
            row = []
            for e in ests:
                if f"{k}|{n}|{e}" not in out[L[0]]: continue
                b = np.median([out[l][f"{k}|{n}|{e}"][0] for l in L]); r = np.median([out[l][f"{k}|{n}|{e}"][1] for l in L])
                w = sum(out[l][f"{k}|{n}|{e}"][1] < out[l][f"{k}|{n}|naive"][1] for l in L)
                row.append(f"{e} {b:+.2f}/{r:.2f}" + ("" if e == "naive" else f" ({w})"))
            c = "  coverage: shrink %.2f" % np.median([out[l][f"cov|{k}|{n}|shrink"] for l in L])
            if n >= 3:
                c += ", naive-t %.2f (zero-width %.2f)" % (np.median([out[l][f"cov|{k}|{n}|naive"] for l in L]), np.median([out[l][f"cov|{k}|{n}|zero_width_naive"] for l in L]))
                if f"cov|{k}|{n}|unselected" in out[L[0]]:
                    c += ", same config on %d seeds not used for selection %.2f (zero-width %.2f)" % (n, np.median([out[l][f"cov|{k}|{n}|unselected"] for l in L]), np.median([out[l][f"cov|{k}|{n}|zero_width_fresh"] for l in L]))
            print(f"  best of {k:2d}, {n} seeds: " + " | ".join(row) + c)


if __name__ == "__main__":
    out2, pr2 = {}, {}
    for f in __import__('rl2_files').rl2_files():
        Y = load_rl2(f)
        if np.ptp(Y.mean(1)) < 1e-9: continue
        name = os.path.basename(f)[:-4]; out2[name] = run(Y, 10, slice(25, 50), slice(10, 25), KS, NS); pr2[name] = props(Y)
    table(out2, KS, NS, ("naive", "loso", "tt", "shrink", "shrink_top", "fresh3", "pooled", "shrink_fresh"), "RL-2")
    print("\nRL-2 per landscape, best of 8 on 5 seeds and best of 64 on 3 seeds: naive bias, shrink bias, RMSE shrink/naive; then landscape properties")
    rows = []
    for l in out2:
        a = out2[l]; r8 = a["8|5|shrink"][1] / a["8|5|naive"][1]; r64 = a["64|3|shrink"][1] / a["64|3|naive"][1]; p = pr2[l]; rows.append((r64, r8, l))
        print(f"  {l[:44]:44s} k8n5 {a['8|5|naive'][0]:+.2f} {a['8|5|shrink'][0]:+.2f} ratio {r8:.2f} | k64n3 {a['64|3|naive'][0]:+.2f} {a['64|3|shrink'][0]:+.2f} ratio {r64:.2f} | icc {p['icc']:.2f} skew {p['skew_cfg_means']:+.2f} below-mid {p['frac_cfg_below_mid']:.2f} corr(mean,var) {p['corr_mean_var']:+.2f} topvar/pooled {p['top_var_over_pooled']:.2f}")
    print("\nSpearman between RMSE ratio (shrink / naive; above 1 = shrinkage worse) and landscape properties, %d landscapes" % len(out2))
    for key in ("icc", "skew_cfg_means", "frac_cfg_below_mid", "corr_mean_var", "top_var_over_pooled"):
        x = [pr2[l][key] for l in out2]
        print(f"  {key:22s} k64n3 {stats.spearmanr(x, [out2[l]['64|3|shrink'][1] / out2[l]['64|3|naive'][1] for l in out2])[0]:+.2f}   k8n5 {stats.spearmanr(x, [out2[l]['8|5|shrink'][1] / out2[l]['8|5|naive'][1] for l in out2])[0]:+.2f}")
    json.dump({"rl2": out2, "rl2_props": pr2}, open("pilots/out/arl_shrink_v2.json", "w"), indent=1)

    sys.path.insert(0, "pilots"); import hporl_v3
    out3 = {}
    for alg in ("PPO", "DQN", "SAC"):
        for d in sorted(glob.glob(f"{hporl_v3.ROOT}/{alg}/*_0")):
            env = os.path.basename(d)[:-2]; Yf, note = hporl_v3.load_env(alg, env)
            if Yf is None or Yf.shape[0] < 100: continue
            Y = Yf[:, :, -1]; v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1); Y = np.maximum(np.where(np.isfinite(Y), Y, fl), fl)
            S = Y.shape[1]; nsel = 3 if S < 10 else 5; key = f"{alg}|{env}"
            out3[key] = run(Y, nsel, slice(nsel, S), None, (4, 8, 16, 64), (2, 3) if nsel == 3 else (2, 3, 5)); out3[key]["n_seeds"] = S
    table({k: v for k, v in out3.items() if v["n_seeds"] < 10}, (4, 8, 16, 64), (2, 3), ("naive", "loso", "tt", "shrink", "shrink_top"), "RL-3, landscapes with 5 seeds (truth from 2 seeds: RMSE includes truth noise, equal for every estimator)")
    ten = {k: v for k, v in out3.items() if v["n_seeds"] >= 10}
    if ten: table(ten, (4, 8, 16, 64), (2, 3, 5), ("naive", "loso", "tt", "shrink", "shrink_top"), "RL-3, landscapes with 10 seeds (truth from 5)")
    json.dump({"rl2": out2, "rl2_props": pr2, "rl3": out3}, open("pilots/out/arl_shrink_v2.json", "w"), indent=1)
