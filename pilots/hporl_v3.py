"""HPO-RL-Bench, all algorithms and merged seed sets (extends hporl_v2.py; same statistics).

- Reads PPO, DQN and SAC; files may sit directly in <Env>_<k>/ or in shard sub-directories.
- <Env>_0, _1, _2 are overlapping seed sets of the same configurations and are merged (identical where they overlap).
- Static configurations only: every hyperparameter in the file name is a single number. Schedule-valued ("dynamic")
  configurations are dropped. Within an environment, file-name layouts (with or without network size) are kept apart
  and the layout with the most complete configurations is analysed.
- Seeds: the seed set shared by at least 95% (else 70%) of that layout's configurations, whichever gives the larger
  complete block with >= 4 seeds and >= 100 configurations; configurations missing any of those seeds are dropped.
- Landscapes whose runs have no common length (no single length shared by a quarter of the runs) are skipped. Selection uses min(5, S // 2) seeds (3 when S = 5), truth is the mean of the others.
- Only environments whose directories all carry the downloader's .complete marker are analysed.
Usage: python pilots/hporl_v3.py [ALG ...]      default: PPO DQN SAC
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_hporl()
import collections, glob, json, os, re, sys, zlib
import numpy as np
sys.path.insert(0, "pilots")
import hporl_v2 as h2
from scipy.stats import rankdata

ROOT = _paths.DATA + "/hpo_rl_bench/data_hpo_rl_bench"
NAME = re.compile(r"^(?P<env>.+?)_(?P<alg>PPO|DQN|SAC)_(?P<body>.+)_seed(?P<seed>\d+)(?:_eval)?\.json$")
STATIC = re.compile(r"^(?:random_)?[a-z]+_-?\d+(?:\.\d+)?(?:_[a-z]+_-?\d+(?:\.\d+)?)*$")
R = 2000


def load_env(alg, env, need_complete=True):
    dirs = sorted(glob.glob(f"{ROOT}/{alg}/{env}_[0-9]"))
    if need_complete:  # seed-set directories still being downloaded are left out, the complete ones are used
        dirs = [d for d in dirs if os.path.exists(d + "/.complete")]
    if not dirs:
        return None, "incomplete download"
    runs = collections.defaultdict(dict)
    for d in dirs:
        for root, _, files in os.walk(d):
            for n in files:
                m = NAME.match(n)
                if not m or not STATIC.match(m["body"]): continue
                key = (re.sub(r"_-?\d+(?:\.\d+)?", "", m["body"]), m["body"]); s = int(m["seed"])
                if s in runs[key]: continue
                try:
                    r = json.load(open(os.path.join(root, n)))["returns_eval"]
                except Exception:
                    continue
                if len(r) < 20: continue
                runs[key][s] = np.asarray(r, float)
    # Align runs on evaluation count. Evaluations are equally spaced in environment steps within an environment, but
    # some runs are twice as long as others (e.g. 200 vs 100 evaluations) and a few are cut short. N = the shortest
    # length that at least a quarter of the runs have; longer runs are cut to their first N evaluations, shorter
    # runs are dropped. Checkpoints are evaluations N/10, 2N/10, ..., N.
    lens = np.array([len(v) for d_ in runs.values() for v in d_.values()])
    if lens.size == 0:
        return None, "no static runs found"
    vals, cnts = np.unique(lens, return_counts=True)
    if not (cnts >= 0.25 * lens.size).any():  # e.g. DQN on Atari: most runs stop at a different, early point
        return None, f"ragged run lengths: no length shared by a quarter of the runs (median {int(np.median(lens))} of max {int(lens.max())} evaluations)"
    N = int(vals[cnts >= 0.25 * lens.size].min())
    idx = (np.arange(1, 11) * N) // 10 - 1; n_short = int((lens < N).sum()); n_long = int((lens > N).sum())
    for key in list(runs):
        runs[key] = {s_: v[idx] for s_, v in runs[key].items() if len(v) >= N}
    best = (None, None, None)
    for layout in sorted({k[0] for k in runs}):
        cfgs = [k for k in runs if k[0] == layout]; cnt = collections.Counter(s for k in cfgs for s in runs[k])
        for share in (0.95, 0.70):  # 0.70 admits designs where a block of configurations has extra seeds (PPO Pong)
            seeds = sorted(s for s, c in cnt.items() if c >= share * len(cfgs)); keep = sorted(k for k in cfgs if all(s in runs[k] for s in seeds))
            if len(seeds) >= 4 and len(keep) >= 100 and (best[0] is None or len(keep) * len(seeds) > best[0].shape[0] * best[0].shape[1]):
                best = (np.array([[runs[k][s] for s in seeds] for k in keep]), layout, seeds)
    if best[0] is None:
        return None, "no layout with at least 4 shared seeds and 100 complete configurations"
    return best[0], f"dirs={[os.path.basename(d) for d in dirs]} layout={best[1]} seeds={best[2]} evals_used={N} runs_cut_short_dropped={n_short} longer_runs_truncated={n_long}"


def icc(F):
    S = F.shape[1]; msb = S * F.mean(1).var(ddof=1); msw = F.var(1, ddof=1).mean(); sb = max((msb - msw) / S, 0)
    return sb / (sb + msw + 1e-12)


def icc_topq_crossfit(F, rng, nsplit=40):
    """Top quarter chosen on one subset of seeds, reliability estimated on the remaining seeds.
    Choosing and estimating on the same seeds biases the estimate DOWN (the selected means are squeezed together);
    choosing on few separate seeds biases it UP (the selected set is wider than the true top quarter). The two
    together bracket the value; with many seeds (RL-2) they coincide."""
    C, S = F.shape; nP = max(2, (2 * S) // 5); out = []
    for _ in range(nsplit):
        perm = rng.permutation(S); P, Q = perm[:nP], perm[nP:]
        top = np.argsort(-F[:, P].mean(1) + 1e-9 * rng.standard_normal(C))[: C // 4]; out.append(icc(F[top][:, Q]))
    return float(np.mean(out))


def analyse(Y, rng):
    """hporl_v2.analyse with a seed split that depends on how many seeds there are."""
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    Y = np.maximum(np.where(np.isfinite(Y), Y, fl), fl); C, S, T = Y.shape; nA = 3 if S == 5 else min(5, S // 2)
    F = Y[:, :, -1]

    top = np.argsort(-F.mean(1))[: C // 4]
    out = {"n_cfg": C, "n_seeds": S, "n_sel": nA, "icc_all": icc(F), "icc_topq": icc(F[top]), "icc_topq_crossfit": icc_topq_crossfit(F, rng), "frac_at_max": float((F.mean(1) >= F.mean(1).max() - 1e-9).mean())}
    acc = {}; PER = 0.1 + 0.2 / 3 + 0.7 / 9; budgets = [b for b in (15, 30, 60) if int(b / PER) <= C]; out["budgets"] = budgets
    for _ in range(R):
        perm = rng.permutation(S); A, B = perm[:nA], perm[nA:]
        truth = Y[:, B, -1].mean(1); pr = (rankdata(truth) - 1) / (C - 1); scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        for t in (0, 2, 4, 9):
            acc.setdefault(f"rank_t{t+1}", []).append(h2.sp(Y[:, A[0], t], truth))
        acc.setdefault("obs_early_final", []).append(h2.sp(Y[:, A[0], 0], Y[:, A[0], -1]))
        order = rng.permutation(C)
        for k in (8, 16, 64):
            idx = order[:k]
            for n in (1, 3) + ((5,) if nA >= 5 else ()):
                X = Y[idx][:, A[:n], -1]; b = h2.argmax_rand(X.mean(1), rng)
                acc.setdefault(f"infl_k{k}_n{n}", []).append((X[b].mean() - truth[idx[b]]) / scale)
        for Bud in budgets:
            sel = {}
            for n in (1, 2, 3) + ((5,) if nA >= 5 else ()):
                idx = order[: Bud // n]; sel[n] = pr[idx[h2.argmax_rand(Y[idx][:, A[:n], -1].mean(1), rng)]]
            idx = order[: int(Bud / PER)]
            for r in (1, 3):
                sc = Y[idx, A[0], r - 1] + 1e-9 * rng.standard_normal(len(idx)); idx = idx[np.argsort(-sc)[: max(1, len(idx) // 3)]]
            sh = pr[idx[h2.argmax_rand(Y[idx, A[0], -1], rng)]]
            acc.setdefault(f"RS1_B{Bud}", []).append(sel[1]); acc.setdefault(f"SHmRS1_B{Bud}", []).append(sh - sel[1])
            for n in sel:
                if n > 1: acc.setdefault(f"n{n}m1_B{Bud}", []).append(sel[n] - sel[1])
    for k, v in acc.items():
        v = np.asarray(v, float); out[k] = float(np.nanmean(v)); out[k + "_se"] = float(np.nanstd(v, ddof=1) / np.sqrt(max(1, np.isfinite(v).sum())))
    return out


if __name__ == "__main__":
    algs = sys.argv[1:] or ["PPO", "DQN", "SAC"]
    res = json.load(open("pilots/out/hporl_v3.json")) if os.path.exists("pilots/out/hporl_v3.json") else {}
    for alg in algs:
        envs = sorted({os.path.basename(d)[:-2] for d in glob.glob(f"{ROOT}/{alg}/*_[0-9]")})
        for env in envs:
            Y, note = load_env(alg, env)
            if Y is None or Y.shape[0] < 100:
                print(f"{alg:4s} {env:18s} skipped: {note if Y is None else 'only %d complete configurations' % Y.shape[0]}", flush=True); continue
            rng = np.random.default_rng([2028, zlib.crc32(f"{alg}|{env}".encode())])  # per landscape: independent of run order
            r = analyse(Y, rng); r["note"] = note; res[f"{alg}|{env}"] = r
            print(f"{alg:4s} {env:18s} C={r['n_cfg']:4d} S={r['n_seeds']:2d} ICC {r['icc_all']:.2f}/{r['icc_topq']:.2f}~{r['icc_topq_crossfit']:.2f} rank@10/100% {r['rank_t1']:.2f}/{r['rank_t10']:.2f} obs {r['obs_early_final']:.2f} "
                  f"infl k8 n1/n3 {r['infl_k8_n1']:.2f}/{r['infl_k8_n3']:.2f} k64 n1/n3 {r['infl_k64_n1']:.2f}/{r['infl_k64_n3']:.2f} | SH-RS1 "
                  + " ".join(f"B{b}:{r[f'SHmRS1_B{b}']:+.3f}±{1.96*r[f'SHmRS1_B{b}_se']:.3f}" for b in r["budgets"]) + " | 2-1 " + " ".join(f"B{b}:{r[f'n2m1_B{b}']:+.3f}" for b in r["budgets"]) + f" | {note}", flush=True)
            json.dump(res, open("pilots/out/hporl_v3.json", "w"), indent=1)
