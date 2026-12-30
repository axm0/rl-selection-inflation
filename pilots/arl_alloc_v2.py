"""Budget-allocation strategies on RL-1 (ARLBench).

Differences from the first version of this script, which is not in the repository: the clipped loader of arl_v2.py; one configuration permutation and one seed split per
repetition shared by every strategy (common random numbers, strategies use prefixes or consecutive chunks of the same
permutation); only budget/strategy cells that fit inside the 256-configuration pool; paired differences from one-seed
random search with intervals from a bootstrap that resamples environments.

Cost unit: one full training run = 1; a run stopped at checkpoint t of 10 costs t/10; resuming costs only the extra
checkpoints. Every strategy returns one configuration and has paid for at least one full run of it.

Strategies
  RSn       random search, n seeds per configuration, full length
  SH3       successive halving, one seed, keep a third at 10% and at 30% of training
  HB        three brackets (start at 10%, 30%, 100%) with a third of the budget each; best observed final score wins
  FIX(n,f)  n seeds, every run stopped at checkpoint f, winner finished
  LODO-FIX  the FIX cell that was best on the other domains (leave one domain out)
  PILOT(t)  a third of the budget as full-length one-seed runs; compute the rank correlation between those runs'
            10% and final scores; if it is at least t, spend the rest on SH3, otherwise on more full-length runs;
            best observed final score wins.  PILOT-LODO picks t on the other domains.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "pilots")
from arl_v2 import load, sp

R, T = 300, 10
rng = np.random.default_rng(23)
BUDGETS = (15, 30, 60)
NS, FS = (1, 2, 3, 5), (1, 2, 3, 4, 5, 6, 7, 8)
TAUS = (-2.0, 0.0, 0.2, 0.4, 0.6, 0.8, 2.0)      # -2 = always SH3 after the pilot, 2 = always random search
PER_SH = 0.1 + 0.2 / 3 + 0.7 / 9


def sh_pick(y1, idx):
    """y1: one seed's scores (C, T). Returns chosen configuration and its observed final score."""
    for r in (1, 3):
        idx = idx[np.argsort(-y1[idx, r - 1], kind="stable")[: max(1, len(idx) // 3)]]
    b = idx[np.argmax(y1[idx, -1])]
    return b, y1[b, -1]


def run_landscape(Y):
    C, S, _ = Y.shape; acc = {}; rho_log = {B: [] for B in BUDGETS}
    for _ in range(R):
        perm = rng.permutation(S); A = perm[: S // 2]; truth = Y[:, perm[S // 2:], -1].mean(1)
        pr = (rankdata(truth) - 1) / (C - 1); order = rng.permutation(C); y1 = Y[:, A[0], :]
        for B in BUDGETS:
            picks = {}
            for n in NS:
                idx = order[: B // n]; picks[f"RS{n}"] = idx[np.argmax(Y[idx][:, A[:n], -1].mean(1))]
            picks["SH3"] = sh_pick(y1, order[: int(B / PER_SH)])[0]
            # HB: consecutive chunks of the permutation
            b3 = B / 3; k_a = int(b3 / PER_SH); k_b = int(b3 / (0.3 + 0.7 / 3)); k_c = int(b3)
            ca = sh_pick(y1, order[:k_a]); ib = order[k_a: k_a + k_b]
            ib2 = ib[np.argsort(-y1[ib, 2], kind="stable")[: max(1, len(ib) // 3)]]; cb = (ib2[np.argmax(y1[ib2, -1])], y1[ib2, -1].max())
            ic = order[k_a + k_b: k_a + k_b + k_c]; cc = (ic[np.argmax(y1[ic, -1])], y1[ic, -1].max())
            picks["HB"] = max((ca, cb, cc), key=lambda c: c[1])[0]
            for n in NS:
                for f in FS:
                    k = int((B - n * (1 - f / T)) // (n * f / T))
                    if 2 <= k <= C:
                        idx = order[:k]; picks[f"FIX_{n}_{f}"] = idx[np.argmax(Y[idx][:, A[:n], f - 1].mean(1))]
            # PILOT
            kp = B // 3; ip = order[:kp]; rho = sp(y1[ip, 0], y1[ip, -1]); rho = -1.0 if not np.isfinite(rho) else rho
            rho_log[B].append(rho); rest = B - kp
            p_best = (ip[np.argmax(y1[ip, -1])], y1[ip, -1].max())
            i_rs = order[kp: kp + rest]; rs_best = (i_rs[np.argmax(y1[i_rs, -1])], y1[i_rs, -1].max())
            sh_best = sh_pick(y1, order[kp: kp + int(rest / PER_SH)])
            for tau in TAUS:
                second = sh_best if rho >= tau else rs_best
                picks[f"PILOT_{tau}"] = max((p_best, second), key=lambda c: c[1])[0]
            for k, c in picks.items():
                acc.setdefault(f"{B}|{k}", []).append(pr[c])
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    for B in BUDGETS:
        out[f"{B}|pilot_rho_mean"] = float(np.mean(rho_log[B]))
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")); res = {}
    for f in files:
        name = os.path.basename(f)[:-4]; Y, _, _ = load(f)
        if np.ptp(Y[:, :, -1]) < 1e-12:
            print(name, "constant, skipped"); continue
        res[name] = run_landscape(Y); print(name, "done", flush=True)
    json.dump(res, open("pilots/out/arl_alloc_v2.json", "w"), indent=1)
    names = list(res); env = np.array([n.rsplit("_", 1)[0] for n in names]); envs = sorted(set(env))
    dom = np.array([n.split("_")[0] for n in names]); doms = sorted(set(dom)); brng = np.random.default_rng(7)

    def ci(v):
        v = np.asarray(v, float); boots = []
        for _ in range(4000):
            pick = brng.choice(len(envs), len(envs)); idx = np.concatenate([np.where(env == envs[i])[0] for i in pick]); boots.append(v[idx].mean())
        return "%+.3f [%+.3f, %+.3f]" % (v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5))

    def lodo(B, keys):
        """per-landscape score of the key that is best on the other domains; also which keys were chosen"""
        v = np.zeros(len(names)); chosen = set()
        for d in doms:
            tr = np.where(dom != d)[0]; te = np.where(dom == d)[0]
            best = max(keys, key=lambda k: np.mean([res[names[i]][f"{B}|{k}"] for i in tr])); chosen.add(best)
            for i in te:
                v[i] = res[names[i]][f"{B}|{best}"]
        return v, sorted(chosen)

    print(f"\n{len(names)} landscapes, {len(envs)} environments, {len(doms)} domains; differences are from RS1 in percentile rank of the chosen configuration [95% CI, environments resampled]")
    for B in BUDGETS:
        g = lambda k: np.array([res[n][f"{B}|{k}"] for n in names]); base = g("RS1")
        print(f"\nBudget {B}: RS1 level {base.mean():.3f}; mean pilot correlation {np.mean([res[n][f'{B}|pilot_rho_mean'] for n in names]):.2f}")
        for k in ("RS2", "RS3", "RS5", "SH3", "HB"):
            print(f"   {k:28s} {ci(g(k) - base)}   better in {(g(k) > base).sum()}/{len(names)}")
        fixkeys = [k.split("|")[1] for k in res[names[0]] if k.startswith(f"{B}|FIX")]
        v, ch = lodo(B, fixkeys); print(f"   {'LODO-FIX':28s} {ci(v - base)}   better in {(v > base).sum()}/{len(names)}   chosen {ch}")
        orc = np.array([max(res[n][f"{B}|{k}"] for k in fixkeys) for n in names]); print(f"   {'FIX, best per landscape*':28s} {ci(orc - base)}")
        for tau in TAUS:
            lab = "PILOT always SH3" if tau < -1 else "PILOT always RS (=RS1)" if tau > 1 else f"PILOT tau={tau}"
            print(f"   {lab:28s} {ci(g(f'PILOT_{tau}') - base)}   vs SH3 {ci(g(f'PILOT_{tau}') - g('SH3'))}")
        v, ch = lodo(B, [f"PILOT_{t}" for t in TAUS]); print(f"   {'PILOT-LODO':28s} {ci(v - base)}   vs SH3 {ci(v - g('SH3'))}   better than RS1 in {(v > base).sum()}, than SH3 in {(v > g('SH3')).sum()} of {len(names)}   chosen {ch}")
        best2 = np.maximum(base, g("SH3")); print(f"   {'best of RS1/SH3 per landscape*':28s} {ci(best2 - base)}   (* hindsight, not attainable)")
