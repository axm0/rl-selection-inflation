"""Dependence between landscapes.

Run from the repository root:  python -I pilots/rev5_dependence.py > pilots/out/rev5_dependence.log
Writes pilots/out/rev5_dependence.json. Imports the loaders and the vectorised kernel from rev5_budgets.py (which
imports arl_v2.load and arl_shrink_v2.load_rl2). Reads hporl_v3.json for the RL-3 sign counts. Modifies nothing.

Part (a)  Which landscapes share configurations, and an "effective number of independent landscapes".
          Configurations are matched across landscapes by hyperparameter values (KEYS below), not by row number.
          For each group of landscapes that share configurations: the matrix of configuration true means
          (mean final return over all seeds: 10 on RL-1, 50 on RL-2), the Spearman correlation between landscapes
          across configurations (Pearson also reported), and from the correlation matrix K with eigenvalues l_i
            participation ratio   (sum l)^2 / sum l^2  =  L^2 / sum_ij K_ij^2   (the two formulas are one number)
            entropy rank          exp(-sum p log p), p = l / sum l
            Kish size for a mean  L^2 / sum_ij K_ij    (signed: what an equally weighted mean of L unit-variance
                                  quantities with this correlation would have as an effective sample size)
          "Overall" puts the groups in one block-diagonal matrix: correlation between landscapes that share no
          configurations cannot be measured this way and is set to zero, so the overall figure is an upper bound.
          Also: the same after dividing each correlation by sqrt(reliability_i * reliability_j) of the configuration
          means (split-half over seeds, Spearman-Brown), a null value from shuffling configurations within each
          landscape, and a bootstrap interval from resampling configurations.
Part (b)  Key RL-1 intervals under four resampling schemes:
            (i)   landscapes resampled independently              (42 units)
            (ii)  environments resampled, landscapes kept together (21 clusters; the original interval)
            (iii) environment domains resampled                   (5 clusters: atari, box2d, brax, cc, minigrid)
            (iv)  domains resampled AND configurations resampled with replacement within each shared table, the
                  same resample for every landscape that shares the table (one table per algorithm: PPO 21
                  landscapes, DQN 13, SAC 8); every statistic is recomputed on the resampled pool with R_INNER
                  repetitions, and the Monte Carlo error this adds is removed from the spread before the
                  percentiles are taken (the uncorrected interval is saved as iv_raw).
          Not resampled in any scheme: the 10 seeds of a landscape.
Part (c)  What a Monte Carlo standard error over repetitions measures: the count of landscapes "beyond 1.96 Monte
          Carlo standard errors" as a function of the number of repetitions, against plain sign counts and sign tests.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys, time
import numpy as np, pandas as pd
from scipy.stats import rankdata, t as student_t
sys.path.insert(0, "pilots")
import rev5_budgets as rb
from rev5_budgets import Draw, seed_mean, pct_rank, pick_best, sh_pick, spearman_rows, cluster_ci, sign_summary, fmt, T
from rl2_files import rl2_files

R_POINT = 2000        # repetitions per landscape for the point estimates
N_CFG_BOOT = 300      # configuration resamples for scheme (iv)
R_INNER = 120         # repetitions per landscape inside each configuration resample
N_BOOT = 4000         # cluster resamples for schemes (i) to (iii)
KEYS = {("RL-1", "ppo"): ("learning_rate", "clip_eps"), ("RL-1", "dqn"): ("learning_rate", "initial_epsilon"), ("RL-1", "sac"): ("learning_rate", "reward_scale"),
        ("RL-2", "ppo"): ("learning_rate", "clip_eps"), ("RL-2", "dqn"): ("learning_rate", "initial_epsilon"), ("RL-2", "sac"): ("learning_rate", "tau")}
QUANT = [("rank1", "one-run ranking vs truth (Spearman)", "median"), ("infl64_n1", "inflation, best of 64, 1 seed", "median"), ("infl64_n3", "inflation, best of 64, 3 seeds", "median"),
         ("infl64_n5", "inflation, best of 64, 5 seeds", "median"), ("sh_15", "successive halving minus RS1, budget 15", "mean"), ("n2_15", "2 seeds minus 1, budget 15", "mean"),
         # further cells whose draft intervals sit close to zero
         ("sh_30", "successive halving minus RS1, budget 30", "mean"), ("sh_60", "successive halving minus RS1, budget 60", "mean"), ("n2_30", "2 seeds minus 1, budget 30", "mean"),
         ("n2_60", "2 seeds minus 1, budget 60", "mean"), ("n5_15", "5 seeds minus 1, budget 15", "mean"), ("n5_60", "5 seeds minus 1, budget 60", "mean"), ("stop7_15", "stop at 70% minus RS1, budget 15", "mean")]
MAIN = ("rank1", "infl64_n1", "infl64_n3", "infl64_n5", "sh_15", "n2_15")
STAT = {"mean": np.nanmean, "median": np.nanmedian}


# ----------------------------------------------------------------------------------------------- (a)
def tables(collection):
    """name -> (hyperparameter table in the row order of the loaded array, key strings)"""
    out = {}
    if collection == "RL-1":
        for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
            n = os.path.basename(f)[:-4]; d = pd.read_csv(f, usecols=lambda c: c == "config_id" or c.startswith("hp_config"))
            out[n] = d.drop_duplicates("config_id").sort_values("config_id").reset_index(drop=True)      # arl_v2.load orders configurations by config_id
    else:
        for f in rl2_files():
            out[os.path.basename(f)[:-4]] = pd.read_csv(f, usecols=lambda c: c == "config_id" or c.startswith("hp_config"))   # load_rl2 keeps file order
    return out


def keys_of(tab, cols):
    return np.array(["|".join("%.8e" % float(v) for v in row) for row in tab[["hp_config." + c for c in cols]].to_numpy()])


def col_sig(col):
    try:
        return np.round(col.to_numpy().astype(float), 8).tolist().__repr__()
    except (TypeError, ValueError):
        return col.astype(str).tolist().__repr__()


def neff(K):
    L = K.shape[0]; lam = np.clip(np.linalg.eigvalsh(K), 0, None); p = lam / lam.sum(); p = p[p > 0]; off = K[~np.eye(L, dtype=bool)]
    srt = np.sort(lam)[::-1]
    return {"L": L, "participation_ratio": float(L ** 2 / (K ** 2).sum()), "entropy_rank": float(np.exp(-(p * np.log(p)).sum())), "kish_for_mean": float(L ** 2 / K.sum()) if K.sum() > 0 else float("nan"),
            "eigenvalues_above_1": int((lam > 1).sum()), "components_for_90pct": int(np.searchsorted(np.cumsum(srt) / srt.sum(), 0.9) + 1),
            "mean_offdiag": float(off.mean()) if L > 1 else float("nan"), "mean_abs_offdiag": float(np.abs(off).mean()) if L > 1 else float("nan"), "top_eigenvalue_share": float(srt[0] / srt.sum())}


def corr_matrix(M, rank=True):
    """pairwise-complete correlation of the columns of M (rows = configurations, nan = configuration absent)"""
    L = M.shape[1]; K = np.eye(L)
    for i in range(L):
        for j in range(i + 1, L):
            ok = np.isfinite(M[:, i]) & np.isfinite(M[:, j])
            if ok.sum() < 10:
                K[i, j] = K[j, i] = 0.0; continue
            a, b = (rankdata(M[ok, i]), rankdata(M[ok, j])) if rank else (M[ok, i], M[ok, j])
            K[i, j] = K[j, i] = 0.0 if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12 else np.corrcoef(a, b)[0, 1]
    return K


def block_diag(blocks):
    L = sum(b.shape[0] for b in blocks); K = np.zeros((L, L)); i = 0
    for b in blocks:
        K[i:i + b.shape[0], i:i + b.shape[0]] = b; i += b.shape[0]
    return K


def split_half_reliability(F, rng, nsplit=100):
    """reliability of a landscape's all-seed configuration means as a ranking: Spearman between the means of two random
    halves of the seeds, stepped up to the full seed count (Spearman-Brown)"""
    S = F.shape[1]; r = []
    for _ in range(nsplit):
        p = rng.permutation(S); a, b = F[:, p[: S // 2]].mean(1), F[:, p[S // 2:]].mean(1)
        if np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12:
            r.append(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    r = float(np.mean(r)) if r else float("nan")
    return 2 * r / (1 + r)


def part_a(collection, L, meta):
    tabs = tables(collection); rng = np.random.default_rng([rb.SEED, 41, len(L)]); out = {"groups": {}, "table_structure": {}}
    final = {n: (Y[:, :, -1] if Y.ndim == 3 else Y) for n, Y in L.items()}
    print(f"\n{collection}: {len(L)} landscapes")
    blocks, blocks_dis, blocks_p, order_names, per_alg = [], [], [], [], {}
    for alg in ("ppo", "dqn", "sac"):
        names = [n for n in L if meta(n)["alg"] == alg]; kc = KEYS[(collection, alg)]
        K_ = {n: keys_of(tabs[n], kc) for n in names}
        assert all(len(set(K_[n])) == len(K_[n]) == final[n].shape[0] for n in names), "configuration keys are not unique"
        allk = sorted(set().union(*[set(K_[n]) for n in names])); pos = {k: i for i, k in enumerate(allk)}
        M = np.full((len(allk), len(names)), np.nan)
        for j, n in enumerate(names):
            M[[pos[k] for k in K_[n]], j] = final[n].mean(1)
        share = np.array([[len(set(K_[a]) & set(K_[b])) for b in names] for a in names])
        # which hyperparameter columns agree on the matched configurations (reference: first landscape of each exact-table class)
        hp = [c for c in tabs[names[0]].columns if c.startswith("hp_config")]; exact = {}
        for n in names:
            srt = tabs[n].set_index(pd.Index(K_[n])).sort_index(); sig = tuple(sorted(K_[n])) + tuple(col_sig(srt[c]) for c in hp if c in srt.columns)
            exact.setdefault(hash(sig), []).append(n)
        ref = names[0]; differ = {}
        for n in names:
            a = tabs[ref].set_index(pd.Index(K_[ref])); b = tabs[n].set_index(pd.Index(K_[n])); common = a.index.intersection(b.index); dis = []
            for c in hp:
                if c not in b.columns or len(common) == 0:
                    continue
                x, y = a.loc[common, c].to_numpy(), b.loc[common, c].to_numpy()
                try:
                    same = np.allclose(x.astype(float), y.astype(float), rtol=1e-6, equal_nan=True)
                except (TypeError, ValueError):
                    same = bool((x.astype(str) == y.astype(str)).all())
                if not same:
                    dis.append(c[10:])
            differ.setdefault(tuple(dis) if len(common) else ("no shared configuration",), []).append(n)
        sameid = all(len(K_[n]) == len(K_[ref]) and bool((tabs[n]["config_id"].to_numpy() == tabs[ref]["config_id"].to_numpy()).all()) and bool((K_[n] == K_[ref]).all()) for n in names) if collection == "RL-1" else None
        print(f" {alg.upper()}: {len(names)} landscapes, {len(allk)} distinct configurations in total (matched on {kc}); {len(hp)} hyperparameters; pool sizes {sorted(set(final[n].shape[0] for n in names))}")
        print(f"   byte-identical hyperparameter tables: {len(exact)} classes of sizes {sorted((len(v) for v in exact.values()), reverse=True)}")
        for dis, v in differ.items():
            print(f"   against {ref}: columns that differ on matched configurations {list(dis) if dis else 'none'}: {len(v)} landscapes ({', '.join(v)})")
        if collection == "RL-1":
            print(f"   configuration i (config_id) is the same draw in every {alg.upper()} landscape: {sameid}")
        print(f"   shared configurations between pairs: min {share[~np.eye(len(names), dtype=bool)].min() if len(names) > 1 else 'n/a'}, max {share[~np.eye(len(names), dtype=bool)].max() if len(names) > 1 else 'n/a'}")
        # connected components of "shares at least 10 configurations"
        comp = list(range(len(names)))
        for i in range(len(names)):
            for j in range(len(names)):
                if share[i, j] >= 10 and comp[i] != comp[j]:
                    old = comp[j]; comp = [comp[i] if c == old else c for c in comp]
        Ks = corr_matrix(M, True); Kp = corr_matrix(M, False)
        rel = np.array([split_half_reliability(final[n], rng) for n in names]); Kd = np.clip(Ks / np.sqrt(np.outer(rel, rel)), -1, 1); np.fill_diagonal(Kd, 1.0)
        null = []
        for _ in range(200):
            Mn = np.column_stack([np.where(np.isfinite(M[:, j]), M[:, j], np.nan)[rng.permutation(M.shape[0])] for j in range(M.shape[1])]); null.append(neff(corr_matrix(Mn))["participation_ratio"])
        boot = []
        for _ in range(300):
            boot.append(neff(corr_matrix(M[rng.integers(0, M.shape[0], M.shape[0])]))["participation_ratio"])
        e = neff(Ks); e.update({"participation_ratio_pearson": neff(Kp)["participation_ratio"], "participation_ratio_disattenuated": neff(Kd)["participation_ratio"], "kish_for_mean_disattenuated": neff(Kd)["kish_for_mean"],
                                "participation_ratio_null_shuffled": float(np.mean(null)), "participation_ratio_boot_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                "reliability_of_config_means_median": float(np.median(rel)), "n_components_sharing_configs": len(set(comp)), "landscapes": names, "corr_spearman": Ks.round(3).tolist()})
        per_alg[alg] = e; out["table_structure"][alg] = {"distinct_configurations": len(allk), "exact_table_classes": sorted((len(v) for v in exact.values()), reverse=True), "differing_columns_vs_first": {", ".join(k) or "none": v for k, v in differ.items()}, "pairwise_shared_min": int(share.min())}
        print(f"   effective number of independent landscapes (Spearman): participation ratio {e['participation_ratio']:.1f} of {len(names)} [bootstrap over configurations {e['participation_ratio_boot_ci'][0]:.1f}, {e['participation_ratio_boot_ci'][1]:.1f}]; "
              f"shuffled-configuration null {e['participation_ratio_null_shuffled']:.1f}; after correcting for seed noise in the means {e['participation_ratio_disattenuated']:.1f}; Pearson {e['participation_ratio_pearson']:.1f}")
        print(f"   entropy rank {e['entropy_rank']:.1f}; Kish size for a mean {e['kish_for_mean']:.1f} (corrected {e['kish_for_mean_disattenuated']:.1f}); eigenvalues above 1: {e['eigenvalues_above_1']}; components for 90% of variance: {e['components_for_90pct']}; "
              f"largest eigenvalue's share {e['top_eigenvalue_share']:.2f}; mean correlation between landscapes {e['mean_offdiag']:+.2f} (mean absolute {e['mean_abs_offdiag']:.2f}); median reliability of configuration means {e['reliability_of_config_means_median']:.2f}")
        blocks.append(Ks); blocks_dis.append(Kd); blocks_p.append(Kp); order_names += names
    K = block_diag(blocks); Kd = block_diag(blocks_dis); e = neff(K); ed = neff(Kd)
    # sensitivity: landscapes of the same environment under different algorithms treated as perfectly dependent
    envs = [meta(n)["env"] for n in order_names]; K1 = K.copy()
    for i in range(len(envs)):
        for j in range(len(envs)):
            if i != j and envs[i] == envs[j]:
                K1[i, j] = 1.0
    out["overall"] = {"block_diagonal": e, "block_diagonal_disattenuated": ed, "sum_of_group_participation_ratios": float(sum(per_alg[a]["participation_ratio"] for a in per_alg)),
                      "same_environment_set_to_1_participation_ratio": float(len(envs) ** 2 / (K1 ** 2).sum()), "same_environment_set_to_1_kish": float(len(envs) ** 2 / K1.sum()),
                      "n_environments": len(set(envs)), "n_domains": len(set(meta(n)["domain"] for n in order_names))}
    print(f" OVERALL ({len(order_names)} landscapes; correlation between algorithms set to zero, so an upper bound): participation ratio {e['participation_ratio']:.1f}, corrected for seed noise {ed['participation_ratio']:.1f}; entropy rank {e['entropy_rank']:.1f}; "
          f"Kish size for a mean {e['kish_for_mean']:.1f} (corrected {ed['kish_for_mean']:.1f}); eigenvalues above 1: {e['eigenvalues_above_1']}; components for 90%: {e['components_for_90pct']}")
    print(f"   if landscapes of the same environment under different algorithms were perfectly dependent as well: participation ratio {out['overall']['same_environment_set_to_1_participation_ratio']:.1f}, Kish {out['overall']['same_environment_set_to_1_kish']:.1f}"
          f"   | for reference: {out['overall']['n_environments']} environments, {out['overall']['n_domains']} domains")
    out["per_algorithm"] = per_alg
    return out


# ----------------------------------------------------------------------------------------------- (b)
def rl1_stats(Y, rng, R, draw=None, want=None):
    """per-repetition values of the quantities in QUANT (all of them, or those named in want) for one RL-1 landscape (C, S, T)"""
    want = set(want or [q for q, _, _ in QUANT]); C, S, _ = Y.shape; d = draw or Draw(rng, R, C, S); F = Y[:, :, -1]
    truth = seed_mean(F, d.perm[:, S // 2:]); rk = rankdata(truth, axis=1); pr = (rk - 1) / (C - 1); o = {}
    G = {t: Y[:, d.perm[:, 0], t - 1].T for t in (1, 3, 7, T)}; M = {1: G[T]}
    if "rank1" in want:                              # Spearman of one seed's final scores with the truth, per repetition
        rx = rankdata(G[T], axis=1); rx -= rx.mean(1, keepdims=True); ry = rk - rk.mean(1, keepdims=True); den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            o["rank1"] = np.where(den > 1e-12, (rx * ry).sum(1) / den, np.nan)
    if any(q.startswith("infl") for q in want):
        scale = np.percentile(truth, 95, axis=1) - np.median(truth, axis=1) + 1e-12
        for n in (1, 3, 5):
            M.setdefault(n, seed_mean(F, d.perm[:, :n])); c = pick_best(M[n], d.order[:, :64]); o[f"infl64_n{n}"] = (M[n][d.rows, c] - truth[d.rows, c]) / scale
    for B in (15, 30, 60):
        if not any(q.endswith(f"_{B}") for q in want):
            continue
        rs = pr[d.rows, pick_best(M[1], d.order[:, :B])]
        if f"sh_{B}" in want:
            o[f"sh_{B}"] = pr[d.rows, sh_pick(G, d.order, B)] - rs
        for n in (2, 5):
            if f"n{n}_{B}" in want:
                M.setdefault(n, seed_mean(F, d.perm[:, :n])); o[f"n{n}_{B}"] = pr[d.rows, pick_best(M[n], d.order[:, :B // n])] - rs
        if f"stop7_{B}" in want:
            o[f"stop7_{B}"] = pr[d.rows, pick_best(G[7], d.order[:, :int((B - 0.3) / 0.7)])] - rs
    return o


def cr_t_interval(v, clusters):
    """cluster-robust t interval for a mean: clusters as units, G - 1 degrees of freedom"""
    v = np.asarray(v, float); cl = np.asarray(clusters); labs = sorted(set(cl.tolist())); G = len(labs); m = v.mean()
    s = np.array([(v[cl == l] - m).sum() for l in labs]); se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / len(v); h = student_t.ppf(0.975, G - 1) * se
    return [float(m - h), float(m + h)]


if __name__ == "__main__":
    t0 = time.time(); res = {"settings": {"R_point": R_POINT, "n_config_resamples": N_CFG_BOOT, "R_inner": R_INNER, "n_cluster_resamples": N_BOOT, "seed": rb.SEED}}
    L1 = rb.rl1_landscapes(); L2 = rb.rl2_landscapes(); names = list(L1)
    alg = np.array([rb.rl1_meta(n)["alg"] for n in names]); env = np.array([rb.rl1_meta(n)["env"] for n in names]); dom = np.array([rb.rl1_meta(n)["domain"] for n in names])

    print("PART (a): shared configuration tables and the effective number of independent landscapes")
    res["a"] = {"RL-1": part_a("RL-1", L1, rb.rl1_meta), "RL-2": part_a("RL-2", L2, rb.rl2_meta)}
    e1 = sorted(set(env)); e2 = sorted({rb.rl2_meta(n)["env"] for n in L2}); exact = [e for e in e2 if e in e1]
    reimpl = [e for e in e2 if e not in e1 and e.replace("xland_", "minigrid_") in e1]; neither = [e for e in e2 if e not in exact and e not in reimpl]
    pairs1 = {(rb.rl1_meta(n)["alg"], rb.rl1_meta(n)["env"]) for n in L1}
    p2 = [(rb.rl2_meta(n)["alg"], rb.rl2_meta(n)["env"]) for n in L2]; p2_exact = [p for p in p2 if p in pairs1]; p2_re = [p for p in p2 if p not in pairs1 and (p[0], p[1].replace("xland_", "minigrid_")) in pairs1]
    print(f"\nRL-2 environments also in RL-1: {len(exact)} of {len(e2)} under the same name ({', '.join(exact)}); {len(reimpl)} more as the XLand re-implementation of a MiniGrid task of the same name ({', '.join(reimpl)}); not in RL-1: {', '.join(neither) or 'none'}")
    print(f"RL-2 algorithm-environment pairs also in RL-1: {len(p2_exact)} of {len(p2)} under the same name, {len(p2_re)} more through the XLand/MiniGrid correspondence, {len(p2) - len(p2_exact) - len(p2_re)} absent. The two collections share no configuration (no learning rate in common).")
    res["a"]["overlap"] = {"rl2_environments": e2, "same_name_in_rl1": exact, "xland_reimplementation_of_rl1_minigrid": reimpl, "not_in_rl1": neither, "pairs_same_name": len(p2_exact), "pairs_reimplementation": len(p2_re), "pairs_total": len(p2)}
    print(f"  [part (a) done, {time.time() - t0:.0f} s]", flush=True)

    # ---------------- (b)
    print(f"\nPART (b): RL-1 intervals under four resampling schemes ({R_POINT} repetitions per landscape for the point estimates)")
    per = {n: rl1_stats(L1[n], rb.rng_for(n, 5), R_POINT) for n in names}
    val = {q: np.array([np.nanmean(per[n][q]) for n in names]) for q, _, _ in QUANT}
    mcse = {q: np.array([np.nanstd(per[n][q], ddof=1) / np.sqrt(np.isfinite(per[n][q]).sum()) for n in names]) for q, _, _ in QUANT}
    # configuration resamples: one index vector per algorithm table and replicate, shared by every landscape of that algorithm
    brng = np.random.default_rng([rb.SEED, 77]); V = {q: np.full((N_CFG_BOOT, len(names)), np.nan) for q, _, _ in QUANT}; Vse2 = {q: np.zeros((N_CFG_BOOT, len(names))) for q, _, _ in QUANT}
    for b in range(N_CFG_BOOT):
        idx = {a: brng.integers(0, 256, 256) for a in ("ppo", "dqn", "sac")}
        for j, n in enumerate(names):
            o = rl1_stats(L1[n][idx[alg[j]]], rb.rng_for(n, 1000 + b), R_INNER)
            for q, _, _ in QUANT:
                V[q][b, j] = np.nanmean(o[q]); Vse2[q][b, j] = np.nanvar(o[q], ddof=1) / max(1, np.isfinite(o[q]).sum())
        if b % 100 == 99:
            print(f"  [{b + 1} configuration resamples, {time.time() - t0:.0f} s]", flush=True)
    members = {u: {l: np.where(lab == l)[0] for l in sorted(set(lab.tolist()))} for u, lab in (("env", env), ("dom", dom))}
    resb = {}
    print("  quantity | statistic | point (MC se) | (i) landscapes | (ii) environments | (iii) domains | (iv) domains + shared configurations | width relative to (ii): (i), (iii), (iv) | configurations only | environments + configurations | leave-one-domain-out range")
    for q, lab, st in QUANT:
        f = STAT[st]; v = val[q]; point = float(f(v))
        mc = float(np.std([f(v + np.random.default_rng(i).standard_normal(len(v)) * mcse[q]) for i in range(300)], ddof=1))      # MC se of the across-landscape statistic
        ci = {"i": cluster_ci(v, np.arange(len(v)), f, N_BOOT, 11)[1:], "ii": cluster_ci(v, env, f, N_BOOT, 12)[1:], "iii": cluster_ci(v, dom, f, N_BOOT, 13)[1:]}
        g = np.random.default_rng([rb.SEED, 99]); gn = np.random.default_rng([rb.SEED, 123]); L_ = len(names)
        B4 = {k: {"x": [], "xn": [], "mcv": []} for k in ("iv", "env_cfg", "cfg_only")}
        for b in range(N_CFG_BOOT):
            Eb = gn.standard_normal(L_) * np.sqrt(Vse2[q][b])        # an independent second copy of each landscape's inner Monte Carlo error
            for _ in range(10):                                      # ten domain (and environment) resamples per configuration resample
                for key, u in (("iv", "dom"), ("env_cfg", "env")):
                    m_ = list(members[u].values()); pick = np.concatenate([m_[k] for k in g.integers(0, len(m_), len(m_))]); wgt = np.bincount(pick, minlength=L_) / len(pick)
                    B4[key]["x"].append(f(V[q][b, pick])); B4[key]["xn"].append(f(V[q][b, pick] + Eb[pick])); B4[key]["mcv"].append(float((wgt ** 2 * Vse2[q][b]).sum()))
            B4["cfg_only"]["x"].append(f(V[q][b])); B4["cfg_only"]["xn"].append(f(V[q][b] + Eb)); B4["cfg_only"]["mcv"].append(float(Vse2[q][b].sum() / L_ ** 2))
        mc_share = {}
        for key, o_ in B4.items():
            # The resampled values carry inner Monte Carlo error (R_INNER repetitions), which widens the raw percentile interval. Its variance is known for a mean
            # (sum of squared weights times each landscape's Monte Carlo variance) and is estimated for a median by adding a second copy of the error and taking
            # the increase in variance. The deviations from the bootstrap mean are shrunk by sqrt(1 - Monte Carlo share) before the percentiles are taken.
            x = np.asarray(o_["x"], float); xn = np.asarray(o_["xn"], float); vx = float(np.nanvar(x, ddof=1))
            v_mc = float(np.mean(o_["mcv"])) if st == "mean" else max(float(np.nanvar(xn, ddof=1)) - vx, 0.0)
            k_ = np.sqrt(max(vx - v_mc, 0.0) / vx); y = np.nanmean(x) + k_ * (x - np.nanmean(x)); mc_share[key] = min(v_mc / vx, 1.0)
            ci[key + "_raw"] = [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]; ci[key] = [float(np.nanpercentile(y, 2.5)), float(np.nanpercentile(y, 97.5))]
        b_cfg = B4["cfg_only"]["x"]
        shift = float(np.nanmean(b_cfg) - point)     # the statistic on a resampled pool is not centred on the original pool's value
        ci["iv_recentred"] = [ci["iv"][0] - shift, ci["iv"][1] - shift]
        w = {k: c[1] - c[0] for k, c in ci.items()}
        lodo = [float(f(v[dom != d_])) for d_ in sorted(set(dom.tolist()))]
        inner_mc_sd = float(np.sqrt(np.mean([Vse2[q][b].sum() / len(names) ** 2 for b in range(N_CFG_BOOT)]))) if st == "mean" else float("nan")
        r = {"label": lab, "statistic": st, "point": point, "mc_se": mc, "ci": ci, "width": w, "width_ratio_to_ii": {k: w[k] / w["ii"] for k in w}, "config_resample_mean_minus_point": shift,
             "sd_configs_only_raw": float(np.nanstd(b_cfg, ddof=1)), "sd_configs_only_mc_corrected": float(np.nanstd(b_cfg, ddof=1) * np.sqrt(1 - mc_share["cfg_only"])), "inner_mc_sd_of_mean": inner_mc_sd,
             "inner_mc_share_of_bootstrap_variance": mc_share, "leave_one_domain_out": dict(zip(sorted(set(dom.tolist())), lodo)),
             "excludes_zero": {k: bool(c[0] > 0 or c[1] < 0) for k, c in ci.items()}, "signs": sign_summary(v), "per_landscape": dict(zip(names, v.round(5).tolist())),
             "other_statistic": {"name": "median" if st == "mean" else "mean", "value": float((np.nanmedian if st == "mean" else np.nanmean)(v))}}
        if st == "mean":
            r["cluster_robust_t"] = {"environments_20df": cr_t_interval(v, env), "domains_4df": cr_t_interval(v, dom)}
        resb[q] = r; dd = 3 if st == "mean" and abs(point) < 0.2 else 2
        I = lambda c: "[{:+.{d}f}, {:+.{d}f}]".format(c[0], c[1], d=dd)
        print("  " + " | ".join([f"{lab:40s}", f"{st:6s}", "{:+.{d}f} ({:.4f})".format(point, mc, d=dd), I(ci["i"]), I(ci["ii"]), I(ci["iii"]), I(ci["iv"]) + " (recentred " + I(ci["iv_recentred"]) + ")",
                                 f"{w['i'] / w['ii']:.2f}, {w['iii'] / w['ii']:.2f}, {w['iv'] / w['ii']:.2f} (raw {w['iv_raw'] / w['ii']:.2f}; Monte Carlo share of variance {mc_share['iv']:.2f})", I(ci["cfg_only"]), I(ci["env_cfg"]), "{:+.{d}f} to {:+.{d}f}".format(min(lodo), max(lodo), d=dd)]
                                + (["t intervals: environments " + I(r["cluster_robust_t"]["environments_20df"]) + ", domains " + I(r["cluster_robust_t"]["domains_4df"])] if st == "mean" else [])), flush=True)
    print("  Which intervals exclude zero, by scheme (i / ii / iii / iv / iv recentred / iv before the Monte Carlo correction):")
    for q, lab, st in QUANT:
        x = resb[q]["excludes_zero"]; print(f"    {lab:40s} " + " / ".join("yes" if x[k] else "NO" for k in ("i", "ii", "iii", "iv", "iv_recentred", "iv_raw")) + f"   | {resb[q]['other_statistic']['name']} {resb[q]['other_statistic']['value']:+.3f}; landscapes positive {resb[q]['signs']['positive']}, negative {resb[q]['signs']['negative']}")
    # dependence that the shared table induces in the statistics themselves: correlation, across configuration resamples, between landscapes
    print("  Correlation between landscapes of the fluctuation that resampling the shared configuration table causes in each statistic (within an algorithm; tables of different algorithms are resampled independently).")
    print("  Raw = correlation of the resampled values; corrected = covariance over the variances with the inner Monte Carlo variance subtracted, for landscapes where that noise is under half the variance:")
    res["b_config_induced_correlation"] = {}
    for q in MAIN:
        line = []
        for a in ("ppo", "dqn", "sac"):
            j = np.where(alg == a)[0]; X = V[q][:, j]; Cv = np.cov(X.T); var = np.diag(Cv); noise = np.mean(Vse2[q][:, j], 0); share = noise / np.maximum(var, 1e-18)
            raw = np.corrcoef(X.T)[~np.eye(len(j), dtype=bool)]; ok = np.where(share < 0.5)[0]; corr = float("nan")
            if len(ok) >= 2:
                sd = np.sqrt(var[ok] - noise[ok]); Kc = Cv[np.ix_(ok, ok)] / np.outer(sd, sd); corr = float(np.mean(Kc[~np.eye(len(ok), dtype=bool)]))
            res["b_config_induced_correlation"][f"{q}|{a}"] = {"mean_offdiag_raw": float(np.nanmean(raw)), "mean_offdiag_noise_corrected": corr, "landscapes_usable": int(len(ok)), "L": int(len(j)), "inner_mc_share_of_variance_median": float(np.nanmedian(share))}
            line.append(f"{a.upper()} raw {np.nanmean(raw):+.2f}, corrected " + (f"{corr:+.2f} ({len(ok)} of {len(j)} landscapes)" if len(ok) >= 2 else "not estimable") + f", Monte Carlo share of variance {np.nanmedian(share):.2f}")
        print(f"    {dict((x[0], x[1]) for x in QUANT)[q]:40s} " + " | ".join(line))
    res["b"] = resb
    print(f"  [part (b) done, {time.time() - t0:.0f} s]", flush=True)

    # ---------------- (c)
    print("\nPART (c): what 'beyond 1.96 Monte Carlo standard errors' counts")
    resc = {"rl1_sh15_by_repetitions": []}
    long = {n: rl1_stats(L1[n], rb.rng_for(n, 6), 8000, want=("sh_15",))["sh_15"] for n in names}
    print("  RL-1, successive halving minus one-seed random search at budget 15, landscapes classified at 1.96 Monte Carlo standard errors, using the first R repetitions of one run of 8,000:")
    for Rr in (50, 100, 200, 500, 1000, 2000, 4000, 8000):
        m = np.array([long[n][:Rr].mean() for n in names]); se = np.array([long[n][:Rr].std(ddof=1) / np.sqrt(Rr) for n in names])
        c = {"R": Rr, "clearly_positive": int((m > 1.96 * se).sum()), "clearly_negative": int((m < -1.96 * se).sum()), "unclear": int((np.abs(m) <= 1.96 * se).sum()), "plain_positive": int((m > 0).sum()), "plain_negative": int((m < 0).sum())}
        resc["rl1_sh15_by_repetitions"].append(c)
        print(f"    R = {Rr:5d}: clearly positive {c['clearly_positive']:2d}, clearly negative {c['clearly_negative']:2d}, unclear {c['unclear']:2d}   | plain signs: {c['plain_positive']} positive, {c['plain_negative']} negative")
    v = val["sh_15"]; se_cfg = np.sqrt(np.maximum(np.nanvar(V["sh_15"], 0, ddof=1) - np.mean(Vse2["sh_15"], 0), 0))
    c = {"clearly_positive": int((v > 1.96 * se_cfg).sum()), "clearly_negative": int((v < -1.96 * se_cfg).sum()), "unclear": int((np.abs(v) <= 1.96 * se_cfg).sum()), "median_se_config": float(np.median(se_cfg)), "median_se_mc_2000": float(np.median(mcse["sh_15"]))}
    resc["rl1_sh15_config_resampling_se"] = c
    print(f"  Same landscapes against a standard error from resampling the 256 configurations (Monte Carlo part subtracted; seeds still not resampled): clearly positive {c['clearly_positive']}, clearly negative {c['clearly_negative']}, unclear {c['unclear']}"
          f"   (median standard error {c['median_se_config']:.4f} against a Monte Carlo standard error of {c['median_se_mc_2000']:.4f} at 2,000 repetitions)")
    def levels(v, env_, dom_=None):
        o = {"landscapes": sign_summary(v), "environments": sign_summary([np.mean(v[env_ == e]) for e in sorted(set(env_.tolist()))])}
        if dom_ is not None:
            o["domains"] = sign_summary([np.mean(v[dom_ == d_]) for d_ in sorted(set(dom_.tolist()))])
        return o
    print("  Plain sign counts with two-sided exact sign tests (landscapes treated as independent; then one sign per environment and per domain, from the mean of its landscapes):")
    resc["sign_counts"] = {}
    for q in ("sh_15", "sh_30", "sh_60", "n2_15", "n2_30", "n2_60", "stop7_15"):
        o = levels(val[q], env, dom); resc["sign_counts"]["RL-1|" + q] = o
        print(f"    RL-1 {dict((x[0], x[1]) for x in QUANT)[q]:40s} " + " | ".join(f"{k}: {s['positive']}+ / {s['negative']}- of {s['n']} (p = {s['sign_test_p']:.3f})" for k, s in o.items()))
    h3p = "pilots/out/hporl_v3.json"; h3 = json.load(open(h3p if os.path.exists(h3p) else "pilots/out/not_cited/hporl_v3.json"))      # an earlier output, kept in pilots/out/not_cited/
    for B in (15, 30, 60):
        ks = [k for k in h3 if B in h3[k]["budgets"]]; v3 = np.array([h3[k][f"SHmRS1_B{B}"] for k in ks]); se3 = np.array([h3[k][f"SHmRS1_B{B}_se"] for k in ks]); o = levels(v3, np.array([k.split("|")[1] for k in ks]))
        o["beyond_1.96_mc_se"] = {"positive": int((v3 > 1.96 * se3).sum()), "negative": int((v3 < -1.96 * se3).sum()), "unclear": int((np.abs(v3) <= 1.96 * se3).sum())}; resc["sign_counts"][f"RL-3|sh_{B}"] = o
        print(f"    RL-3 successive halving minus RS1, budget {B} (saved hporl_v3.json, {len(ks)} landscapes): " + " | ".join(f"{k}: {s['positive']}+ / {s['negative']}- of {s['n']} (p = {s['sign_test_p']:.3f})" for k, s in o.items() if k != "beyond_1.96_mc_se")
              + f" | beyond 1.96 Monte Carlo se at 2,000 repetitions: {o['beyond_1.96_mc_se']['positive']}+ / {o['beyond_1.96_mc_se']['negative']}- / {o['beyond_1.96_mc_se']['unclear']} unclear")
    res["c"] = resc
    json.dump(res, open("pilots/out/rev5_dependence.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\ndone in {time.time() - t0:.0f} s")
