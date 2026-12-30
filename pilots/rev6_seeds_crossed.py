"""Seeds are crossed with configurations.

Run:  python -I -B pilots/rev6_seeds_crossed.py [workers, default 3]
Writes pilots/out/rev6_seeds_crossed.log and pilots/out/rev6_seeds_crossed.json.

C1  Two-way analysis of variance without replication (configuration x seed index) of final returns after the floor
    rule, every RL-1 landscape and every RL-2 landscape: F for the seed-index main effect, the seed-index variance
    component (MS_seed - MS_error) / C as a share of the within-configuration variance (component + MS_error), and a
    permutation test: seed labels are permuted independently within every configuration (N_PERM times), which keeps
    every configuration's values and destroys any alignment of seed indices; p = (1 + #{F_perm >= F}) / (N_PERM + 1).
    No F reference distribution is used. An earlier scan took 20 RL-2 files (the 19 used here plus a byte-identical
    duplicate of ppo_xland_door_key); both summaries are given.
C2  Sensitivity of the inflation (both collections): the original design, in which every configuration is scored on the
    same n seed indices, against a design in which every configuration draws its own n seeds from the selection half.
    Same truth half in both. RL-1: all 252 splits (shared: every n-subset; own: R_OWN draws per split); RL-2: R2
    random splits, both designs on the same splits.
C3  Sensitivity of the reporting results (RL-2; 20 non-truth seeds, 30 truth seeds): naive, fresh and pooled reports
    and t-interval coverage under the two designs (own seeds: each configuration orders the 20 non-truth seeds with
    its own random permutation; the truth seeds are shared).
Ties: uniformly at random, seeded (rev6_common). The draw of k configurations is integrated out.
Normal-theory expectation for C2, used only as a yardstick: with a seed-index component of share q of the
within-configuration variance sw2, shared seeds remove it from the comparison between configurations, so
    inflation_own / inflation_shared = [sw2 / sqrt(sb2 + sw2 / n)] / [(1 - q) sw2 / sqrt(sb2 + (1 - q) sw2 / n)].
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import itertools, json, math, sys
from multiprocessing import Pool
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev6_seeds_crossed"; KS = (4, 8, 16, 64); NS = (1, 3, 5); MS = (3, 5, 10, 15); N_PERM = 4000; R_OWN = 60; R2 = 3000; R3 = 6000; NB = 20


def perm_test(Y, rng):
    C, S = Y.shape; a = c6.anova2(Y); g = Y.mean(); ss_within = ((Y - Y.mean(1, keepdims=True)) ** 2).sum()
    def F_of(colmeans):
        ss_seed = C * ((colmeans - g) ** 2).sum(-1); return (ss_seed / (S - 1)) / ((ss_within - ss_seed) / ((C - 1) * (S - 1)))
    obs = float(F_of(Y.mean(0))); ge = 0; null = []
    for _ in range(N_PERM // 200):
        idx = np.argsort(rng.random((200, C, S)), 2); f = F_of(np.take_along_axis(np.broadcast_to(Y, (200, C, S)), idx, 2).mean(1)); ge += int((f >= obs - 1e-12).sum()); null.append(f)
    null = np.concatenate(null); ms_w = ss_within / (C * (S - 1))
    # share implied by each permuted F (same formula as anova2), for the null distribution of the share
    def share(F):
        ms_err = ss_within / ((S - 1) * (F + C - 1)); v = (F - 1) * ms_err / C; return np.maximum(v, 0) / (np.maximum(v, 0) + ms_err)
    a.update({"F_check": obs, "p_perm": (1 + ge) / (N_PERM + 1), "null_F_median": float(np.median(null)), "null_F_p95": float(np.percentile(null, 95)), "null_share_p95": float(share(np.percentile(null, 95))),
              "share_check": float(share(obs))})
    return a


def one(args):
    coll, li, name, env, Y = args
    rng = np.random.default_rng([630, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = c6.TIE_REL * np.ptp(Y); sd = math.sqrt(Y.var(1, ddof=1).mean())
    res = {"name": name, "env": env, "anova": perm_test(Y, rng), "infl": {}, "report": {}}
    an = c6.anova1(Y); q = res["anova"]["seed_share_of_within"]
    for n in NS:
        if coll == "RL-1":
            sh, ow = {k: [] for k in KS}, {k: [] for k in KS}
            for B in itertools.combinations(range(S), S - nA):
                A = np.array([x for x in range(S) if x not in B]); B = np.array(B); sel = np.array(list(itertools.combinations(A, n)))
                o, _, _ = c6.inflation_kernel(Y, sel, np.tile(B, (len(sel), 1)), KS, rng, tol)
                own = A[np.argsort(rng.random((R_OWN, C, nA)), 2)[:, :, :n]]; oi, _, _ = c6.inflation_kernel(Y, own, np.tile(B, (R_OWN, 1)), KS, rng, tol)
                for k in KS: sh[k].append(o[k]["d"].mean()); ow[k].append(oi[k]["d"])
            for k in KS:
                M = np.stack(ow[k]); b = np.array([x.mean() for x in np.array_split(M.mean(0), 10)])       # batches of repetition indices, each covering all 252 splits
                res["infl"][f"k{k}_n{n}"] = {"shared": float(np.mean(sh[k]) / sd), "own": float(M.mean() / sd), "diff_mcse": float(b.std(ddof=1) / math.sqrt(10) / sd)}
        else:
            perm = np.argsort(rng.random((R2, S)), 1); A, B = perm[:, :nA], perm[:, nA:]
            o, _, _ = c6.inflation_kernel(Y, A[:, :n], B, KS, rng, tol)
            own = np.take_along_axis(np.broadcast_to(A[:, None, :], (R2, C, nA)), np.argsort(rng.random((R2, C, nA)), 2)[:, :, :n], 2)
            oi, _, _ = c6.inflation_kernel(Y, own, B, KS, rng, tol)
            for k in KS:
                dd = oi[k]["d"] - o[k]["d"]; b = np.array([x.mean() for x in np.array_split(dd, NB)])
                res["infl"][f"k{k}_n{n}"] = {"shared": float(o[k]["d"].mean() / sd), "own": float(oi[k]["d"].mean() / sd), "diff_mcse": float(b.std(ddof=1) / math.sqrt(NB) / sd)}
        sw2, sb2 = an["sw2"], an["sb2"]
        res["infl"][f"theory_ratio_n{n}"] = float((sw2 / math.sqrt(sb2 + sw2 / n)) / ((1 - q) * sw2 / math.sqrt(sb2 + (1 - q) * sw2 / n))) if sw2 > 0 and q < 1 else float("nan")
    if coll == "RL-2":
        for design, block in (("shared", c6.shared_block), ("own", c6.indep_block)):
            acc = c6.Acc()
            for _ in range(NB):                      # one block of repetitions = one batch for the Monte Carlo error
                o, gap = c6.report_kernel(block(Y, R3 // NB, rng), KS, (3, 5), MS, rng, tol)
                for key, d in o.items():
                    for a, v in d.items(): acc.add(key + (a,), [v.mean()])
            cells = {}
            for k in KS:
                for n in (3, 5):
                    c = {}
                    for a in ["q_naive"] + [f"q_fresh{m}" for m in MS] + [f"q_pool{m}" for m in MS]:
                        v = acc.vec((k, n, a)); b = np.array([x.mean() for x in np.array_split(v, NB)]); c["rmse_" + a[2:]] = float(math.sqrt(v.mean()) / sd); c["rmse_" + a[2:] + "_mcse"] = float(np.sqrt(b).std(ddof=1) / math.sqrt(NB) / sd)
                    for a in ["e_naive", "c_sel", "c_unsel"] + [f"e_fresh{m}" for m in MS] + [f"c_fresh{m}" for m in MS] + [f"c_pool{m}" for m in MS] + [f"e_pool{m}" for m in MS]:
                        v = acc.vec((k, n, a)); sc = sd if a.startswith("e_") else 1.0; c[a] = float(v.mean() / sc); c[a + "_mcse"] = float(np.array([x.mean() for x in np.array_split(v, NB)]).std(ddof=1) / math.sqrt(NB) / sc)
                    cells[f"k{k}_n{n}"] = c
            res["report"][design] = cells
    return coll, res


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    log = c6.Log(OUT + ".log"); log(f"rev6_seeds_crossed.py  numpy {np.__version__}; ties uniformly random, seeded; {N_PERM} permutations per landscape")
    jobs = [(coll, li, name, env, Y) for coll in ("RL-1", "RL-2") for li, (name, env, Y) in enumerate(c6.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {c: [r for cc, r in out if cc == c] for c in ("RL-1", "RL-2")}; SUM = {}
    # ------------------------------------------------------------------ C1
    log("\n## C1. Seed-index main effect, two-way analysis (configuration x seed index), with a within-configuration permutation test\n")
    rows = []
    def summ(label, A, earlier):
        F = np.array([a["F_seed"] for a in A]); sh = np.array([a["seed_share_of_within"] for a in A]) * 100; p = np.array([a["p_perm"] for a in A])
        s = {"n": len(A), "F_median_q": c6.q3(F), "F_max": float(F.max()), "share_F_above_2": float((F > 2).mean()), "share_median": float(np.median(sh)), "share_max": float(sh.max()), "n_p_below_0.05": int((p < 0.05).sum()),
             "n_p_below_0.001": int((p < 0.001).sum()), "n_p_at_minimum": int((p <= 1 / (N_PERM + 1) + 1e-12).sum())}
        ps = np.sort(p); rej = 0                     # Holm step-down at 0.05
        for i, pp in enumerate(ps):
            if pp <= 0.05 / (len(ps) - i): rej += 1
            else: break
        s["n_holm_0.05"] = rej; SUM[label] = s
        rows.append([label, len(A), f"{s['F_median_q'][0]:.2f} ({s['F_median_q'][1]:.2f} to {s['F_median_q'][2]:.2f}; {s['F_max']:.1f})", f"{s['share_F_above_2'] * 100:.0f}%", f"{s['share_median']:.1f}%; {s['share_max']:.0f}%",
                     f"{s['n_p_below_0.05']} / {s['n_holm_0.05']} / {s['n_p_at_minimum']}", earlier])
    A1 = [r["anova"] for r in RES["RL-1"]]; A2 = [r["anova"] for r in RES["RL-2"]]; dup = [r["anova"] for r in RES["RL-2"] if r["name"] == "ppo_xland_door_key"]
    summ("RL-1", A1, "1.51 (1.05 to 2.85; 61.7); 38%; 0.2%; 19%"); summ("RL-2, 19 landscapes", A2, "-"); summ("RL-2, 20 files (duplicate counted twice)", A2 + dup, "5.81 (3.03 to 12.08; 116.4); 90%; 0.9%; 18%")
    c6.md(log, ["Collection", "Landscapes", "F for seed index: median (quartiles; max)", "Share with F > 2", "Seed-index component as a share of within-configuration variance: median; max",
                f"Permutation test: landscapes with p < 0.05 / significant after Holm at 0.05 / at the smallest attainable p ({1 / (N_PERM + 1):.5f})", "Separate check: F; F > 2; share median; share max"], rows)
    for coll in RES:
        log(f"\n{coll} per landscape, sorted by the seed-index share: F, share of within-configuration variance, permutation p, 95th percentile of the share under permutation; one-way reliability and two-way consistency reliability of one run\n")
        c6.md(log, ["Landscape", "F", "share", "p (permutation)", "null 95th pct of share", "reliability, one-way", "reliability, two-way consistency"],
              [[r["name"], f"{r['anova']['F_seed']:.2f}", f"{r['anova']['seed_share_of_within'] * 100:.2f}%", f"{r['anova']['p_perm']:.4f}", f"{r['anova']['null_share_p95'] * 100:.2f}%", f"{r['anova']['icc_oneway']:.3f}", f"{r['anova']['icc_consistency']:.3f}"]
               for r in sorted(RES[coll], key=lambda r: -r["anova"]["seed_share_of_within"])])
        d = np.array([r["anova"]["icc_consistency"] - r["anova"]["icc_oneway"] for r in RES[coll]]); SUM[f"{coll}|icc_diff"] = [float(np.median(d)), float(d.max())]
        log(f"\n{coll}: two-way consistency reliability minus one-way reliability: median {np.median(d):+.4f}, max {d.max():+.3f} ({RES[coll][int(np.argmax(d))]['name']})")
    # ------------------------------------------------------------------ C2
    log("\n## C2. Inflation in pooled seed SDs: shared seed indices (the original design) against each configuration on its own seeds\n")
    for coll in RES:
        L = RES[coll]; rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; sh = np.array([r["infl"][key]["shared"] for r in L]); ow = np.array([r["infl"][key]["own"] for r in L]); se = np.array([r["infl"][key]["diff_mcse"] for r in L]); d = ow - sh
                big = [(r["name"], dd, rr) for r, dd, s, rr in zip(L, d, se, ow / sh) if abs(dd) > 3 * s and abs(rr - 1) > 0.05]
                SUM[f"{coll}|infl|{key}"] = {"median_shared": float(np.median(sh)), "median_own": float(np.median(ow)), "median_ratio": float(np.median(ow / sh)), "max_ratio": float((ow / sh).max()), "n_differ": len(big), "differ": [b[0] for b in big]}
                rows.append([f"best of {k}", n, f"{np.median(sh):.3f}", f"{np.median(ow):.3f}", f"{np.median(ow / sh):.3f} ({np.percentile(ow / sh, 25):.3f} to {np.percentile(ow / sh, 75):.3f}; max {np.max(ow / sh):.2f})", f"{np.median(se):.4f}",
                             f"{len(big)}: " + ", ".join(f"{b[0]} x{b[2]:.2f}" for b in sorted(big, key=lambda b: -abs(b[2] - 1))[:6]) if big else "0"])
        log(f"\n{coll} ({len(L)} landscapes){'; with n = 5 the two designs are the same on RL-1 (all five selection seeds are used)' if coll == 'RL-1' else ''}\n")
        c6.md(log, ["Search", "Seeds", "median, shared", "median, own seeds", "own / shared per landscape: median (quartiles; max)", "median MC s.e. of the difference", "landscapes where the designs differ by more than 3 MC s.e. and more than 5%"], rows)
        log(f"\n{coll}: own / shared at best of 16 on 3 seeds against the normal-theory yardstick, landscapes with a seed-index share above 2%:")
        for r in sorted(L, key=lambda r: -r["anova"]["seed_share_of_within"]):
            if r["anova"]["seed_share_of_within"] > 0.02:
                c = r["infl"]["k16_n3"]; log(f"   {r['name']:34s} share {r['anova']['seed_share_of_within'] * 100:5.1f}%   measured own / shared {c['own'] / c['shared']:.3f} (difference {c['own'] - c['shared']:+.3f} seed SDs, MC s.e. {c['diff_mcse']:.3f})   yardstick {r['infl']['theory_ratio_n3']:.3f}")
    # ------------------------------------------------------------------ C3
    L = RES["RL-2"]
    log("\n## C3. RL-2 reporting under the two designs (pooled seed SD units; truth = 30 seeds). Per cell: median over 19 landscapes, shared / own; then the landscapes where the two differ by more than 3 Monte Carlo s.e. of the difference and by more than 5% (errors) or 2 points (coverage)\n")
    rows = []; diffs = {}
    for k in KS:
        for n in (3, 5):
            key = f"k{k}_n{n}"; row = [f"best of {k}", n]
            for a, kind, shown in (("e_naive", "abs", "naive bias"), ("e_fresh15", "abs0", "fresh bias, m = 15"), ("rmse_naive", "rel", "naive RMSE"), (f"rmse_fresh{n}", "rel", "fresh RMSE, m = n"), (f"rmse_pool{n}", "rel", "pooled RMSE, m = n"),
                                   ("rmse_pool15", "rel", "pooled RMSE, m = 15"), ("c_sel", "pts", "coverage, selection seeds"), ("c_unsel", "pts", "coverage, n unused seeds"), (f"c_pool{n}", "pts", "coverage, pooled m = n")):
                s = np.array([r["report"]["shared"][key][a] for r in L]); o = np.array([r["report"]["own"][key][a] for r in L]); se = np.sqrt(np.array([r["report"]["shared"][key][a + "_mcse"] for r in L]) ** 2 + np.array([r["report"]["own"][key][a + "_mcse"] for r in L]) ** 2)
                if kind == "rel": flag = (np.abs(o - s) > 3 * se) & (np.abs(o / s - 1) > 0.05)
                elif kind == "pts": flag = (np.abs(o - s) > 3 * se) & (np.abs(o - s) > 0.02)
                elif kind == "abs0": flag = (np.abs(o - s) > 3 * se) & (np.abs(o - s) > 0.02)        # a bias that is zero by construction under shared seeds: flag above 0.02 seed SDs
                else: flag = (np.abs(o - s) > 3 * se) & (np.abs(o - s) > 0.05 * np.abs(s))
                names = [r["name"] for r, f in zip(L, flag) if f]; diffs.setdefault(shown, {}).update({key: names})
                SUM[f"RL-2|report|{key}|{a}"] = {"median_shared": float(np.median(s)), "median_own": float(np.median(o)), "n_differ": len(names), "differ": names, "max_abs_diff": float(np.abs(o - s).max())}
                row.append(f"{np.median(s):.3f} / {np.median(o):.3f} ({len(names)})")
            rows.append(row)
    c6.md(log, ["Search", "Seeds", "naive bias", "fresh bias, m = 15", "naive RMSE", "fresh RMSE, m = n", "pooled RMSE, m = n", "pooled RMSE, m = 15", "coverage, selection seeds", "coverage, n unused seeds", "coverage, pooled m = n"], rows)
    log("\nNote on the fresh bias under own seeds: the winner's fresh seeds are the indices of the 20-seed pool that its search did not use. Where a seed-index effect exists, a winner chosen partly for lucky indices leaves the less lucky ones for the fresh mean, so the fresh mean is biased low; with an unlimited supply of seeds this would not occur. It is a property of replaying a finite pool, shown here so that it is not read as a property of fresh seeds.")
    log("\nLandscapes flagged, by quantity (cell: landscapes):")
    for a, d in diffs.items():
        allnames = sorted({x for v in d.values() for x in v}); log(f"   {a}: " + (", ".join(f"{x} ({sum(x in v for v in d.values())} of 8 cells)" for x in allnames) or "none"))
    log("\nPer landscape at best of 16 on 3 seeds: seed-index share; naive bias shared / own; naive RMSE shared / own; coverage on the selection seeds shared / own (Monte Carlo s.e. of one value: bias %.3f, RMSE %.3f, coverage %.3f at the median)" % (
        np.median([r["report"]["shared"]["k16_n3"]["e_naive_mcse"] for r in L]), np.median([r["report"]["shared"]["k16_n3"]["rmse_naive_mcse"] for r in L]), np.median([r["report"]["shared"]["k16_n3"]["c_sel_mcse"] for r in L])))
    for r in sorted(L, key=lambda r: -r["anova"]["seed_share_of_within"]):
        s, o = r["report"]["shared"]["k16_n3"], r["report"]["own"]["k16_n3"]
        log(f"   {r['name']:34s} {r['anova']['seed_share_of_within'] * 100:5.1f}%   {s['e_naive']:+.3f} / {o['e_naive']:+.3f}   {s['rmse_naive']:.3f} / {o['rmse_naive']:.3f}   {s['c_sel']:.3f} / {o['c_sel']:.3f}")
    json.dump(c6.jsonable({"settings": {"N_PERM": N_PERM, "R_OWN": R_OWN, "R2": R2, "R3": R3}, "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
