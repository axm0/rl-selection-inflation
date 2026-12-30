"""Separate recomputations of printed values that no saved output reproduced directly.

    python -I -B pilots/v12_own_checks.py PART [SEED]     -> pilots/out/v12_own_checks_PART.json

Each part recomputes one group of printed values from the raw CSV files with code written for this file (loader and
search replay in v12_own.py), not with the script that produced the saved value. The saved values are read only at
the end of a part, to print the comparison. Parts are listed in PARTS at the bottom.
"""
import itertools, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_own as o

OUTDIR = os.path.join(o.HERE, "out"); T0 = time.time()
def save(part, res): json.dump(res, open(os.path.join(OUTDIR, f"v12_own_checks_{part}.json"), "w"), indent=1); print(f"wrote v12_own_checks_{part}.json in {time.time() - T0:.0f}s")


# ------------------------------------------------------------------------------------------- part t3ties
def part_t3ties(seed):
    """Table 3, ARLBench, measured column, with exact ties averaged instead of broken by random keys: every subset of
    n selection seeds, held-out mean on all other seeds, the draw of k integrated out, pooled seed SD units. The value
    has no Monte Carlo error; the environment-resampling range has only that of its resamples."""
    L = o.load_arlbench(); cells = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 1), (16, 3), (16, 5), (64, 3)]; res = {"per_landscape": {}, "cells": {}}
    names = sorted(L); envs = [L[n][0] for n in names]
    for name in names:
        Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = o.pooled_sd(Y); tot = Y.sum(1); row = {}
        for k, n in cells:
            w = o.rank_weights(C, k); acc = 0.0; cnt = 0
            for A in itertools.combinations(range(S), n):
                x = Y[:, A].mean(1); t = (tot - Y[:, A].sum(1)) / (S - n); acc += float((o.tie_weights(x, w, tol) * (x - t)).sum()); cnt += 1
            row[f"{k}_{n}"] = acc / cnt / sd if sd > 0 else float("nan")
        res["per_landscape"][name] = row
    for k, n in cells:
        v = [res["per_landscape"][nm][f"{k}_{n}"] for nm in names]
        r = [o.env_boot_median(v, envs, 200000, [1210, s]) for s in (1, 2, 3)]
        res["cells"][f"{k}_{n}"] = {"median": float(np.median(v)), "lo": [x[0] for x in r], "hi": [x[1] for x in r]}
        print(f"best of {k:2d} on {n}: median {np.median(v):.4f}  range lo {[round(x[0], 4) for x in r]} hi {[round(x[1], 4) for x in r]}")
    save("t3ties", res)


# ------------------------------------------------------------------------------------------- shared: explicit searches
def draw_subsets(rng, C, k, R):
    """R uniformly random k-subsets of range(C), without replacement, as an (R, k) array (rejection of rows with a
    repeated index; every k-subset stays equally likely, and the order within a row is uniformly random)."""
    out = []; need = R
    while need > 0:
        cand = rng.integers(0, C, (int(need * 2.2) + 64, k)); srt = np.sort(cand, 1); ok = (np.diff(srt, axis=1) != 0).all(1); cand = cand[ok][:need]; out.append(cand); need -= len(cand)
    return np.concatenate(out)


def winner_of(score, rng, tol):
    """Index of the largest entry of each row of score (R, k); exact ties (within tol) are broken uniformly at random."""
    q = np.round(score / tol) if tol > 0 else score; best = q.max(1, keepdims=True); key = np.where(q == best, rng.random(q.shape), -1.0)
    return key.argmax(1)


# ------------------------------------------------------------------------------------------- part onesearch
def part_onesearch(seed):
    """Sections 3.3 and Appendix B: the formula fed with the k x n runs of one search (D0259, D0798, D0799).
    Design as stated in the paper: the seeds are split at random into a selection half and a held-out half; a search
    draws k configurations and n seeds of the selection half, shared by all configurations; the winner's search-time
    score x is compared with its mean on the held-out half. From the k x n table of the search alone:
    prediction = e_k * MSW / sqrt(n * max(MSB, MSW)), MSW the mean within-configuration variance and MSB n times the
    variance of the k means. Per landscape: the share of searches whose prediction is within a factor of two of the
    landscape's measured inflation (the mean of x - held-out over the same searches), and the root-mean-square error
    of x and of x - prediction against the held-out mean."""
    R = 60000; res = {}
    for which in ("arlbench", "risk"):
        L = o.load(which); names = sorted(L)
        for li, name in enumerate(names):
            Y = L[name][2]; C, S = Y.shape; h = S // 2; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1220, seed, which == "risk", li]); row = {}
            for k, n in o.SIX:
                ek = EK[k]; perm = np.argsort(rng.random((R, S)), 1); A = perm[:, :n]; Bh = perm[:, h:]; cfg = draw_subsets(rng, C, k, R)
                T = Y[cfg[:, :, None], A[:, None, :]]; m = T.mean(2); w = winner_of(m, rng, tol); ar = np.arange(R); x = m[ar, w]; t = Y[cfg[ar, w][:, None], Bh].mean(1)
                msw = T.var(2, ddof=1).mean(1); msb = n * m.var(1, ddof=1); den = np.sqrt(n * np.maximum(msb, msw)); pred = np.where(den > 0, ek * msw / np.where(den > 0, den, 1.0), 0.0)
                d = x - t; meas = d.mean(); rat = pred / meas if meas != 0 else np.full(R, np.nan)
                row[f"{k}_{n}"] = {"measured": float(meas), "within2": float(((rat > 0.5) & (rat < 2)).mean()), "rmse_naive": float(np.sqrt((d ** 2).mean())), "rmse_corrected": float(np.sqrt(((d - pred) ** 2).mean()))}
            res[f"{which}|{name}"] = row
            if li % 8 == 0: print(which, li, name, f"{time.time() - T0:.0f}s", flush=True)
    summ = {}
    for which in ("arlbench", "risk"):
        for k, n in o.SIX:
            rows = [v[f"{k}_{n}"] for key, v in res.items() if key.startswith(which + "|")]
            summ[f"{which}|{k}_{n}"] = {"median_within2": float(np.median([r["within2"] for r in rows])), "corrected_better": int(sum(r["rmse_corrected"] < r["rmse_naive"] for r in rows)), "n": len(rows)}
            print(which, k, n, summ[f"{which}|{k}_{n}"])
    save("onesearch", {"R": R, "seed": seed, "per_landscape": res, "summary": summ})



# ------------------------------------------------------------------------------------------- part narrow
def multi_tie_weights(score, Ws, tol):
    """tie_weights for several k at once: Ws (m, C) rank weights -> (m, C) winner probabilities in the order of score."""
    q = np.round(score / tol) if tol > 0 else score; od = np.argsort(-q, kind="stable"); qs = q[od]
    start = np.r_[0, np.flatnonzero(np.diff(qs) != 0) + 1]; end = np.r_[start[1:], len(qs)]; cw = np.concatenate([np.zeros((len(Ws), 1)), np.cumsum(Ws, 1)], 1)
    grp = (cw[:, end] - cw[:, start]) / (end - start); out = np.empty((len(Ws), len(qs))); out[:, od] = np.repeat(grp, end - start, axis=1)
    return out


def part_narrow(seed):
    """Appendix D and the last paragraph of Section 6 (D0237, D0491, D0492, D0918 to D0934, D1095): narrowed spaces.
    As the paper states it: a random 4 of 10 seeds (ARLBench) or 10 of 50 (Risk-Aware ARLBench) rank the
    configurations; the top half and top quarter by that mean are the narrowed spaces; everything is measured on the
    other seeds. Here 48 and 24 draws of the narrowed space per landscape (the paper: 24 and 12). Inflation: best of k
    on n of the other seeds against the mean of the remaining other seeds, the draw of k integrated out with ties
    averaged, every seed subset on ARLBench and 600 random ones per draw on Risk-Aware ARLBench. Units: the winner's
    own standard error (ratio of means); the space's pooled seed SD over sqrt(n), divided by e_k. Formula: variance
    components from one half of the other seeds, mean over halvings. Seed cost: at 15 runs, the percentile rank within
    the space, on one half of the other seeds, of the winner chosen on n seeds of the other half, minus that for 1 seed."""
    KS = (4, 8, 16); res = {}
    for which, nP, J, ns, RM, RC in (("arlbench", 4, 48, (3,), 0, 300), ("risk", 10, 24, (3, 5), 600, 300)):
        L = o.load(which); names = sorted(L)
        for li, name in enumerate(names):
            Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1230, seed, which == "risk", li]); acc = {}
            add = lambda key, v: acc.setdefault(key, []).append(float(v))
            for j in range(J):
                perm = rng.permutation(S); P, rest = perm[:nP], perm[nP:]; rank = np.lexsort((rng.random(C), -Y[:, P].mean(1))); Sr = len(rest)
                for pool, div in (("all", 1), ("half", 2), ("quarter", 4)):
                    Yp = Y[rank[: C // div]][:, rest]; Cp = Yp.shape[0]; sd = o.pooled_sd(Yp); tot = Yp.sum(1); add((pool, "sd"), sd)
                    tau2, msw = o.anova(Yp); add((pool, "rel"), tau2 / (tau2 + msw) if tau2 + msw > 0 else np.nan)
                    Ws = np.stack([o.rank_weights(Cp, k) for k in KS])
                    for n in ns:
                        subs = list(itertools.combinations(range(Sr), n)) if RM == 0 else [rng.choice(Sr, n, replace=False) for _ in range(RM)]
                        d = np.zeros(len(KS)); se = np.zeros(len(KS))
                        for A in subs:
                            A = np.asarray(A); x = Yp[:, A].mean(1); t = (tot - Yp[:, A].sum(1)) / (Sr - n); pw = multi_tie_weights(x, Ws, tol); d += pw @ (x - t); se += pw @ (Yp[:, A].std(1, ddof=1) / math.sqrt(n))
                        d /= len(subs); se /= len(subs)
                        # formula from halves of the other seeds
                        hv = [np.asarray(c) for c in itertools.combinations(range(Sr), Sr // 2)] if RM == 0 else [rng.permutation(Sr)[: Sr // 2] for _ in range(4)]
                        f = np.zeros(len(KS))
                        for H in hv:
                            tau2h, mswh = o.anova(Yp[:, H]); den = math.sqrt(tau2h + mswh / n)
                            if den > 0: f += np.array([EK[k] for k in KS]) * (mswh / n) / den
                        f /= len(hv)
                        for i, k in enumerate(KS):
                            add((pool, k, n, "d"), d[i]); add((pool, k, n, "se"), se[i]); add((pool, k, n, "d_sd"), d[i] / sd if sd > 0 else np.nan); add((pool, k, n, "f_sd"), f[i] / sd if sd > 0 else np.nan)
                    # seed cost at 15 runs, percentile rank within the space
                    hs = Sr // 2; cost = {n: 0.0 for n in (1, 2, 3)}
                    for _ in range(RC):
                        pp = rng.permutation(Sr); sel, tru = pp[:hs], pp[hs:]; T = Yp[:, tru].mean(1); r = (np.argsort(np.argsort(T, kind="stable"), kind="stable")).astype(float)
                        # average ranks for ties in T
                        qT = np.round(T / tol) if tol > 0 else T; uq, inv = np.unique(qT, return_inverse=True); r = (np.bincount(inv, r) / np.bincount(inv))[inv] / (Cp - 1)
                        for n in (1, 2, 3):
                            k = 15 // n
                            if k > Cp: cost[n] = np.nan; continue
                            cost[n] += float(o.tie_weights(Yp[:, sel[:n]].mean(1), o.rank_weights(Cp, k), tol) @ r)
                    for n in (2, 3): add((pool, "cost", n), (cost[n] - cost[1]) / RC)
            row = {}
            for key, v in acc.items(): row["|".join(str(x) for x in key)] = float(np.nanmean(v))
            res[f"{which}|{name}"] = {"env": L[name][0], **row}
            if li % 6 == 0: print(which, li, name, f"{time.time() - T0:.0f}s", flush=True)
    summ = {}
    for which, ns in (("arlbench", (3,)), ("risk", (3, 5))):
        rows = [v for key, v in res.items() if key.startswith(which + "|")]; envs = [r["env"] for r in rows]
        for pool in ("all", "half", "quarter"): summ[f"{which}|{pool}|reliability"] = float(np.nanmedian([r[f"{pool}|rel"] for r in rows]))
        for n in ns:
            for k in KS:
                own = {pool: np.array([r[f"{pool}|{k}|{n}|d"] / r[f"{pool}|{k}|{n}|se"] if r[f"{pool}|{k}|{n}|se"] > 0 else np.nan for r in rows]) for pool in ("all", "half", "quarter")}
                share = {pool: np.array([r[f"{pool}|{k}|{n}|d_sd"] * math.sqrt(n) / EK[k] for r in rows]) for pool in ("all", "half", "quarter")}
                fm = {pool: float(np.nanmedian([r[f"{pool}|{k}|{n}|f_sd"] for r in rows]) / np.nanmedian([r[f"{pool}|{k}|{n}|d_sd"] for r in rows])) for pool in ("all", "half", "quarter")}
                summ[f"{which}|{k}_{n}"] = {"own_se_median": {p_: float(np.nanmedian(v)) for p_, v in own.items()}, "quarter_over_all": float(np.nanmedian(own["quarter"]) / np.nanmedian(own["all"])),
                                           "share_median": {p_: float(np.nanmedian(v)) for p_, v in share.items()}, "quarter_share_above_half": int(np.nansum(share["quarter"] > 0.5)),
                                           "quarter_own_over_ek": float(np.nanmedian(own["quarter"]) / EK[k]), "formula_over_measured": fm,
                                           "quarter_larger": int(np.nansum(own["quarter"] > own["all"]))}
                print(which, k, n, json.dumps(summ[f"{which}|{k}_{n}"])[:400])
        for pool in ("all", "quarter"):
            for n in (2, 3):
                v = [r[f"{pool}|cost|{n}"] for r in rows]; lo, hi = o.env_boot(v, envs, 20000, [1231, seed, n], stat=np.mean)
                summ[f"{which}|cost|{pool}|{n}"] = {"mean": float(np.mean(v)), "lo": lo, "hi": hi}; print(which, "cost", pool, n, summ[f"{which}|cost|{pool}|{n}"])
    save("narrow", {"seed": seed, "per_landscape": res, "summary": summ})



# ------------------------------------------------------------------------------------------- part vratio
def part_vratio(seed):
    """Table B1 and the two paragraphs before it (D0822 to D0851): the variance ratio and the formula's error at 3
    seeds per configuration. Per landscape: measured inflation (selection on 3 seeds, held-out mean on all other
    seeds; every subset on ARLBench, 20,000 random subsets on Risk-Aware ARLBench; ties averaged); the formula from one
    half of the seeds, mean over halvings (all 252; 300 random); the variance ratio from the same half, with the top
    quarter chosen on part of the half (2 of 5 seeds; 12 of 25) and the seed variances taken on the rest of it (all 10
    such splits; 6 random ones). Then the rank correlation across landscapes of log(formula / measured) with
    log(max(ratio, 0.05)), its environment-resampling range, the out-of-sample test over 2,000 halvings of the
    environments, and the two fits across datasets."""
    from scipy import stats
    KS = (4, 8, 16, 64); n = 3; D = {}
    for which in ("arlbench", "risk"):
        L = o.load(which); names = sorted(L); meas = []; F = []; vr = []; envs = []
        for li, name in enumerate(names):
            Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1240, seed, which == "risk", li]); tot = Y.sum(1); Ws = np.stack([o.rank_weights(C, k) for k in KS]); h = S // 2
            subs = list(itertools.combinations(range(S), n)) if S == 10 else [rng.choice(S, n, replace=False) for _ in range(20000)]; d = np.zeros(len(KS))
            for A in subs:
                A = np.asarray(A); x = Y[:, A].mean(1); d += multi_tie_weights(x, Ws, tol) @ (x - (tot - Y[:, A].sum(1)) / (S - n))
            meas.append(d / len(subs))
            halfs = [np.asarray(c) for c in itertools.combinations(range(S), h)] if S == 10 else [rng.permutation(S)[:h] for _ in range(300)]; f = np.zeros(len(KS)); v = []
            for H in halfs:
                tau2, msw = o.anova(Y[:, H]); den = math.sqrt(tau2 + msw / n); f += (np.array([EK[k] for k in KS]) * (msw / n) / den) if den > 0 else 0.0
                inner = [np.asarray(c) for c in itertools.combinations(range(h), 2)] if S == 10 else [rng.permutation(h)[: h // 2] for _ in range(6)]; r = []
                for Pi in inner:
                    Qi = np.setdiff1d(np.arange(h), Pi); top = np.argsort(-Y[:, H[Pi]].mean(1), kind="stable")[: C // 4]; vq = Y[:, H[Qi]].var(1, ddof=1)
                    r.append(vq[top].mean() / vq.mean() if vq.mean() > 0 else np.nan)
                v.append(np.nanmean(r))
            F.append(f / len(halfs)); vr.append(float(np.nanmean(v))); envs.append(L[name][0])
            if li % 8 == 0: print(which, li, name, f"{time.time() - T0:.0f}s", flush=True)
        D[which] = {"meas": np.array(meas), "F": np.array(F), "x": np.log(np.maximum(np.array(vr), 0.05)), "env": envs}
    med_rel = lambda pred, m: float(np.median(np.abs(pred - m) / m))
    def errors(xf, yf, xt, Ft, mt):
        b, a = np.polyfit(xf, yf, 1); return med_rel(Ft, mt), med_rel(Ft * np.exp(-(a + b * xt)), mt)
    res = {}; rng = np.random.default_rng([1241, seed])
    for which in ("arlbench", "risk"):
        d = D[which]; uniq = sorted(set(d["env"])); grp = [np.flatnonzero(np.array(d["env"]) == u) for u in uniq]; env_i = np.array([uniq.index(e) for e in d["env"]])
        for ki, k in enumerate(KS):
            y = np.log(d["F"][:, ki] / d["meas"][:, ki]); x = d["x"]; rho = float(stats.spearmanr(x, y)[0]); bs = []
            for _ in range(4000):
                i = np.concatenate([grp[j] for j in rng.integers(0, len(grp), len(grp))]); bs.append(stats.spearmanr(x[i], y[i])[0])
            E = []
            for _ in range(2000):
                fit = np.isin(env_i, rng.permutation(len(uniq))[: len(uniq) // 2]); E.append(errors(x[fit], y[fit], x[~fit], d["F"][~fit, ki], d["meas"][~fit, ki]))
            E = np.array(E)
            res[f"{which}|{k}"] = {"rho": rho, "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5)), "error_formula": float(E[:, 0].mean()), "error_corrected": float(E[:, 1].mean()), "error_all_landscapes": med_rel(d["F"][:, ki], d["meas"][:, ki])}
            print(which, k, {a: round(b, 3) for a, b in res[f"{which}|{k}"].items()})
    for fit, test in (("risk", "arlbench"), ("arlbench", "risk")):
        ki = KS.index(16); df, dt = D[fit], D[test]; e = errors(df["x"], np.log(df["F"][:, ki] / df["meas"][:, ki]), dt["x"], dt["F"][:, ki], dt["meas"][:, ki])
        res[f"cross|{fit}->{test}"] = {"formula": e[0], "corrected": e[1]}; print("fitted on", fit, "applied to", test, [round(v, 3) for v in e])
    save("vratio", {"seed": seed, "summary": res, "per_landscape": {w: {"meas": D[w]["meas"].tolist(), "F": D[w]["F"].tolist(), "x": D[w]["x"].tolist(), "env": D[w]["env"]} for w in D}})



# ------------------------------------------------------------------------------------------- part estimators
def part_estimators(seed):
    """Table G1 and the last paragraph of Section 4.1 (D0326, D0327, D1043, D1046, D1050, D1053, D1055): the seven
    corrections computed from the k x n table of one search, as Appendix G defines them, in the protocol of Section
    4.1 on Risk-Aware ARLBench: per repetition the 50 seeds are permuted, 30 are held out, the search uses n of the
    other 20 and the fresh seeds are the next n; k configurations are drawn without replacement and a tie goes to the
    first in the random drawing order. Errors against the winner's 30-seed mean, in pooled seed SDs."""
    R = 6000; CH = 500; NB = 200; L = o.load_risk(); names = sorted(L); res = {}
    EST = ("naive", "fresh", "shrink", "shrink_top", "formula", "tt", "bbc", "loso", "boot_max")
    for li, name in enumerate(names):
        Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = o.pooled_sd(Y); rng = np.random.default_rng([1250, seed, li]); row = {}
        rnd = lambda a: np.round(a / tol) if tol > 0 else a
        for k, n in o.SIX:
            err = {e: [] for e in EST}
            for r0 in range(0, R, CH):
                perm = np.argsort(rng.random((CH, S)), 1); cfg = draw_subsets(rng, C, k, CH); ar = np.arange(CH)
                X = Y[cfg[:, :, None], perm[:, None, :n]]; m = X.mean(2); w = rnd(m).argmax(1); xw = m[ar, w]; truth = Y[cfg[ar, w][:, None], perm[:, 20:]].mean(1)
                fresh = Y[cfg[ar, w][:, None], perm[:, n:2 * n]].mean(1); v = X.var(2, ddof=1)
                def shrink(mm, vv, x):
                    g = mm.mean(1); b = vv.mean(1) / n; a = np.maximum(mm.var(1, ddof=1) - b, 0.0); B = np.where(a + b > 0, a / np.where(a + b > 0, a + b, 1.0), 1.0); return g + B * (x - g)
                kk = max(3, k // 2); top = np.argsort(-rnd(m), 1, kind="stable")[:, :kk]
                msw = v.mean(1); msb = n * m.var(1, ddof=1); den = np.sqrt(n * np.maximum(msb, msw)); pred = np.where(den > 0, EK[k] * msw / np.where(den > 0, den, 1.0), 0.0)
                tt = xw - (X.max(1) - X[ar, w]).mean(1)
                # leave one seed out
                tot = X.sum(2); lo = np.zeros(CH)
                for j in range(n):
                    wj = rnd((tot - X[:, :, j]) / (n - 1)).argmax(1); lo += X[ar, wj, j]
                lo /= n
                # bootstrap bias correction: seed indices resampled, the same for all configurations
                idx = rng.integers(0, n, (CH, NB, n)); cnt = (idx[:, :, :, None] == np.arange(n)[None, None, None, :]).sum(2)            # (CH, NB, n)
                mb = np.einsum("rkn,rbn->rbk", X, cnt) / n; wb = rnd(mb).argmax(2); oob = cnt == 0; no = oob.sum(2)
                Xw = np.take_along_axis(X[:, None, :, :], wb[:, :, None, None], 2)[:, :, 0, :] if False else X[ar[:, None], wb]                # (CH, NB, n)
                sc = np.where(no > 0, (Xw * oob).sum(2) / np.where(no > 0, no, 1), np.nan); bbc = np.nanmean(sc, 1)
                # bootstrap of the maximum: each configuration's runs resampled separately
                idx2 = rng.integers(0, n, (CH, NB, k, n)); bm = np.take_along_axis(np.broadcast_to(X[:, None], (CH, NB, k, n)), idx2, 3).mean(3).max(2).mean(1)
                est = {"naive": xw, "fresh": fresh, "shrink": shrink(m, v, xw), "shrink_top": shrink(np.take_along_axis(m, top, 1), np.take_along_axis(v, top, 1), xw), "formula": xw - pred, "tt": tt, "bbc": bbc, "loso": lo, "boot_max": bm}
                for e in EST: err[e].append(est[e] - truth)
            row[f"{k}_{n}"] = {e: {"bias": float(np.nanmean(np.concatenate(err[e])) / sd), "rmse": float(np.sqrt(np.nanmean(np.concatenate(err[e]) ** 2)) / sd)} for e in EST}
        res[name] = row; print(li, name, f"{time.time() - T0:.0f}s", flush=True)
    summ = {}
    for e in EST[2:]:
        bias = []; b1 = []; b2 = []
        for k, n in o.SIX:
            c = [res[nm][f"{k}_{n}"] for nm in names]; bias.append(float(np.median([x[e]["bias"] for x in c]))); b1.append(int(sum(x[e]["rmse"] < x["naive"]["rmse"] for x in c))); b2.append(int(sum(x[e]["rmse"] < x["fresh"]["rmse"] for x in c)))
        summ[e] = {"bias": bias, "better_than_search_time": b1, "better_than_fresh": b2}; print(f"{e:11s} bias {min(bias):+.3f} to {max(bias):+.3f}   better than search-time {min(b1)} to {max(b1)} {b1}   better than fresh {min(b2)} to {max(b2)} {b2}")
    save("estimators", {"seed": seed, "R": R, "per_landscape": res, "summary": summ})



# ------------------------------------------------------------------------------------------- part resamp
def part_resamp(seed):
    """Table B2, the 7% to 8% of Section 3.3 and the in-sample 3.0% to 4.6% of Appendix B (D0262, D0854 to D0860): the
    two resampling predictions. The seeds are halved (ARLBench: all 126 halvings; Risk-Aware ARLBench: 60 random ones).
    Inside a half: the measured inflation (selection on n seeds of the half, held-out mean on its other seeds; every
    subset on ARLBench, 400 random subsets on Risk-Aware ARLBench), and the two predictions from the half's runs with
    100 resamples each: plain (each configuration's n returns resampled with replacement around its half mean) and
    variance-corrected (means shrunk until their variance equals the between-configuration component, residuals times
    sqrt(N / (N - 1)) resampled). Out of sample: |prediction from one half - measurement in the other| / measurement,
    median over landscapes per halving, mean over halvings. Two measurements: |m1 - m2| / their mean. In sample (the
    main design): the prediction of a half against the inflation of searches inside that half scored on the other
    half, both averaged over halvings first, median over landscapes."""
    KS = (4, 8, 16); out = {}
    for which, ns in (("arlbench", (3,)), ("risk", (3, 5))):
        L = o.load(which); names = sorted(L); rec = {}
        for li, name in enumerate(names):
            Y = L[name][2]; C, S = Y.shape; h = S // 2; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1260, seed, which == "risk", li]); Ws = np.stack([o.rank_weights(C, k) for k in KS]); ar = np.arange(C)[:, None]
            halv = [(np.asarray(A), np.setdiff1d(np.arange(S), A)) for A in itertools.combinations(range(S), h) if 0 in A] if S == 10 else [(p_[:h], p_[h:]) for p_ in (rng.permutation(S) for _ in range(60))]
            r = {(q, n): np.zeros((len(halv), 2, len(KS))) for q in ("m", "mx", "plain", "corr") for n in ns}
            for hi, (H1, H2) in enumerate(halv):
                for si, (Hs, Ho) in enumerate(((H1, H2), (H2, H1))):
                    Yh = Y[:, Hs]; To = Y[:, Ho].mean(1); mh = Yh.mean(1); toth = Yh.sum(1); tau2, msw = o.anova(Yh); vm = mh.var(ddof=1)
                    mu = mh.mean() + (math.sqrt(tau2 / vm) if vm > 0 else 0.0) * (mh - mh.mean()); resid = (Yh - mh[:, None]) * math.sqrt(h / (h - 1))
                    for n in ns:
                        subs = list(itertools.combinations(range(h), n)) if S == 10 else [rng.choice(h, n, replace=False) for _ in range(400)]
                        for A in subs:
                            A = np.asarray(A); x = Yh[:, A].mean(1); pw = multi_tie_weights(x, Ws, tol); r[("m", n)][hi, si] += pw @ (x - (toth - Yh[:, A].sum(1)) / (h - n)); r[("mx", n)][hi, si] += pw @ (x - To)
                        r[("m", n)][hi, si] /= len(subs); r[("mx", n)][hi, si] /= len(subs)
                        for _ in range(100):
                            e1 = Yh[ar, rng.integers(0, h, (C, n))].mean(1) - mh; r[("plain", n)][hi, si] += multi_tie_weights(mh + e1, Ws, tol) @ e1
                            e2 = resid[ar, rng.integers(0, h, (C, n))].mean(1); r[("corr", n)][hi, si] += multi_tie_weights(mu + e2, Ws, tol) @ e2
                        r[("plain", n)][hi, si] /= 100; r[("corr", n)][hi, si] /= 100
            rec[name] = r
            if li % 6 == 0: print(which, li, name, f"{time.time() - T0:.0f}s", flush=True)
        for n in ns:
            for ki, k in enumerate(KS):
                g = lambda q: np.array([rec[nm][(q, n)][:, :, ki] for nm in names])           # (landscapes, halvings, 2)
                m, mx = g("m"), g("mx"); d = {}
                with np.errstate(divide="ignore", invalid="ignore"):
                    for q in ("plain", "corr"):
                        p_ = g(q); d[q + "_out"] = float(np.nanmedian(np.abs(p_ - m[:, :, ::-1]) / np.abs(m[:, :, ::-1]), 0).mean(1).mean())
                        d[q + "_in"] = float(np.median(np.abs(p_.mean((1, 2)) - mx.mean((1, 2))) / mx.mean((1, 2))))
                    d["two_measurements"] = float(np.nanmedian(np.abs(m[:, :, 0] - m[:, :, 1]) / np.abs(m.mean(2)), 0).mean())
                out[f"{which}|{k}_{n}"] = d; print(which, k, n, {a: round(100 * b, 1) for a, b in d.items()})
    save("resamp", {"seed": seed, "summary": out})



# ------------------------------------------------------------------------------------------- part seeds
def holm_reject(p, alpha=0.05):
    p = np.asarray(p); od = np.argsort(p); rej = np.zeros(len(p), bool)
    for i, j in enumerate(od):
        if p[j] <= alpha / (len(p) - i): rej[j] = True
        else: break
    return rej


def seed_effect(Y, rng, nperm=4000):
    """Two-way layout without replication, configuration by seed index: F of the seed-index main effect, its variance
    component as a share of the within-configuration variance, and a permutation p-value (the seed positions of every
    configuration permuted independently)."""
    C, S = Y.shape; g = Y.mean(); ssw = ((Y - Y.mean(1, keepdims=True)) ** 2).sum()
    def F(cm): ss = C * ((cm - g) ** 2).sum(-1); return (ss / (S - 1)) / ((ssw - ss) / ((C - 1) * (S - 1)))
    obs = float(F(Y.mean(0))); ge = 0
    for _ in range(nperm // 100):
        idx = np.argsort(rng.random((100, C, S)), 2); ge += int((F(np.take_along_axis(np.broadcast_to(Y, (100, C, S)), idx, 2).mean(1)) >= obs - 1e-12).sum())
    mse = (ssw - C * ((Y.mean(0) - g) ** 2).sum()) / ((C - 1) * (S - 1)); comp = max((obs - 1) * mse / C, 0.0)
    return obs, (1 + ge) / (nperm + 1), comp / (comp + mse) if comp + mse > 0 else 0.0


def part_seeds(seed):
    """Appendix A, "Seed indices" (D0600 to D0613): (a) the seed-index effect by a two-way analysis of variance with a
    permutation test, per landscape, with and without a Holm correction within the dataset, on ARLBench, Risk-Aware
    ARLBench and HPO-RL-Bench (the last from the cached arrays of rev7_rl3_cache.py, floor over all ten checkpoints);
    (b) exact ties between configurations in the same list position of the Risk-Aware ARLBench files against shuffled
    positions; (c) the inflation when every configuration draws its own seed indices against shared indices, in the
    half-split design of Appendix A, and the search-time bias and coverage of Section 4 under both designs."""
    res = {"anova": {}, "ties": {}, "own": {}}
    for which in ("arlbench", "risk", "hpo"):
        if which == "hpo":
            z = np.load(os.path.join(OUTDIR, "rev7_rl3_cache_main.npz")); L = {}
            for key in sorted(z.files):
                Yz = z[key]; v = Yz[np.isfinite(Yz)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1); L[key] = (key.split("|")[1], key.split("|")[0], np.maximum(np.where(np.isfinite(Yz), Yz, fl), fl)[:, :, -1])
        else: L = o.load(which)
        names = sorted(L); ps = []; sh = []
        for li, name in enumerate(names):
            f, p_, share = seed_effect(L[name][2], np.random.default_rng([1270, seed, li, len(names)])); ps.append(p_); sh.append(share)
        ps = np.array(ps); res["anova"][which] = {"n": len(names), "p_below_0.05": int((ps < 0.05).sum()), "holm": int(holm_reject(ps).sum()), "median_share": float(np.median(sh)), "p": dict(zip(names, ps.tolist()))}
        print(which, {k: v for k, v in res["anova"][which].items() if k != "p"}, f"{time.time() - T0:.0f}s", flush=True)
    # (b) ties in the same list position, raw values of the 19 files (no floor rule)
    import csv, glob
    keep = set(o.load_risk()); rng = np.random.default_rng([1271, seed])
    def col_ties(X):
        t = 0
        for j in range(X.shape[1]):
            a = X[:, j]; a = a[np.isfinite(a)]; _, c = np.unique(a, return_counts=True); t += int((c * (c - 1) // 2).sum())
        return t
    for f in sorted(glob.glob(os.path.join(o.DATA, "risk_arlbench", "dataset", "*.csv"))):
        name = os.path.basename(f)[:-4]
        if name not in keep: continue
        with open(f, newline="") as fh: X = np.array([[float(x) if x.strip().lower() not in ("nan", "") else np.nan for x in r["performance"].strip().strip("[]").replace("\n", " ").split(",")] for r in csv.DictReader(fh)])
        v = X[np.isfinite(X)]; vals, cnt = np.unique(v, return_counts=True); X = X.copy(); X[X == vals[cnt.argmax()]] = np.nan          # the most frequent value (a bound, the floor or zero) is not a tie of interest
        if np.isfinite(X).any(): mx, mn = np.nanmax(X), np.nanmin(X); X[(X == mx) | (X == mn)] = np.nan
        obs = col_ties(X); null = [col_ties(np.array([rng.permutation(r) for r in X])) for _ in range(200)]
        res["ties"][name] = {"observed": obs, "shuffle_mean": float(np.mean(null)), "shuffle_max": int(np.max(null)), "above_every_shuffle": bool(obs > np.max(null))}
    t = res["ties"]; print("ties: above every shuffle in", sum(v["above_every_shuffle"] for v in t.values()), "of", len(t), "; others:", sorted(v["observed"] for v in t.values() if not v["above_every_shuffle"]), f"{time.time() - T0:.0f}s", flush=True)
    # (c) own seed indices against shared ones
    KS = (4, 8, 16, 64); NS = (1, 3, 5); R = 3000
    for which in ("arlbench", "risk"):
        L = o.load(which); names = sorted(L); rat = {}; med = {}
        per = {nm: {} for nm in names}
        for li, name in enumerate(names):
            Y = L[name][2]; C, S = Y.shape; h = S // 2; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1272, seed, which == "risk", li]); Ws = np.stack([o.rank_weights(C, k) for k in KS]); acc = {(d, n): np.zeros(len(KS)) for d in ("shared", "own") for n in NS}; ar = np.arange(C)[:, None]
            for _ in range(R):
                pp = rng.permutation(S); A, B = pp[:h], pp[h:]; T = Y[:, B].mean(1)
                own_idx = np.argsort(rng.random((C, h)), 1)
                for n in NS:
                    x = Y[:, A[:n]].mean(1); acc[("shared", n)] += multi_tie_weights(x, Ws, tol) @ (x - T)
                    xo = Y[ar, A[own_idx[:, :n]]].mean(1); acc[("own", n)] += multi_tie_weights(xo, Ws, tol) @ (xo - T)
            for n in NS:
                for ki, k in enumerate(KS): per[name][f"{k}_{n}"] = (float(acc[("shared", n)][ki] / R), float(acc[("own", n)][ki] / R))
            if li % 10 == 0: print(which, "own seeds", li, f"{time.time() - T0:.0f}s", flush=True)
        for n in NS:
            for k in KS:
                sh_ = np.array([per[nm][f"{k}_{n}"][0] / o.pooled_sd(L[nm][2]) for nm in names]); ow = np.array([per[nm][f"{k}_{n}"][1] / o.pooled_sd(L[nm][2]) for nm in names])
                rat[f"{k}_{n}"] = float(np.nanmedian(ow / sh_)); med[f"{k}_{n}"] = float(np.median(ow) / np.median(sh_))
        res["own"][which] = {"median_ratio": rat, "ratio_of_medians": med}
        print(which, "median per-landscape ratio own/shared:", round(min(rat.values()), 4), "to", round(max(rat.values()), 4), "; ratio of medians:", round(min(med.values()), 4), "to", round(max(med.values()), 4), flush=True)
    # Section 4 under own seeds: search-time bias and coverage with selection, Risk-Aware ARLBench
    L = o.load_risk(); names = sorted(L); out = {}; TC = {3: 4.302652729911275, 5: 2.7764451051977987}
    for li, name in enumerate(names):
        Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = o.pooled_sd(Y); rng = np.random.default_rng([1273, seed, li]); Ws = np.stack([o.rank_weights(C, k) for k in (4, 8, 16)]); acc = {}; ar = np.arange(C)[:, None]
        for _ in range(R):
            pp = rng.permutation(S); N20, T = pp[:20], Y[:, pp[20:]].mean(1); oi = np.argsort(rng.random((C, 20)), 1)
            for n in (3, 5):
                for d, Xn in (("shared", Y[:, N20[:n]]), ("own", Y[ar, N20[oi[:, :n]]])):
                    x = Xn.mean(1); pw = multi_tie_weights(x, Ws, tol); cov = (np.abs(x - T) <= TC[n] * Xn.std(1, ddof=1) / math.sqrt(n) + tol).astype(float)
                    acc[(d, n, "bias")] = acc.get((d, n, "bias"), 0) + pw @ (x - T) / sd; acc[(d, n, "cov")] = acc.get((d, n, "cov"), 0) + pw @ cov
        out[name] = {f"{d}|{n}|{q}": (v / R).tolist() for (d, n, q), v in acc.items()}
    dmax = {"bias": 0.0, "cov": 0.0}
    for n in (3, 5):
        for ki in range(3):
            for q in ("bias", "cov"):
                a = np.median([out[nm][f"shared|{n}|{q}"][ki] for nm in names]); b = np.median([out[nm][f"own|{n}|{q}"][ki] for nm in names]); dmax[q] = max(dmax[q], abs(a - b))
    res["own"]["section4_largest_change_of_medians"] = dmax; print("Section 4 medians, own against shared seeds, largest change:", dmax)
    save("seeds", {"seed": seed, **res})



# ------------------------------------------------------------------------------------------- part count
def part_count(seed):
    """Section 4.1 and Appendix B, "The count of Section 4.1" (D0310, D0317, D0812, D0815, D0817, D0818): the protocol
    of Section 4.1 on Risk-Aware ARLBench with 20,000 seed permutations per landscape. Per landscape and search size:
    root-mean-square error of the search-time score, of the fresh-seed mean at m = n and at m = n + 2, the Monte Carlo
    standard error of each (20 batches) and of the paired differences, and the root-mean-square noise of the 30-seed
    held-out mean of the winner. Then the count of landscapes in which the fresh-seed mean has the lower error, the
    landscapes in which it has not, the count when each difference is redrawn 20,000 times from a normal distribution
    with its standard error (the root sum of squares of the two standard errors, the rule the paper states, and the
    paired one), and at m = n + 2 how many differences exceed two standard errors."""
    R = 20000; L = o.load_risk(); names = sorted(L); per = {}
    for li, name in enumerate(names):
        Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = o.pooled_sd(Y); rng = np.random.default_rng([1280, seed, li]); Ws = np.stack([o.rank_weights(C, k) for k in (4, 8, 16)]); acc = {}
        for _ in range(R):
            pp = rng.permutation(S); Tm = Y[:, pp[20:]]; T = Tm.mean(1); tn = Tm.var(1, ddof=1) / 30
            for n in (3, 5):
                x = Y[:, pp[:n]].mean(1); pw = multi_tie_weights(x, Ws, tol); f = Y[:, pp[n:2 * n]].mean(1); f2 = Y[:, pp[n:2 * n + 2]].mean(1)
                acc.setdefault(n, []).append(np.stack([pw @ (x - T) ** 2, pw @ (f - T) ** 2, pw @ (f2 - T) ** 2, pw @ tn]))
        row = {}
        for n in (3, 5):
            A = np.array(acc[n])                                            # (R, 4, 3)
            for ki, k in enumerate((4, 8, 16)):
                q = A[:, :, ki]; rm = np.sqrt(q.mean(0)); bq = np.sqrt(np.array([b.mean(0) for b in np.array_split(q, 20)])); se = bq.std(0, ddof=1) / math.sqrt(20)
                row[f"{k}_{n}"] = {"search": float(rm[0] / sd), "fresh": float(rm[1] / sd), "fresh_plus2": float(rm[2] / sd), "truth_noise": float(rm[3] / sd), "se_search": float(se[0] / sd), "se_fresh": float(se[1] / sd), "se_fresh_plus2": float(se[2] / sd),
                                   "se_paired": float((bq[:, 1] - bq[:, 0]).std(ddof=1) / math.sqrt(20) / sd), "se_paired_plus2": float((bq[:, 2] - bq[:, 0]).std(ddof=1) / math.sqrt(20) / sd)}
        per[name] = row; print(li, name, f"{time.time() - T0:.0f}s", flush=True)
    summ = {}; rng = np.random.default_rng([1281, seed]); losses = {}
    for k, n in o.SIX:
        c = [per[nm][f"{k}_{n}"] for nm in names]; d = np.array([x["fresh"] - x["search"] for x in c]); d2 = np.array([x["fresh_plus2"] - x["search"] for x in c])
        rss = np.array([math.hypot(x["se_fresh"], x["se_search"]) for x in c]); rss2 = np.array([math.hypot(x["se_fresh_plus2"], x["se_search"]) for x in c]); pse = np.array([x["se_paired"] for x in c]); pse2 = np.array([x["se_paired_plus2"] for x in c])
        e = {"fresh_lower": int((d < 0).sum()), "not_lower": [names[i] for i in np.flatnonzero(d >= 0)], "plus2_lower": int((d2 < 0).sum()), "plus2_beyond_2se_rss": int((d2 < -2 * rss2).sum()), "plus2_beyond_2se_paired": int((d2 < -2 * pse2).sum()),
             "truth_noise_median": float(np.median([x["truth_noise"] for x in c]))}
        for tag, se in (("rss", rss), ("paired", pse)):
            dr = (d[None] + se[None] * rng.standard_normal((20000, len(d))) < 0).sum(1); e[f"redraw_{tag}"] = {"min": int(dr.min()), "max": int(dr.max()), "share_16": float((dr == 16).mean()), "share_17": float((dr == 17).mean())}
        for nm in e["not_lower"]: losses[nm] = losses.get(nm, 0) + 1
        summ[f"{k}_{n}"] = e; print(k, n, json.dumps(e)[:420])
    print("sizes of six at which the fresh-seed mean is not lower:", losses)
    save("count", {"seed": seed, "R": R, "per_landscape": per, "summary": summ, "not_lower_sizes": losses})



# ------------------------------------------------------------------------------------------- part misc
def part_misc(seed):
    """Three small recomputations. (a) Appendix A, dependence between Risk-Aware ARLBench landscapes (D0111, D0599):
    for each pair of landscapes of one algorithm, the configurations are matched on the real-valued hyperparameter
    columns whose values recur in both files (more than 16 distinct values, more than half of them shared); with at
    least 50 matched configurations the Spearman correlation of their 50-seed means is the pair's entry, otherwise
    zero, as between algorithms; the participation ratio is L^2 over the sum of squared entries, and a second version
    sets the two landscapes of an environment to perfectly dependent. (b) Appendix F, the tenth environment (D1006):
    PPO on XLand DoorKey against the landscape in which every return is zero; with a reported tie as half a
    misordering and a held-out tie decided by a coin the rate is half the share of searches whose winner has a
    search-time score or a held-out mean of exactly zero; medians over ten environments with the nine rates of
    v10_own_recompute.py. (c) Appendix C (D0914): the HPO-RL-Bench landscapes in which the winner's own standard error
    is zero in more than 5% of searches, and how many of them are Atari landscapes with 108 configurations."""
    import csv, glob
    from scipy import stats
    res = {}
    # (a)
    L = o.load_risk(); tabs = {}
    for f in sorted(glob.glob(os.path.join(o.DATA, "risk_arlbench", "dataset", "*.csv"))):
        name = os.path.basename(f)[:-4]
        if name not in L: continue
        with open(f, newline="") as fh: rows = list(csv.DictReader(fh))
        cols = {}
        for c in rows[0]:
            if not c.startswith("hp_config"): continue
            raw = [r[c].strip() for r in rows]
            try: vals = [float(x) if x not in ("", "nan", "NaN") else float("nan") for x in raw]
            except ValueError: continue                                                   # not numeric
            if all(x.lstrip("-").isdigit() for x in raw): continue                         # an integer column, not real-valued
            cols[c] = [f"{x:.6g}" for x in vals]
        tabs[name] = cols
    order = []; blocks = []
    for alg in ("ppo", "dqn", "sac"):
        nm = [n for n in sorted(L) if n.startswith(alg + "_")]; K = np.eye(len(nm))
        for a in range(len(nm)):
            for b in range(a + 1, len(nm)):
                ta, tb = tabs[nm[a]], tabs[nm[b]]; use = [c for c in sorted(set(ta) & set(tb)) if len(set(ta[c])) > 16 and len(set(ta[c]) & set(tb[c])) > 0.5 * min(len(set(ta[c])), len(set(tb[c])))]
                if not use: continue
                ka = {}; kb = {}
                for i in range(len(next(iter(ta.values())))): ka[tuple(ta[c][i] for c in use)] = i
                for i in range(len(next(iter(tb.values())))): kb[tuple(tb[c][i] for c in use)] = i
                both = sorted(set(ka) & set(kb))
                if len(both) >= 50 and len(ka) == L[nm[a]][2].shape[0] and len(kb) == L[nm[b]][2].shape[0]:
                    K[a, b] = K[b, a] = stats.spearmanr(L[nm[a]][2].mean(1)[[ka[x] for x in both]], L[nm[b]][2].mean(1)[[kb[x] for x in both]])[0]
        blocks.append(K); order += nm
    n = len(order); K = np.zeros((n, n)); i = 0
    for b in blocks: K[i:i + len(b), i:i + len(b)] = b; i += len(b)
    envs = [x.split("_", 1)[1] for x in order]; K1 = K.copy()
    for a in range(n):
        for b in range(n):
            if a != b and envs[a] == envs[b]: K1[a, b] = 1.0
    res["dependence"] = {"participation_ratio": float(n ** 2 / (K ** 2).sum()), "same_environment_dependent": float(n ** 2 / (K1 ** 2).sum()), "pairs_with_a_correlation": int((np.triu(K, 1) != 0).sum())}
    print("dependence:", res["dependence"], flush=True)
    # (b)
    Y = L["ppo_xland_door_key"][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); rng = np.random.default_rng([1290, seed]); Ws = np.stack([o.rank_weights(C, k) for k in (4, 8, 16)]); acc = {3: 0.0, 5: 0.0}; R = 20000
    for _ in range(R):
        pp = rng.permutation(S); T = Y[:, pp[20:]].mean(1)
        for nn in (3, 5):
            x = Y[:, pp[:nn]].mean(1); acc[nn] = acc[nn] + multi_tie_weights(x, Ws, tol) @ ((np.abs(x) <= tol) | (np.abs(T) <= tol)).astype(float)
    tenth = {f"{k}_{nn}": float(0.5 * acc[nn][ki] / R) for nn in (3, 5) for ki, k in enumerate((4, 8, 16))}
    nine = json.load(open(os.path.join(OUTDIR, "v10_own_recompute_C_s1.json")))["datasets"]["Risk-Aware ARLBench"]["environments"]
    med = {c: float(np.median([e["cells"][f"equal_k{c.split('_')[0]}_n{c.split('_')[1]}"]["search_misordered"] for e in nine.values()] + [tenth[c]])) for c in tenth}
    res["tenth"] = {"door_key_rate": tenth, "median_over_ten": med}; print("tenth environment:", {c: round(100 * v, 1) for c, v in tenth.items()}, "medians over ten:", {c: round(100 * v, 1) for c, v in med.items()}, flush=True)
    # (c)
    z = np.load(os.path.join(OUTDIR, "rev7_rl3_cache_main.npz")); out = {}
    for key in sorted(z.files):
        Yz = z[key]; v = Yz[np.isfinite(Yz)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1); Y = np.maximum(np.where(np.isfinite(Yz), Yz, fl), fl)[:, :, -1]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); row = {"C": int(C), "at_floor": float((Y <= fl).mean())}
        for k, nn in ((4, 3), (16, 3)):
            w = o.rank_weights(C, k); sh = 0.0; cnt = 0
            for A in itertools.combinations(range(S), nn):
                x = Y[:, A].mean(1); sh += float(o.tie_weights(x, w, tol) @ (Y[:, A].std(1, ddof=1) <= tol)); cnt += 1
            row[f"zero_se_{k}_{nn}"] = sh / cnt
        out[key] = row
    ATARI = lambda key: out[key]["C"] == 108
    for k, nn in ((4, 3), (16, 3)):
        fl_ = [key for key in out if out[key][f"zero_se_{k}_{nn}"] > 0.05]; print(f"HPO-RL-Bench best of {k} on {nn}: zero-error-bar landscapes {len(fl_)}, with 108 configurations {sum(ATARI(x) for x in fl_)}", flush=True)
        res[f"hpo_zero_error_bar_{k}_{nn}"] = {"n": len(fl_), "with_108_configurations": int(sum(ATARI(x) for x in fl_)), "names": fl_}
    res["hpo"] = out
    save("misc", {"seed": seed, **res})


EK = {k: o.e_max(k) for k in (4, 8, 16, 64)}
PARTS = {"t3ties": part_t3ties, "onesearch": part_onesearch, "narrow": part_narrow, "vratio": part_vratio, "estimators": part_estimators, "resamp": part_resamp, "seeds": part_seeds, "count": part_count, "misc": part_misc}
if __name__ == "__main__":
    o.need_data()
    PARTS[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 1)
