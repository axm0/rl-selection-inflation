"""Separate check: disjoint-seed tests for (a), (b), (c) and the estimation noise of the measured inflation.
Per random halving of the seeds into H1, H2 (RL-1 5/5: all 126; RL-2 25/25: NH random) and per half h:
  m_h      measured inflation from half h alone: selection n-subset of h, truth = the other seeds of h (same estimand as the report's)
  mx_h     the main protocol: selection n-subset of h, truth = the other half
  a_h      formula (a) from half h's one-way ANOVA;   d_h plain bootstrap of half h's values (model d);   d2_h residual bootstrap, shrunk means,
           variance made unbiased (model d2);   vr_h top-quarter variance ratio from half h (quarter picked on part of h, variance on the rest)
Then: in-sample error |pred_h - mx_h| / mx_h (prediction inputs and selection runs are the SAME runs, the main design), out-of-sample error
|pred_h - m_other| / m_other (no run shared), and the replicate floor |m_1 - m_2| / mean (two measurements, no model).
Usage: a5_half.py <RL-1|RL-2>"""
import itertools, json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
c.need_cache()
coll = sys.argv[1]; log = c.Log(c.SC + f"/a5_half_{coll}.log"); KS = (4, 8, 16); NS = (3,) if coll == "RL-1" else (3, 5); NH = 60; RB = 100
EK = {k: c.emax(k) for k in KS}; L = c.load(coll); res = []

def boot_models(YA, n, rng, tol):
    C, nA = YA.shape; mA = YA.mean(1); msw, msb, sb2 = c.anova1(YA); vm = mA.var(ddof=1)
    mu = mA.mean() + (math.sqrt(sb2 / vm) if vm > 0 else 0.0) * (mA - mA.mean()); resid = (YA - mA[:, None]) * math.sqrt(nA / (nA - 1)); ar = np.arange(C)[None, :, None]
    e1 = YA[ar, rng.integers(0, nA, (RB, C, n))].mean(2) - mA[None]; e2 = resid[ar, rng.integers(0, nA, (RB, C, n))].mean(2)
    o1 = c.exact_k(mA[None] + e1, {"d": e1}, KS, rng, tol); o2 = c.exact_k(mu[None] + e2, {"d": e2}, KS, rng, tol)
    return {k: float(o1[k]["d"].mean()) for k in KS}, {k: float(o2[k]["d"].mean()) for k in KS}, {k: c.formula_a(msw, sb2, k, n, EK) for k in KS}

for li, (name, env, Y) in enumerate(L):
    rng = np.random.default_rng([55, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = 1e-9 * np.ptp(Y); sd = c.pooled_sd(Y)
    if coll == "RL-1": halvings = [(np.array(A), np.array([x for x in range(S) if x not in A])) for A in itertools.combinations(range(S), nA) if 0 in A]
    else: halvings = [(p[:nA], p[nA:]) for p in (rng.permutation(S) for _ in range(NH))]
    rec = {f"{q}_k{k}_n{n}": [] for q in ("m", "mx", "a", "d", "d2") for k in KS for n in NS}; rec["vr"] = []
    for H1, H2 in halvings:
        row = {key: [] for key in rec}
        for Hs, Ho in ((H1, H2), (H2, H1)):
            Yh = Y[:, Hs]; To = Y[:, Ho].mean(1)
            # vr within the half
            v = []
            for _ in range(6):
                p = rng.permutation(nA); P, Q = p[:nA // 2], p[nA // 2:]; tq = np.argsort(-Yh[:, P].mean(1))[:C // 4]; vq = Yh[:, Q].var(1, ddof=1); v.append(vq[tq].mean() / vq.mean() if vq.mean() > 0 else np.nan)
            row["vr"].append(float(np.nanmean(v)))
            for n in NS:
                if coll == "RL-1": subs = np.array(list(itertools.combinations(range(nA), n))); reps = 3
                else: subs = np.argsort(rng.random((400, nA)), 1)[:, :n]; reps = 1
                mask = np.zeros((len(subs), nA), bool); np.put_along_axis(mask, subs, True, 1)
                X = (Yh[None] * mask[:, None, :]).sum(2) / n; Tw = (Yh[None] * ~mask[:, None, :]).sum(2) / (nA - n)
                acc = {k: [[], []] for k in KS}
                for _ in range(reps):
                    o = c.exact_k(X, {"dw": X - Tw, "dx": X - To[None]}, KS, rng, tol)
                    for k in KS: acc[k][0].append(o[k]["dw"].mean()); acc[k][1].append(o[k]["dx"].mean())
                d1, d2, a = boot_models(Yh, n, rng, tol)
                for k in KS:
                    row[f"m_k{k}_n{n}"].append(float(np.mean(acc[k][0]))); row[f"mx_k{k}_n{n}"].append(float(np.mean(acc[k][1]))); row[f"a_k{k}_n{n}"].append(a[k]); row[f"d_k{k}_n{n}"].append(d1[k]); row[f"d2_k{k}_n{n}"].append(d2[k])
        for key in rec: rec[key].append(row[key])
    res.append({"name": name, "env": env, "sd": sd, **{k: (np.array(v) / (1 if k == "vr" else sd)).tolist() for k, v in rec.items()}})
    log(f"{li:2d} {name:36s} t={c.time.time() - c.T0:.0f}s  m16_3 halves mean {np.mean(rec['m_k16_n3']) / sd:.3f} sd-between-halves {np.std(np.diff(np.array(rec['m_k16_n3']), axis=1)) / sd / math.sqrt(2):.3f}")
json.dump(res, open(c.SC + f"/a5_half_{coll}.json", "w"))
log("done", round(c.time.time() - c.T0), "s")
