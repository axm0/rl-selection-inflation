"""The two figures of the consequence-level result (plotting only; reads pilots/out/rev8_*.json).

Writes paper1/figures/v4/rev8_fig1_rankings.{pdf,png}, rev8_fig2_default.{pdf,png} and rev8_README.md (captions and the
numbers each panel shows). Style follows paper1/figures/v4/make_figures_v4.py (constants copied, not imported: importing it would regenerate that
figure set): DejaVu Sans 7 pt, double-column width 7.0 in, and its colour convention, orange = search-time score and
blue = fresh seeds (the first two slots of the palette that file documents as checked with validate_palette.js).
Colour is used for the report type only; the two collections are told apart by marker shape and fill in neutral ink
(RL-1 open circle, RL-2 filled square), so no hue means two things.

Run:  python -I pilots/rev8_figures.py
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "pilots" / "out"; FIG = ROOT / "paper1" / "figures" / "v4"
COL2 = 7.0
INK, INK2, GRID, AXIS = "#191919", "#666666", "#dddddd", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
COLL = {"RL-1": dict(marker="o", ms=4.0, mfc="white", mec=INK, mew=0.8), "RL-2": dict(marker="s", ms=3.8, mfc="#4d4d4d", mec="white", mew=0.5)}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
    "axes.linewidth": 0.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150, "axes.unicode_minus": True,
})
K1, K2, N = 16, 4, 3                      # the reference cell of both figures (post-hoc choice; all cells are in the tables)
README = []


def jl(name): return json.load(open(OUT / f"rev8_{name}.json"))
def g(c, a): return c[a][0] if a in c else float("nan")


def panel(ax, letter, text):
    ax.set_title(f"{letter}  {text}", loc="left", fontsize=7, pad=4, color=INK, fontweight="bold")


def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def diag(ax, xlabel, ylabel, lo=0):
    ax.plot([lo, 100], [lo, 100], color=AXIS, lw=0.6, zorder=1); pad = (100 - lo) * 0.03; ax.set_xlim(lo - pad, 100 + pad); ax.set_ylim(lo - pad, 100 + pad); ax.set_aspect("equal")
    t = [0, 25, 50, 75, 100] if lo == 0 else list(range(lo, 101, 20)); ax.set_xticks(t); ax.set_yticks(t); ax.grid(True); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def pts(ax, coll, xs, ys):
    ax.plot(xs, ys, ls="none", zorder=3 if coll == "RL-1" else 2, label=f"{coll} ({len(xs)})", **COLL[coll])


def fig1():
    p2, p1 = jl("pairs_rl2"), jl("pairs_rl1"); n2, n1 = jl("null_rl2"), jl("null_rl1")
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0], "wspace": 0.5})

    # a: equal search sizes, RL-2, one row per environment
    ax = axs[0]; P = p2["pairs"]; key = f"AB|{K1}|{K1}|{N}"
    envs = sorted(P, key=lambda e: abs(g(P[e]["cells"][key], "d_true")) / P[e]["s_top_pair"]); rows = []
    for y, e in enumerate(envs):
        c = P[e]["cells"][key]; a, b = 100 * g(c, "flip_naive"), 100 * g(c, "flip_fresh")
        ax.plot([a, b], [y, y], color=AXIS, lw=0.7, zorder=2)
        ax.plot(a, y, marker="s", ms=4.2, mfc=ORANGE, mec="white", mew=0.5, ls="none", zorder=4); ax.plot(b, y, marker="o", ms=4.2, mfc="white", mec=BLUE, mew=1.1, ls="none", zorder=3)
        rows.append((e, P[e]["algA"], P[e]["algB"], abs(g(c, "d_true")) / P[e]["s_top_pair"], a, b))
    ax.set_yticks(range(len(envs))); ax.set_yticklabels([f"{e.replace('_', ' ')}" for e in envs]); ax.set_ylim(-0.6, len(envs) - 0.4)
    ax.axvline(50, color=AXIS, lw=0.6, ls=(0, (3, 2))); ax.text(51, len(envs) - 0.75, "coin flip", ha="left", va="top", fontsize=6.5, color=INK2)
    ax.set_xlim(-2, 64); ax.set_xticks([0, 20, 40, 60]); ax.grid(True, axis="x"); ax.set_xlabel("comparisons ranked wrongly (%)")
    ax.legend(handles=[Line2D([], [], marker="s", ms=4.2, mfc=ORANGE, mec="white", ls="none", label="search-time\nscores"), Line2D([], [], marker="o", ms=4.2, mfc="white", mec=BLUE, mew=1.1, ls="none", label="fresh seeds")],
              loc="lower left", bbox_to_anchor=(14.5, 5.25), bbox_transform=ax.transData)
    panel(ax, "a", "Equal tuning")
    README.append(f"Panel a (RL-2, both algorithms best of {K1} on {N} seeds; environments ordered by the absolute true gap, smallest at the bottom):\n\n| Environment | Algorithms | abs. true gap, top-quarter seed SDs | wrong ranking, search-time scores % | wrong ranking, fresh seeds % |\n|---|---|---|---|---|")
    README.extend(f"| {e} | {a} v {b} | {t:.2f} | {x:.1f} | {y:.1f} |" for e, a, b, t, x, y in rows[::-1])

    # b: unequal search sizes, both collections, one point per scenario
    ax = axs[1]; diag(ax, "favoured truly ahead (%)", "favoured reported ahead (%)"); stats = {}
    for coll, d in (("RL-1", p1), ("RL-2", p2)):
        xs, ys = [], []
        for e, p in d["pairs"].items():
            for o in ("AB", "BA"):
                c = p["cells"][f"{o}|{K1}|{K2}|{N}"]; xs.append(100 * g(c, "win_true")); ys.append(100 * g(c, "win_naive"))
        pts(ax, coll, xs, ys); stats[coll] = (len(xs), float(np.mean(xs)), float(np.mean(ys)), int(np.sum(np.array(ys) > np.array(xs))))
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0)); panel(ax, "b", f"Tuned more: {K1} v {K2}")
    README.append(f"\nPanel b (two algorithms on one environment, the favoured one best of {K1} and the baseline best of {K2}, {N} seeds; one point per scenario):\n\n| Collection | scenarios | favoured truly ahead %, mean | favoured reported ahead %, mean | scenarios above the diagonal |\n|---|---|---|---|---|")
    README.extend(f"| {c} | {s[0]} | {s[1]:.1f} | {s[2]:.1f} | {s[3]} |" for c, s in stats.items())

    # c: the same algorithm against itself
    ax = axs[2]; diag(ax, "larger search truly ahead (%)", "larger search reported ahead (%)", lo=40); stats = {}
    for coll, d in (("RL-1", n1), ("RL-2", n2)):
        xs = [100 * g(p["cells"][f"{K1}|{K2}|{N}"], "win_true") for p in d["landscapes"].values()]; ys = [100 * g(p["cells"][f"{K1}|{K2}|{N}"], "win_naive") for p in d["landscapes"].values()]
        pts(ax, coll, xs, ys); stats[coll] = (len(xs), float(np.median(xs)), float(np.median(ys)), float(np.min(xs)), float(np.max(xs)))
    ax.axhline(100 * K1 / (K1 + K2), color=AXIS, lw=0.6, ls=(0, (3, 2)), zorder=1); ax.text(41, 100 * K1 / (K1 + K2) + 1.5, f"{K1} / ({K1} + {K2}) = 80%", fontsize=6.5, color=INK2, ha="left", va="bottom")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0)); panel(ax, "c", f"Same algorithm: {K1} v {K2}")
    README.append(f"\nPanel c (one algorithm against itself, best of {K1} against best of {K2} on {N} seeds; one point per landscape):\n\n| Collection | landscapes | larger search truly ahead %, median (range) | larger search reported ahead %, median |\n|---|---|---|---|")
    README.extend(f"| {c} | {s[0]} | {s[1]:.1f} ({s[3]:.1f} to {s[4]:.1f}) | {s[2]:.1f} |" for c, s in stats.items())
    save(fig, "rev8_fig1_rankings")


def fig2():
    d2, d1 = jl("default_rl2"), jl("default_rl1")
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.35), gridspec_kw={"wspace": 0.3})
    README.append(f"\nFigure 2 (tuned configuration, best of {K1} on {N} seeds, against a default scored on {N} seeds; one point per landscape):\n\n| Default | Collection | landscapes | tuned truly ahead %, median | tuned reported ahead %, median | reported ahead but truly behind %, median |\n|---|---|---|---|---|---|")
    for ax, (a, lab), letter in zip(axs, (("q50", "a median default"), ("q75", "a good default"), ("q90", "a strong default")), "abc"):
        diag(ax, "tuned truly ahead (%)", "tuned reported ahead (%)" if letter == "a" else "")
        for coll, d in (("RL-1", d1), ("RL-2", d2)):
            cs = [p["cells"][f"{a}|{K1}|{N}"] for p in d["landscapes"].values()]; xs = [100 * g(c, "win_true") for c in cs]; ys = [100 * g(c, "win_naive") for c in cs]
            pts(ax, coll, xs, ys)
            README.append(f"| {lab} ({a}) | {coll} | {len(xs)} | {np.median(xs):.1f} | {np.median(ys):.1f} | {100 * np.median([g(c, 'falsewin_naive') for c in cs]):.1f} |")
        panel(ax, letter, f"Against {lab}")
        if letter == "a": ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0))
    save(fig, "rev8_fig2_default")


CAPTIONS = f"""# rev8 figures: does selection inflation change a conclusion?

Generated by `pilots/rev8_figures.py` from `pilots/out/rev8_*.json` (plotting only). The numbers under each caption
are the numbers the panels show. Reference cell of both figures: best of {K1} (against best of {K2} where sizes differ)
on {N} seeds per configuration; every other cell is in `pilots/out/rev8_tables.log`.

## Figure rev8_fig1_rankings

**Caption.** Selection inflation and the ranking of two tuned methods. **(a)** Two algorithms on one environment of
RL-2, each tuned by best of {K1} on {N} seeds: share of comparisons in which the ranking of the two winners differs
from the ranking by their held-out means, when the winners are compared by their search-time scores (orange squares)
and by {N} fresh seeds each (blue circles). Environments are ordered by the absolute true gap between the algorithms, smallest at the
bottom. **(b)** The same comparison when one algorithm, the favoured one, is tuned by best of {K1} and the other by
best of {K2}: how often the favoured algorithm is reported ahead against how often it is truly ahead; one point per
scenario, each algorithm of each environment favoured in turn (open circles: RL-1; filled squares: RL-2). Points above the diagonal are comparisons in which
unequal inflation helps the favoured algorithm. **(c)** One algorithm against itself, best of {K1} against best of
{K2} on the same landscape: the larger search's search-time score is ahead in {K1} / ({K1} + {K2}) = 80% of comparisons
whatever the landscape (dashed line; ties at a score ceiling lower it), and its winner is truly ahead less often.
"""


def main():
    fig1(); README.insert(0, CAPTIONS); n1 = len(README)
    fig2()
    README.insert(n1, """
## Figure rev8_fig2_default

**Caption.** A tuned configuration against a default. The tuned configuration is the best of %d on %d seeds and the
default is one fixed configuration scored on %d seeds, drawn from the 45th to 55th (a), 70th to 80th (b) or 85th to
95th (c) percentile of the landscape's configurations. Each point is one landscape (open circles: RL-1; filled squares: RL-2): how often the tuned configuration
is reported ahead of the default on search-time scores against how often its held-out mean is ahead. A default is not
selected, so nothing cancels the winner's inflation; the stronger the default, the further the points sit above the
diagonal. The datasets mark no default configuration; the percentile bands are stand-ins.""" % (K1, N, N))
    (FIG / "rev8_README.md").write_text("\n".join(README) + "\n")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
