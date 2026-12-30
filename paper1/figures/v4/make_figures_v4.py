"""Figures for an early draft of the paper (version 4 of the figure set). Every figure is drawn from saved outputs in pilots/out/.

Run from the project root:  python -I -B paper1/figures/v4/make_figures_v4.py
Writes PDF and PNG files to paper1/figures/v4/ and the list of files with their sources to
paper1/figures/v4/figures_manifest.json. No analysis is run here.

Sources
  fig1, fig2, figS2   pilots/out/rev7_inflation_rl12.json        (rev7_inflation.py)
  fig3, figS3, fig4, figS4   pilots/out/rev6_reporting.json      (rev6_reporting.py, the main run)
  fig5                pilots/out/rev7_seedcost.json              (rev7_seedcost.py)
  figA1               pilots/out/rev5_reliability.json           (rev5_reliability.py)
  figA2               pilots/out/reliability_curve.csv           (reliability_curve.py)
  figA3               pilots/out/rev5_budgets.json               (rev5_budgets.py)
Style: single-column width 3.4 in (double-column 7.0 in for figS4), 7 pt text, no titles inside the plot area (panel
labels name the collection only), categorical colours in fixed order from a palette checked for colour-vision
deficiency (blue, orange, aqua, yellow; validate_palette.js: all checks pass, contrast warning relieved by markers,
line styles and direct labels), diverging blue-grey-red for the variance ratio.
"""
import csv, json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

HERE = "paper1/figures/v4"; OUTD = "pilots/out"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"; INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#d9d9d9", "#f18a59", "#b3261e"])
W1, W2 = 3.4, 7.0
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.minor.width": 0.3, "ytick.minor.width": 0.3, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "savefig.dpi": 300, "lines.linewidth": 1.2, "lines.markersize": 3.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4})
MANIFEST = []


def save(fig, name, sources):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); MANIFEST.append({"file": name, "sources": sources}); print("wrote", name)


def tag(ax, s, above=False):
    """Panel label (names the panel only; captions carry the titles). above=True puts it over the axes where the top of the plot area holds data."""
    if above: ax.set_title(s, loc="left", fontsize=7, fontweight="bold", color=INK, pad=3)
    else: ax.text(0.03, 0.97, s, transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK, fontweight="bold")


def plain_log(ax, axis, ticks):
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks); (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{t:g}" for t in ticks]); (ax.xaxis if axis == "x" else ax.yaxis).set_minor_formatter(matplotlib.ticker.NullFormatter())


# ------------------------------------------------------------------------------------------------ Figure 1
def fig1(I):
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.25), sharex=True, sharey=True); norm = Normalize(-3, 3); lim = (0.012, 3.0)
    for ax, coll in zip(axs, ("RL-1", "RL-2")):
        L = I["per_landscape"][coll]; x = np.array([r["cells"]["k16_n3"]["formula"] for r in L]); y = np.array([r["cells"]["k16_n3"]["meas"] for r in L])
        c = np.log2(np.maximum([r["vr_A_mean"] for r in L], 0.05)); fl = np.array([r["cells"]["k16_n3"]["zero_se"] > 0.05 for r in L]); g = np.array(lim)
        ax.fill_between(g, g / 1.25, g * 1.25, color="#eeeeee", lw=0, zorder=0); ax.plot(g, g, color=MUTED, lw=0.6, zorder=1)
        for f in (0.5, 2.0): ax.plot(g, g / f, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.scatter(x[~fl], y[~fl], c=c[~fl], cmap=DIV, norm=norm, s=13, marker="o", edgecolors=INK, linewidths=0.3, zorder=3)
        sc = ax.scatter(x[fl], y[fl], c=c[fl], cmap=DIV, norm=norm, s=17, marker="s", edgecolors=INK, linewidths=0.9, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); plain_log(ax, "x", [0.03, 0.1, 0.3, 1]); plain_log(ax, "y", [0.03, 0.1, 0.3, 1]); ax.set_aspect("equal"); tag(ax, coll)
        ax.set_xlabel("formula's prediction\n(pooled seed SDs)")
    axs[0].set_ylabel("measured inflation (pooled seed SDs)")
    fig.legend(handles=[Line2D([], [], marker="s", ls="", mfc="#d9d9d9", mec=INK, mew=0.9, ms=4, label="flagged landscape"), Line2D([], [], color=MUTED, lw=0.6, label="equal (band: within 25%)"), Line2D([], [], color=MUTED, lw=0.5, ls=(0, (3, 2)), label="factor of two")],
               loc="upper center", ncol=3, bbox_to_anchor=(0.54, 0.99), handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
    cb = fig.colorbar(sc, ax=axs, orientation="horizontal", fraction=0.05, pad=0.3, aspect=40); cb.set_ticks([-3, -2, -1, 0, 1, 2, 3]); cb.set_ticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    cb.set_label("seed variance of the top quarter / of all configurations"); cb.outline.set_linewidth(0.4)
    save(fig, "fig1_measured_vs_predicted", ["pilots/out/rev7_inflation_rl12.json"])


# ------------------------------------------------------------------------------------------------ Figure 2
def fig2(I):
    S = I["summary"]; ks = [4, 8, 16, 64]; ek = I["settings"]["emax"]; fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True)
    for ax, coll in zip(axs, ("RL-1", "RL-2")):
        ax.plot(ks, [ek[str(k)] for k in ks], color=MUTED, lw=0.7, ls=":", zorder=1)
        for n, col, mk in ((1, BLUE, "o"), (3, ORANGE, "s"), (5, AQUA, "^")):
            m = np.array([S[f"{coll}|k{k}_n{n}"]["meas_median"] for k in ks]); f = [S[f"{coll}|k{k}_n{n}"]["formula_median"] for k in ks]
            ax.fill_between(ks, m[:, 1], m[:, 2], color=col, alpha=0.16, lw=0, zorder=2); ax.plot(ks, m[:, 0], color=col, marker=mk, zorder=4, mec="white", mew=0.4); ax.plot(ks, f, color=col, lw=0.9, ls=(0, (4, 2)), zorder=3)
            if coll == "RL-1": ax.text(70, m[-1, 0], f"{n} seed" + ("s" if n > 1 else ""), color=INK, fontsize=6.2, va="center", ha="left")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); plain_log(ax, "x", ks); plain_log(ax, "y", [0.1, 0.2, 0.5, 1, 2]); ax.set_xlim(3.4, 150 if coll == "RL-1" else 76); ax.set_ylim(0.07, 3.2); tag(ax, coll)
    fig.supxlabel("configurations searched, k", fontsize=7, x=0.56, y=-0.03)
    axs[0].set_ylabel("inflation of the winner's score\n(pooled seed SDs)")
    axs[1].legend(handles=[Line2D([], [], color=INK, marker="o", ms=3, label="measured (median)"), Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="formula (median)"), Line2D([], [], color=MUTED, lw=0.7, ls=":", label="ceiling, 1 seed")],
                  loc="lower right", handlelength=2.2, borderaxespad=0.1, labelspacing=0.25)
    save(fig, "fig2_inflation_by_search_size", ["pilots/out/rev7_inflation_rl12.json"])


def figS2(I):
    S = I["summary"]; ns = [1, 2, 3, 4, 5]; fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True)
    for ax, coll in zip(axs, ("RL-1", "RL-2")):
        for k, col, mk in ((4, BLUE, "o"), (8, ORANGE, "s"), (16, AQUA, "^"), (64, YELLOW, "D")):
            m = np.array([S[f"{coll}|k{k}_n{n}"]["meas_median"] for n in ns]); f = [S[f"{coll}|k{k}_n{n}"]["formula_median"] for n in ns]
            ax.fill_between(ns, m[:, 1], m[:, 2], color=col, alpha=0.14, lw=0, zorder=2); ax.plot(ns, m[:, 0], color=col, marker=mk, zorder=4, mec="white", mew=0.4, label=f"best of {k}"); ax.plot(ns, f, color=col, lw=0.9, ls=(0, (4, 2)), zorder=3)
        ax.set_yscale("log"); plain_log(ax, "y", [0.1, 0.2, 0.5, 1, 2]); ax.set_xticks(ns); ax.set_ylim(0.06, 3.2); tag(ax, coll)
    fig.supxlabel("seeds per configuration, n", fontsize=7, x=0.56, y=-0.03); axs[0].set_ylabel("inflation of the winner's score\n(pooled seed SDs)"); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h + [Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)))], l + ["formula"], loc="upper center", ncol=5, bbox_to_anchor=(0.54, 1.04), handlelength=1.8, columnspacing=0.9)
    save(fig, "figS2_inflation_by_seeds", ["pilots/out/rev7_inflation_rl12.json"])


# ------------------------------------------------------------------------------------------------ Figures 3 and 4
def rep_get(R, which, key, a, unit=True):
    return np.array([r[which]["cells"][key][a] / (r[which]["pooled_sd"] if unit else 1.0) for r in R["per_landscape"]])


def fig3_panel(ax, R, k, n, ms, legend=False):
    key = f"k{k}_n{n}"; mm = [m for m in ms if n + m <= 20]
    F = np.stack([rep_get(R, "real", key, f"rmse_fresh{m}_raw") for m in mm], 1)
    for row in F: ax.plot(mm, row, color=BLUE, lw=0.35, alpha=0.3, zorder=1)
    nv = np.median(rep_get(R, "real", key, "rmse_naive_raw")); nvn = np.median(rep_get(R, "normal", key, "rmse_naive_raw"))
    ax.axvline(n, color=MUTED, lw=0.5, ls=":", zorder=0); ax.axhline(nv, color=ORANGE, lw=1.2, zorder=3); ax.axhline(nvn, color=ORANGE, lw=0.9, ls=(0, (4, 2)), zorder=2)
    for a, col, mk in (("fresh", BLUE, "o"), ("pool", AQUA, "^")):
        ax.plot(mm, [np.median(rep_get(R, "real", key, f"rmse_{a}{m}_raw")) for m in mm], color=col, marker=mk, mec="white", mew=0.4, zorder=5)
        ax.plot(mm, [np.median(rep_get(R, "normal", key, f"rmse_{a}{m}_raw")) for m in mm], color=col, lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.set_yscale("log"); plain_log(ax, "y", [0.2, 0.3, 0.5, 1, 2]); ax.set_ylim(0.17, 2.6); ax.set_xticks(mm); ax.set_xlim(2, 16)


def fig3(R):
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True); ms = (3, 5, 10, 15)
    for ax, n in zip(axs, (3, 5)):
        fig3_panel(ax, R, 8, n, ms); tag(ax, f"search on {n} seeds")
    fig.supxlabel("fresh seeds for the winner, m", fontsize=7, x=0.56, y=-0.03)
    axs[0].set_ylabel("root-mean-square error of the report\n(pooled seed SDs)")
    fig.legend(handles=[Line2D([], [], color=ORANGE, label="search-time score"), Line2D([], [], color=BLUE, marker="o", ms=3, label="fresh seeds"), Line2D([], [], color=AQUA, marker="^", ms=3, label="pooled"),
                        Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="normal data")], loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.04), handlelength=1.8, columnspacing=0.9)
    save(fig, "fig3_report_error", ["pilots/out/rev6_reporting.json"])


def figS3(R):
    fig, axs = plt.subplots(2, 2, figsize=(W1, 3.6), sharey=True, sharex=True); ms = (3, 5, 10, 15)
    for i, k in enumerate((4, 16)):
        for j, n in enumerate((3, 5)):
            fig3_panel(axs[i, j], R, k, n, ms); tag(axs[i, j], f"best of {k} on {n} seeds")
    fig.supxlabel("fresh seeds for the winner, m", fontsize=7, x=0.54, y=0.02)
    fig.supylabel("root-mean-square error of the report (pooled seed SDs)", fontsize=7, x=-0.02)
    fig.legend(handles=[Line2D([], [], color=ORANGE, label="search-time score"), Line2D([], [], color=BLUE, marker="o", ms=3, label="fresh seeds"), Line2D([], [], color=AQUA, marker="^", ms=3, label="pooled"),
                        Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="normal data")], loc="upper center", ncol=4, bbox_to_anchor=(0.52, 0.96), handlelength=1.8, columnspacing=0.9)
    save(fig, "figS3_report_error_k4_k16", ["pilots/out/rev6_reporting.json"])


def fig4(R):
    fig, ax = plt.subplots(figsize=(W1, 2.3)); key = "k8_n3"; ms = (3, 5, 7, 10, 15)
    F = np.stack([rep_get(R, "real", key, f"c_fresh{m}", False) for m in ms], 1); N = np.stack([rep_get(R, "normal", key, f"c_fresh{m}", False) for m in ms], 1)
    for row in F: ax.plot(ms, row, color=BLUE, lw=0.4, alpha=0.35, zorder=1)
    ax.axhline(0.95, color=MUTED, lw=0.6, ls=":", zorder=0); ax.plot(ms, np.median(F, 0), color=BLUE, marker="o", mec="white", mew=0.4, zorder=4); ax.plot(ms, np.median(N, 0), color=INK, lw=0.9, ls=(0, (4, 2)), marker="s", ms=2.5, zorder=3)
    ax.text(15.3, np.median(F, 0)[-1], "RL-2, median", fontsize=6.2, va="center"); ax.text(15.3, np.median(N, 0)[-1] - 0.012, "normal data", fontsize=6.2, va="center"); ax.text(15.3, 0.962, "nominal", fontsize=6.2, va="center", color=MUTED)
    ax.set_xticks(ms); ax.set_xlim(2.5, 19.5); ax.set_ylim(0.5, 1.0); ax.set_xlabel("seeds in the interval (fresh seeds of the winner), m"); ax.set_ylabel("coverage of the nominal 95% t-interval\n(share of searches)")
    save(fig, "fig4_coverage_vs_seeds", ["pilots/out/rev6_reporting.json"])


def figS4(R):
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.6), sharey=True, sharex=True)
    for i, n in enumerate((3, 5)):
        for j, k in enumerate((4, 8, 16)):
            ax = axs[i, j]; key = f"k{k}_n{n}"; a = rep_get(R, "real", key, "c_sel", False); b = rep_get(R, "real", key, "c_unsel", False)
            for x, y in zip(a, b): ax.plot([0, 1], [x, y], color=ORANGE if x < y else BLUE, lw=0.7, alpha=0.8, marker="o", ms=2.2, mec="white", mew=0.3, zorder=3)
            na, nb = np.median(rep_get(R, "normal", key, "c_sel", False)), np.median(rep_get(R, "normal", key, "c_unsel", False))
            ax.plot([-0.12, 0.12], [na, na], color=INK, lw=1.1, zorder=4); ax.plot([0.88, 1.12], [nb, nb], color=INK, lw=1.1, zorder=4); ax.axhline(0.95, color=MUTED, lw=0.6, ls=":", zorder=0)
            ax.set_xlim(-0.3, 1.3); ax.set_xticks([0, 1]); ax.set_xticklabels(["with selection\n(selection seeds)", "without\n(unused seeds)"]); ax.set_ylim(0, 1.0); tag(ax, f"best of {k} on {n} seeds", above=True); ax.grid(axis="x", visible=False)
    fig.supylabel("coverage of the nominal 95% t-interval (share of searches)", fontsize=7, x=0.045)
    fig.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ms=2.5, label="landscape: lower with selection"), Line2D([], [], color=BLUE, marker="o", ms=2.5, label="landscape: higher with selection"), Line2D([], [], color=INK, lw=1.1, label="normal data (median)"),
                        Line2D([], [], color=MUTED, lw=0.6, ls=":", label="nominal 0.95")], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.8)
    save(fig, "figS4_coverage_with_without_selection", ["pilots/out/rev6_reporting.json"])


# ------------------------------------------------------------------------------------------------ Figure 5
def fig5(C):
    S = C["summary"]; Bs = [15, 30, 60, 120, 240]; fig, axs = plt.subplots(2, 2, figsize=(W1, 3.7), sharex=True, sharey="row")
    for i, (u, lab) in enumerate((("sd", "return, top-quarter seed SDs"), ("rank", "percentile rank"))):
        for j, coll in enumerate(("RL-1", "RL-2")):
            ax = axs[i, j]; ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
            for n, col, mk in ((2, BLUE, "o"), (3, ORANGE, "s"), (5, AQUA, "^")):
                c = np.array([S[f"{coll}|{u}|n{n}|B{B}"]["cost_mean"] for B in Bs]); os_ = np.array([(S[f"{coll}|{u}|n{n}|B{B}"]["os_lo_mean"][0] + S[f"{coll}|{u}|n{n}|B{B}"]["os_hi_mean"][0]) / 2 for B in Bs])
                ax.fill_between(Bs, c[:, 1], c[:, 2], color=col, alpha=0.15, lw=0, zorder=2); ax.plot(Bs, c[:, 0], color=col, marker=mk, mec="white", mew=0.4, zorder=4, label=f"{n} seeds"); ax.plot(Bs, os_, color=col, lw=0.9, ls=(0, (4, 2)), zorder=3)
            ax.set_xscale("log"); plain_log(ax, "x", Bs); tag(ax, coll)
            if u == "sd": ax.set_ylim(-2.6, 0.6)
            else: ax.set_ylim(-0.21, 0.14)
            pass
        axs[i, 0].set_ylabel(f"n seeds minus one seed:\n{lab}")
    fig.supxlabel("budget (full training runs)", fontsize=7, x=0.56, y=0.03); h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h + [Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)))], l + ["with perfect information"], loc="upper center", ncol=4, bbox_to_anchor=(0.54, 0.965), handlelength=1.8, columnspacing=0.9)
    save(fig, "fig5_seed_cost_by_budget", ["pilots/out/rev7_seedcost.json"])


# ------------------------------------------------------------------------------------------------ Appendix figures
def figA1(A):
    fig, axs = plt.subplots(1, 3, figsize=(W1, 2.3), sharey=True); xs = [0, 1, 2]; labs = ["all", "same", "cross"]
    for ax, (coll, name) in zip(axs, (("RL-1", "RL-1"), ("RL-2", "RL-2"), ("SL", "TaskSet"))):
        P = list(A["per_landscape"][coll].values()); g = lambda a: np.array([p[a] for p in P], float)
        for x, a in zip(xs, ("icc_all", "icc_same", "icc_cross")):
            v = g(a); q = np.nanpercentile(v, [25, 50, 75]); ax.plot([x - 0.14, x - 0.14], [q[0], q[2]], color=BLUE, lw=1.0, zorder=2); ax.plot(x - 0.14, q[1], marker="o", color=BLUE, mec="white", mew=0.4, ms=4.5, zorder=3)
        for x, a in zip(xs[1:], ("np_same", "np_cross")):
            v = g(a); q = np.nanpercentile(v, [25, 50, 75]); ax.plot([x + 0.14, x + 0.14], [q[0], q[2]], color=ORANGE, lw=1.0, zorder=2); ax.plot(x + 0.14, q[1], marker="s", color="white", mec=ORANGE, mew=1.1, ms=4, zorder=3)
        ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 1.02); ax.grid(axis="x", visible=False); tag(ax, name, above=True)
    axs[0].set_ylabel("reliability of one run\n(share of variance due to the configuration)")
    fig.supxlabel("all configurations; top quarter chosen on the same seeds;\ntop quarter chosen on separate seeds (cross-fitted)", fontsize=6.5, x=0.54, y=-0.1)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, label="observed: median, quartiles"), Line2D([], [], color=ORANGE, marker="s", mfc="white", mew=1.1, ms=3.5, label="expected under constant noise")], loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.08), handlelength=1.6)
    save(fig, "figA1_reliability_top_quarter", ["pilots/out/rev5_reliability.json"])


def figA2():
    rows = list(csv.DictReader(open(os.path.join(OUTD, "reliability_curve.csv")))); fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharex=True)
    for ax, col, lab in ((axs[0], "rank", "rank correlation of one run\nwith the held-out mean"), (axs[1], "curse", "inflation, best of 16 on one run\n(gaps)")):
        for dom, c, z, s, al in (("SL", ORANGE, 2, 2.5, 0.25), ("RL", BLUE, 3, 9, 0.9)):
            for pool, mk in (("all", "o"), ("topq", "^")):
                d = [(float(r["icc"]), float(r[col])) for r in rows if r["domain"] == dom and r["pool"] == pool and r[col] not in ("", "nan")]; x, y = np.array(d).T
                ax.scatter(x, y, s=s, marker=mk, color=c, alpha=al, linewidths=0.25 if dom == "RL" else 0, edgecolors="white", zorder=z, rasterized=True)
        ax.set_xlabel("reliability of one run"); ax.set_ylabel(lab); ax.set_xlim(-0.03, 1.03)
    axs[0].set_ylim(-0.3, 1.02); axs[1].set_ylim(-0.3, 4.0)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=3.5, label="RL-1 and RL-2"), Line2D([], [], color=ORANGE, marker="o", ls="", ms=3, label="TaskSet"), Line2D([], [], color=INK, marker="o", ls="", ms=3, label="all configurations"),
                        Line2D([], [], color=INK, marker="^", ls="", ms=3, label="top quarter")], loc="upper center", ncol=4, bbox_to_anchor=(0.54, 1.04), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(w_pad=1.0); save(fig, "figA2_reliability_orders_results", ["pilots/out/reliability_curve.csv"])


def figA3(Bj):
    b = Bj["b"]["recomputed"]["B15_SH3"]; it = sorted(b["per_landscape"].items(), key=lambda kv: kv[1]); v = np.array([x[1] for x in it]); y = np.arange(len(v)); fig, ax = plt.subplots(figsize=(W1, 3.3))
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1); ax.hlines(y, 0, v, color=np.where(v < 0, ORANGE, BLUE), lw=1.0, zorder=2); ax.scatter(v, y, s=9, color=np.where(v < 0, ORANGE, BLUE), edgecolors="white", linewidths=0.3, zorder=3)
    ax.axvspan(b["lo"], b["hi"], color="#e8e8e8", lw=0, zorder=0); ax.axvline(b["mean"], color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    for i in range(4): ax.text(v[i] - 0.006, y[i], it[i][0].replace("_", " "), fontsize=5.8, ha="right", va="center")
    ax.text(0.03, 6.5, f"mean {b['mean']:+.3f}\n[{b['lo']:+.3f}, {b['hi']:+.3f}]", fontsize=6.2, va="top", ha="left")
    ax.set_yticks([]); ax.set_ylim(-1, len(v)); ax.set_xlim(-0.47, 0.14); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.set_xticks([-0.2, -0.1, 0, 0.1])
    ax.text(-0.46, len(v) - 1, "42 RL-1 landscapes, sorted;\nthe four largest losses are named", fontsize=6.2, va="top", ha="left", color=MUTED)
    ax.set_xlabel("successive halving minus one-seed random search\nat 15 runs (percentile rank of the selected configuration)")
    save(fig, "figA3_successive_halving_by_landscape", ["pilots/out/rev5_budgets.json"])


def main():
    I = json.load(open(os.path.join(OUTD, "rev7_inflation_rl12.json"))); R = json.load(open(os.path.join(OUTD, "rev6_reporting.json"))); C = json.load(open(os.path.join(OUTD, "rev7_seedcost.json")))
    fig1(I); fig2(I); figS2(I); fig3(R); figS3(R); fig4(R); figS4(R); fig5(C)
    figA1(json.load(open(os.path.join(OUTD, "rev5_reliability.json")))["A1"]); figA2(); figA3(json.load(open(os.path.join(OUTD, "rev5_budgets.json"))))
    json.dump(MANIFEST, open(os.path.join(HERE, "figures_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
