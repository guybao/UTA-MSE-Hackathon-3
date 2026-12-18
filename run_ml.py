"""
run_ml.py - run the unsupervised ML framework (cafm_ml.py) on every 'Dataset *' folder and write
tables, drift-corrected stacks and figures.

Usage:
    python run_ml.py "<folder containing 'Dataset 1' ... 'Dataset 4'>" [output_folder]

Other instruments / materials: build a Series with cafm_ml.series_from_arrays(...) and call
cafm_ml.run_dataset(series) (see synth_benchmark.py for a complete example).

Needs numpy, scipy, pandas, scikit-learn, scikit-image, matplotlib, igor2.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
from matplotlib.colors import ListedColormap, BoundaryNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cafm_defects as cd
import cafm_ml as ml

COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
PLAIN_RC = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "figure.titlesize": 8,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
            "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False}
C_ENH, C_SUP = "#D55E00", "#0072B2"


def short(ds):
    return "ds" + ds.split()[-1] if ds.startswith("Dataset") else ds


def rng_str(bias, mask, polarity=None):
    out = []
    for lo, hi in cd.contiguous_ranges(bias, mask):
        s = f"{lo:+.1f}..{hi:+.1f}"
        if polarity is not None:
            sel = (np.asarray(bias) >= lo - 1e-6) & (np.asarray(bias) <= hi + 1e-6) & np.asarray(mask, bool)
            s += ":" + pd.Series(np.asarray(polarity)[sel]).mode().iloc[0]
        out.append(s)
    return "; ".join(out)


def flag_table(S, states):
    rows = []
    for name, g in S.groupby("defect", sort=False):
        g = g.sort_values("bias")
        rows.append(dict(defect=name,
                         surface_gap_window_V=rng_str(states.bias, states.in_gap_window),
                         mid_gap_state_V=rng_str(g.bias, g.mid_gap_state, g.polarity),
                         mid_gap_enhanced_V=rng_str(g.bias, g.mid_gap_state & (g.polarity == "enhanced")),
                         mid_gap_suppressed_V=rng_str(g.bias, g.mid_gap_state & (g.polarity == "suppressed")),
                         distinguishable_V=rng_str(g.bias, g.distinguishable, g.polarity),
                         indistinguishable_V=rng_str(g.bias, ~g.distinguishable),
                         surface_current_plateau_V=rng_str(g.bias, g.current_plateau),
                         position_unreliable_V=rng_str(g.bias, ~g.position_reliable),
                         roi_partly_outside_scan_V=rng_str(g.bias, ~g.roi_in_field),
                         single_scan_V=rng_str(g.bias, g.n_scans < 2)))
    return pd.DataFrame(rows)


def descriptor_table(R):
    return pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in R.get("descriptors", [])])


def write_tables(R, ds, out):
    p = short(ds)
    px, meta = R["px_nm"], R["meta"]
    dr = meta[[c for c in ("frame", "file", "bias", "t_s", "scan_down") if c in meta]].copy()
    m, s = R["drift"]["mean"] * px, R["drift"]["std"] * px
    g, l = R["drift"]["gp_std"] * px, R["drift"]["ls"] * px
    dr["drift_y_nm"], dr["drift_x_nm"] = m[:, 0], m[:, 1]
    dr["drift_y_sd_nm"], dr["drift_x_sd_nm"] = s[:, 0], s[:, 1]
    dr["gp_y_sd_nm"], dr["gp_x_sd_nm"] = g[:, 0], g[:, 1]
    dr["ls_chain_y_nm"], dr["ls_chain_x_nm"] = l[:, 0], l[:, 1]
    dr["method"] = R["drift"]["method"]
    dr.to_csv(os.path.join(out, f"{p}_ml_drift.csv"), index=False)
    R["defects"].to_csv(os.path.join(out, f"{p}_ml_defects.csv"), index=False)
    R["unresolved"].to_csv(os.path.join(out, f"{p}_ml_unresolved_candidates.csv"), index=False)
    if "summary" not in R:
        return None
    t = R["tracks"].copy()
    t["pos_sd_nm"] = t.pos_std_px * px
    t["y_nm"], t["x_nm"] = t.y_px * px, t.x_px * px
    t.to_csv(os.path.join(out, f"{p}_ml_tracks.csv"), index=False)
    fr = R["frames"].copy()
    for c in ("I_core", "I_bg", "dI"):
        fr[c + "_pA"] = fr.pop(c) * 1e12
    fr.to_csv(os.path.join(out, f"{p}_ml_iv_frames.csv"), index=False)
    S = R["summary"].copy()
    for c in ("I_core", "I_core_sem", "I_bg", "I_bg_sem", "dI", "dI_scan_diff", "I_bg_scan_diff", "dI_noise_per_scan", "dI_se"):
        S[c + "_pA"] = S.pop(c) * 1e12
    for c in ("dIdV_core", "dIdV_bg", "dG"):
        S[c + "_pA_per_V"] = S.pop(c) * 1e12
    S["pos_sd_nm_max"] = S.pop("pos_std_px_max") * px
    S.to_csv(os.path.join(out, f"{p}_ml_iv_summary.csv"), index=False)
    st = R["states"].copy()
    st["noise_floor_pA"] = st.attrs["noise_floor_A"] * 1e12
    st.to_csv(os.path.join(out, f"{p}_ml_conduction_states.csv"), index=False)
    ml.onset_voltages(R["summary"], R["states"].attrs["noise_floor_A"]).to_csv(os.path.join(out, f"{p}_ml_onsets.csv"), index=False)
    descriptor_table(R).to_csv(os.path.join(out, f"{p}_ml_descriptors.csv"), index=False)
    ft = flag_table(R["summary"], R["states"])
    ft.to_csv(os.path.join(out, f"{p}_ml_flags.csv"), index=False)
    return ft


def export_aligned(R, path):
    """Drift-corrected (frame-0 coordinates) current (pA, offset removed) and topography (pm, levelled) stacks."""
    d = R["drift"]["mean"]
    S = R["series"]
    cur, valid = cd.apply_shift(S.current.astype(np.float64) - R.get("offset_A", 0.0), d, border_px=1)
    # float16 keeps ~3 significant digits (0.01 pA at 10 pA, 1 pA at 10 nA) at half the file size
    out = dict(current_pA=np.where(valid, cur * 1e12, np.nan).astype(np.float16), valid=valid,
               bias_V=R["meta"].bias.values, t_s=R["meta"].t_s.values, drift_px=d, drift_sd_px=R["drift"]["std"],
               px_nm=R["px_nm"])
    if "topography" in S.channels:
        topo, _ = ml.aligned_stack(S.channels["topography"], d, level=True)
        out["topography_pm"] = (topo * 1e12).astype(np.float16)
    np.savez_compressed(path, **out)


def _shade(ax, ranges, color, alpha, step=0.1, **kw):
    for lo, hi in ranges:
        ax.axvspan(lo - step / 2, hi + step / 2, color=color, alpha=alpha, lw=0, **kw)


def dataset_figure(R, ds, path):
    px, D, meta = R["px_nm"], R["defects"], R["meta"]
    disc = R["disc"]
    L = disc["inst"].shape[0] * px
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 3, hspace=0.66, wspace=0.8)
    # (a) discovery
    ax = fig.add_subplot(gs[0, 0])
    sc = disc["score"]
    img = np.log10(np.clip(sc, 1e-3, None)) if disc["mode"].startswith("anomaly") else sc
    im = ax.imshow(img, origin="lower", cmap="magma", extent=[0, L, 0, L])
    ax.contour(disc["inst"] >= 0, [0.5], colors="w", linewidths=0.5, extent=[0, L, 0, L], linestyles="--")
    ax.contour(disc["core"], [0.5], colors="w", linewidths=0.8, extent=[0, L, 0, L])
    for _, r in D.iterrows():
        tx = r.x_nm + 0.1 * L if r.x_nm < 0.7 * L else r.x_nm - 0.25 * L
        ty = r.y_nm + 0.1 * L if r.y_nm < 0.8 * L else r.y_nm - 0.18 * L
        ax.annotate(r.defect, (r.x_nm, r.y_nm), xytext=(tx, ty), color="w", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("log10 robust d$^2$" if disc["mode"].startswith("anomaly") else "spectral norm", fontsize=7)
    ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)")
    ax.set_title("Discovered defects", loc="left")
    # (b) GP drift
    ax = fig.add_subplot(gs[0, 1])
    t = meta.t_s.values / 60
    m, s = R["drift"]["mean"] * px, R["drift"]["std"] * px
    for c, lab, col in ((1, "x", "#0072B2"), (0, "y", "#D55E00")):
        ax.fill_between(t, m[:, c] - 2 * s[:, c], m[:, c] + 2 * s[:, c], color=col, alpha=0.25, lw=0)
        ax.plot(t, m[:, c], color=col, lw=1.0)
        ax.annotate(lab, (t[-1], m[-1, c]), xytext=(3, 0), textcoords="offset points", color=col, fontsize=7, va="center")
    ax.set_xlabel("time (min)"); ax.set_ylabel("drift (nm), mean +- 2 sd")
    ax.set_title("GP drift (" + ("lattice" if "lattice" in R["drift"]["method"] else "cross-corr.") + ")", loc="left")
    ax.margins(x=0.08)
    if "summary" not in R:
        fig.savefig(path)
        return fig
    S, st = R["summary"], R["states"]
    cond = cd.contiguous_ranges(st.bias, st.conducting)
    axc = fig.add_subplot(gs[0, 2])
    axd = fig.add_subplot(gs[1, 0])
    axe = fig.add_subplot(gs[1, 1])
    for i, (name, g) in enumerate(S.groupby("defect", sort=False)):
        c = COL[i % len(COL)]
        g = g.sort_values("bias")
        axc.errorbar(g.bias, g.I_core * 1e12, yerr=2 * g.I_core_sem * 1e12, fmt="-o", color=c, ms=2, lw=0.9, elinewidth=0.6, label=name)
        axc.plot(g.bias, g.I_bg * 1e12, "--", color=c, lw=0.9)
        axd.plot(g.bias, g.dIdV_core * 1e12, "-o", color=c, ms=2, lw=0.9)
        axd.plot(g.bias, g.dIdV_bg * 1e12, "--", color=c, lw=0.9)
        ok = g.position_reliable
        axe.plot(g.bias, g.auc, "-", color=c, lw=0.7)
        axe.plot(g.bias[ok], g.auc[ok], "o", color=c, ms=2.5, mec="none")
        axe.plot(g.bias[~ok], g.auc[~ok], "o", mfc="none", mec=c, ms=2.8, mew=0.6)
        if i == 0:
            axe.plot(g.bias, g.auc_null_median, ":", color="0.4", lw=0.8)
    for ax in (axc, axd, axe):
        _shade(ax, cond, "0.85", 0.6)
        _shade(ax, cd.contiguous_ranges(st.bias, st.in_gap_window), "#E69F00", 0.12)
    for ax in (axc, axd):
        ax.set_yscale("symlog", linthresh=10)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlabel("sample bias (V)")
    h, _ = axc.get_legend_handles_labels()
    h += [Line2D([], [], color="k", lw=0.9, label="core +- 2 SEM"), Line2D([], [], color="k", lw=0.9, ls="--", label="surroundings")]
    axc.legend(handles=h, loc="upper left", fontsize=7, handlelength=1.6, borderaxespad=0.1)
    lo, hi = axc.get_ylim(); axc.set_ylim(lo, hi * 300)
    axc.set_ylabel("current (pA, offset-corrected)"); axc.set_title("I-V (learned masks)", loc="left")
    axd.set_ylabel("dI/dV (pA/V)"); axd.set_title("dI/dV", loc="left")
    axe.set_ylim(0, 1.05)
    axe.set_xlabel("sample bias (V)"); axe.set_ylabel("cross-scan AUC, core vs surroundings")
    axe.legend(handles=[Patch(color="#E69F00", alpha=0.3, label="learned gap window"),
                        Patch(color="0.85", label="learned conducting state"),
                        Line2D([], [], color="0.4", ls=":", label="null median")],
               loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=7, handlelength=1.0, borderaxespad=0.1)
    # (f) spectral classes
    ax = fig.add_subplot(gs[1, 2])
    for j, sp in enumerate(R["class_spectra"]):
        ax.plot(R["bias_sorted"], sp, color=COL[j % len(COL)], lw=0.9, label=f"class {j}")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("sample bias (V)"); ax.set_ylabel("mean contrast (noise units)")
    ax.set_title(f"Spectral classes (GMM, k={len(R['class_spectra'])})", loc="left")
    ax.legend(fontsize=7, loc="lower left", ncol=2, handlelength=1.0, borderaxespad=0.1, bbox_to_anchor=(0, 1.08))
    f0, f1 = str(meta.file.iloc[0]), str(meta.file.iloc[-1])
    fig.suptitle(f"{ds}: {f0.rsplit('.', 1)[0]}-{f1.rsplit('.', 1)[0]}, {meta.bias.iloc[0]:+.1f} to {meta.bias.iloc[-1]:+.1f} V, "
                 f"{L:.0f} nm; discovery: {disc['mode']}", x=0.01, ha="left")
    fig.savefig(path)
    return fig


def tracking_figure(R, ds, path, n_bias=5):
    """Per defect: drift-averaged topography crop, current crops at bias points spread over the sweep with the
    tracked position (+- 2 sd circle; dashed where the defect is indistinguishable), and the tracked position
    against bias."""
    px, D, S, T = R["px_nm"], R["defects"], R["summary"], R["tracks"]
    meta = R["meta"]
    cur = R["series"].current.astype(np.float64) - R["offset_A"]
    groups = cd.bias_groups(meta.bias.values)
    nd = len(D)
    fig = plt.figure(figsize=(7.2, 1.75 * nd + 0.5))
    gs = fig.add_gridspec(nd, n_bias + 2, width_ratios=[1] * (n_bias + 1) + [1.9], wspace=0.25, hspace=0.55)
    for i, (_, d) in enumerate(D.iterrows()):
        g = S[S.defect == d.defect].reset_index(drop=True)
        tr = T[T.defect == d.defect].set_index("frame")
        desc = next((r for r in R.get("descriptors", []) if r["defect"] == d.defect), None)
        h = int(np.ceil(3 * max(R["masks"][d.defect]["r_core_px"], 2)))
        ax = fig.add_subplot(gs[i, 0])
        if desc is not None and "_topography_crop" in desc:
            crop = desc["_topography_crop"] * 1e12
            v = np.nanpercentile(np.abs(crop - np.nanmedian(crop)), 98)
            ax.imshow(crop - np.nanmedian(crop), origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                      extent=[-h * px, h * px, -h * px, h * px])
            ax.set_title(f"{d.defect} height\n+-{v:.0f} pm", loc="left", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
        if i == nd - 1:
            ax.set_xlabel(f"{2 * h * px:.1f} nm", fontsize=7)
        # bias points: spread over the sweep, always including the least distinguishable one
        idx = list(np.linspace(0, len(groups) - 1, n_bias).round().astype(int))
        worst = int(np.nanargmin(g.z_auc.values)) if np.isfinite(g.z_auc).any() else idx[0]
        if worst not in idx:
            idx[int(np.argmin([abs(worst - j) for j in idx]))] = worst
        for j, q in enumerate(sorted(idx)):
            b, ks = groups[q]
            k = ks[0]
            ax = fig.add_subplot(gs[i, j + 1])
            yc, xc = tr.loc[k, "y_px"], tr.loc[k, "x_px"]
            y0, x0 = int(round(yc)), int(round(xc))
            win = np.full((2 * h + 1, 2 * h + 1), np.nan)
            ys, xs = slice(max(0, y0 - h), y0 + h + 1), slice(max(0, x0 - h), x0 + h + 1)
            sub = cur[k][ys, xs]
            win[ys.start - (y0 - h):ys.start - (y0 - h) + sub.shape[0], xs.start - (x0 - h):xs.start - (x0 - h) + sub.shape[1]] = sub
            lo_, hi_ = np.nanpercentile(win, [2, 98])
            ax.imshow(win * 1e12, origin="lower", cmap="gray", vmin=lo_ * 1e12, vmax=hi_ * 1e12,
                      extent=[-h - 0.5, h + 0.5, -h - 0.5, h + 0.5])
            row = g.iloc[q]
            ok = bool(row.distinguishable)
            r2 = 2 * tr.loc[k, "pos_std_px"]
            ax.add_patch(Circle((xc - x0, yc - y0), max(r2, 1.0), fill=False, color=C_ENH if ok else "#56B4E9",
                                lw=0.9, ls="-" if ok else "--"))
            ax.plot(xc - x0, yc - y0, "+", color=C_ENH if ok else "#56B4E9", ms=5, mew=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{b:+.1f} V\n{'z=%.0f' % row.z_auc if np.isfinite(row.z_auc) else ''}", fontsize=7)
        ax = fig.add_subplot(gs[i, -1])
        tt = T[T.defect == d.defect].sort_values("frame")
        for c, lab, col in (("y_px", "y", "#D55E00"), ("x_px", "x", "#0072B2")):
            v = (tt[c] - tt[c].iloc[0]) * px
            sd = tt.pos_std_px * px
            ax.fill_between(tt.bias, v - 2 * sd, v + 2 * sd, color=col, alpha=0.2, lw=0)
            ax.plot(tt.bias, v, ".", color=col, ms=2)
            ax.annotate(lab, (tt.bias.iloc[-1], v.iloc[-1]), xytext=(3, 0), textcoords="offset points", fontsize=7,
                        color=col, va="center")
        _shade(ax, cd.contiguous_ranges(g.bias, ~g.distinguishable), "0.8", 0.5)
        ax.set_ylabel("position (nm)")
        if i == nd - 1:
            ax.set_xlabel("sample bias (V)")
        ax.set_title("track +- 2 sd (grey: indistinguishable)", loc="left", fontsize=7)
        ax.margins(x=0.06)
    fig.suptitle(f"{ds}: defects tracked through every bias (circle = 2 sd position uncertainty; "
                 "dashed = not distinguishable)", x=0.01, ha="left", fontsize=8)
    fig.savefig(path)
    return fig


def bias_map_figure(RES, path):
    """One row per defect instance: what the framework concluded at every bias."""
    rows, labels = [], []
    grid = np.unique(np.round(np.concatenate([R["summary"].bias.values for R in RES.values() if "summary" in R]), 3))
    for ds, R in RES.items():
        if "summary" not in R:
            continue
        for name, g in R["summary"].groupby("defect", sort=False):
            g = g.groupby("bias").agg(mg=("mid_gap_state", "any"), pol=("polarity", "first"), dist=("distinguishable", "all"),
                                      rel=("position_reliable", "all"), win=("in_gap_window", "any"))
            code = np.full(len(grid), 0)
            for b, r in g.iterrows():
                j = np.where(np.isclose(grid, b))[0][0]
                if r.mg:
                    code[j] = 4 if r.pol == "enhanced" else 3
                elif r.dist:
                    code[j] = 2
                elif r.rel:
                    code[j] = 1
                else:
                    code[j] = 5
            rows.append(code)
            labels.append(f"{short(ds).upper()}:{name}")
    M = np.array(rows)
    cmap = ListedColormap(["white", "#EEEEEE", "#999999", C_SUP, C_ENH, "#000000"])
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(rows) + 1.3))
    ax.imshow(M, aspect="auto", cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 6), 6), interpolation="nearest",
              extent=[grid[0] - 0.05, grid[-1] + 0.05, len(rows) - 0.5, -0.5])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("sample bias (V)")
    for y in np.arange(0.5, len(rows) - 0.5):
        ax.axhline(y, color="w", lw=1.0)
    ax.legend(handles=[Patch(fc=C_ENH, label="mid-gap state: defect conducts more"),
                       Patch(fc=C_SUP, label="mid-gap state: defect conducts less"),
                       Patch(fc="#999999", label="distinguishable, outside gap window or not significant"),
                       Patch(fc="#EEEEEE", ec="0.7", lw=0.5, label="indistinguishable, position tracked"),
                       Patch(fc="black", label="indistinguishable, position unreliable")],
              loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=7, handlelength=1.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    return fig


def classification_figure(cls, path):
    from scipy.cluster.hierarchy import dendrogram
    tab, grid = cls["table"], cls["grid"]
    rows = cls["rows"]
    classes = sorted(tab.defect_class.unique())
    cmap = {c: COL[i % len(COL)] for i, c in enumerate(classes)}
    mk = {c: MARK[i % len(MARK)] for i, c in enumerate(classes)}
    n = len(tab)
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, n, height_ratios=[1.25, 1.25, 0.8], hspace=0.75, wspace=0.35)
    split = n // 2 if n > 3 else 1
    ax = fig.add_subplot(gs[0, :split])
    dendrogram(cls["Z"], labels=cls["labels"], ax=ax, color_threshold=0, above_threshold_color="0.3",
               leaf_font_size=7, leaf_rotation=90)
    ax.set_ylabel("Ward distance"); ax.set_title(f"Defect instances (k = {cls['k']} by silhouette)", loc="left")
    ax = fig.add_subplot(gs[0, split:])
    for _, r in tab.iterrows():
        ax.plot(r.pc1, r.pc2, mk[r.defect_class], color=cmap[r.defect_class], ms=5)
        ax.annotate(r.instance, (r.pc1, r.pc2), xytext=(5, 0), textcoords="offset points", fontsize=7, va="center")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.set_title("Embedding: topography + I-V + dI/dV + shape", loc="left")
    ax.margins(0.3)
    ax.legend(handles=[Line2D([], [], marker=mk[c], color=cmap[c], ls="", label=c) for c in classes],
              loc="lower right", fontsize=7, handletextpad=0.2)
    gs2 = gs[1, :].subgridspec(1, 3, wspace=0.45)
    titles = ("I-V contrast, asinh(dI / |I_surr|)", "dI/dV ratio, log10 core/surr.", "Height core - ring (z vs surface)")
    for p in range(3):
        ax = fig.add_subplot(gs2[p])
        for c in classes:
            sel = (tab.defect_class == c).values
            if p < 2:
                key = "_contrast" if p == 0 else "_dlogG"
                Y = np.array([np.interp(grid, r["_bias"], r[key], left=np.nan, right=np.nan) for r, s in zip(rows, sel) if s])
                for y in Y:
                    ax.plot(grid, y, color=cmap[c], lw=0.5, alpha=0.4)
                ax.plot(grid, np.nanmean(Y, 0), color=cmap[c], lw=1.4, label=f"{c} (n={len(Y)})")
                ax.axhline(0, color="0.6", lw=0.5)
                ax.set_xlabel("sample bias (V)")
            else:
                for _, r in tab[sel].iterrows():
                    ax.plot(r.topography_z, r.lattice_z if np.isfinite(r.lattice_z) else 0, mk[c], color=cmap[c], ms=5)
                ax.axvline(0, color="0.6", lw=0.5); ax.axhline(0, color="0.6", lw=0.5)
                for v in (-3, 3):
                    ax.axvline(v, color="0.6", lw=0.5, ls=":")
                ax.set_xlabel("height contrast z"); ax.set_ylabel("lattice-channel contrast z")
            ax.set_title(titles[p], loc="left", fontsize=7)
        if p == 0:
            ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.12), ncol=len(classes), handlelength=1.2)
    for j, r in enumerate(rows):
        ax = fig.add_subplot(gs[2, j])
        if "_topography_crop" in r:
            crop = r["_topography_crop"] * 1e12
            crop = crop - np.nanmedian(crop)
            v = max(np.nanpercentile(np.abs(crop), 98), 1e-3)
            ax.imshow(crop, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_title(f"{cls['labels'][j]}\n+-{v:.0f} pm", fontsize=7, color=cmap[tab.defect_class.iloc[j]])
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.005, "Bottom: drift-averaged, levelled height around each defect (+-3 core radii).", fontsize=7)
    fig.savefig(path)
    return fig


def main(root, out, export_stacks=True):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update(PLAIN_RC)
    mcfg = ml.MLConfig()
    RES = {}
    for ds in sorted(d for d in os.listdir(root) if d.startswith("Dataset") and os.path.isdir(os.path.join(root, d))):
        print(ds)
        R = ml.run_dataset(os.path.join(root, ds), mcfg)
        RES[ds] = R
        write_tables(R, ds, out)
        if export_stacks:
            export_aligned(R, os.path.join(out, f"{short(ds)}_drift_corrected_stacks.npz"))
        plt.close(dataset_figure(R, ds, os.path.join(out, f"fig_ml_{short(ds)}.png")))
        if "summary" in R:
            plt.close(tracking_figure(R, ds, os.path.join(out, f"fig_ml_{short(ds)}_tracking.png")))
    cls = ml.classify_defects(RES)
    if len(cls["table"]):
        cls["table"].to_csv(os.path.join(out, "ml_defect_classification.csv"), index=False)
        pd.DataFrame([dict(block=k, between_class_variance_fraction=v) for k, v in cls["block_separation"].items()]
                     ).to_csv(os.path.join(out, "ml_classification_blocks.csv"), index=False)
        plt.close(classification_figure(cls, os.path.join(out, "fig_ml_classification.png")))
    plt.close(bias_map_figure(RES, os.path.join(out, "fig_ml_bias_map.png")))
    # the same area measured twice (identical scan size and stage offset): physical defects and consensus
    names = list(RES)
    allm, allc = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m, reg = ml.match_sweeps(RES[names[i]], RES[names[j]])
            if reg is None or not len(m):
                continue
            m.insert(0, "dataset_B", names[j]); m.insert(0, "dataset_A", names[i])
            m["offset_y_nm"], m["offset_x_nm"] = reg[0] * RES[names[i]]["px_nm"], reg[1] * RES[names[i]]["px_nm"]
            m["registration_ncc"], m["registration_bias_V"] = reg[2], reg[3]
            allm.append(m)
            c = ml.sweep_consensus(RES[names[i]], RES[names[j]], m)
            c.insert(0, "dataset_B", names[j]); c.insert(0, "dataset_A", names[i])
            allc.append(c)
    if allm:
        pd.concat(allm).to_csv(os.path.join(out, "ml_sweep_matches.csv"), index=False)
        pd.concat(allc).to_csv(os.path.join(out, "ml_sweep_consensus.csv"), index=False)
    RES["_classification"] = cls
    RES["_matches"] = pd.concat(allm) if allm else pd.DataFrame()
    RES["_consensus"] = pd.concat(allc) if allc else pd.DataFrame()
    return RES


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.getcwd(), "cafm_ml_outputs"))
