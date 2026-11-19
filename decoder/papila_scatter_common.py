"""Shared, torch-free plumbing for the PAPILA external-validation scatterplots.

Two figures are drawn from the same 164-eye PAPILA prediction set and must look identical apart
from what is on the x-axis:

  decoder/eval_external_papila.py  -- x = predicted per-eye MEAN SENSITIVITY on GRAPE's scale
                                      (needs torch, because it also runs the 5 folds over PAPILA)
  decoder/papila_md_scatter.py     -- x = predicted MEAN DEVIATION, the same predictions
                                      re-expressed against the 24-2 age-normative (torch-free)

Everything that does not depend on torch lives here so the two cannot drift: the diagnostic
palette, the axis-limit rule, the patient-clustered bootstrap, and the scatter itself. The
plotted x is passed in already transformed -- this module never decides what "predicted severity"
means, only how it is drawn and resampled.
"""
import re

import numpy as np
from scipy.stats import pearsonr, spearmanr

LABELS = ("healthy", "suspect", "glaucoma")
N_BOOT = 2000
SEED   = 42

# Diagnostic label colours. These categories are ORDERED (healthy < suspect < glaucoma), so the
# ramp runs cool->warm and keeps red for the worst stratum. The original traffic-light green/
# orange/red HARD-FAILED colourblind separation (green<->orange ΔE 5.7 under protanopia, below the
# 6.0 floor); this triple scores a worst adjacent ΔE of 23.0 under CVD / 27.4 at normal vision.
# Verified with the dataviz skill's validator:
#   node scripts/validate_palette.js "#3182bd,#e6a000,#c1272d" --mode light   -> ALL CHECKS PASS
# (Light surface only, by design: this is a print figure and is never rendered on a dark surface.)
PALETTE = {"healthy": "#3182bd", "suspect": "#e6a000", "glaucoma": "#c1272d"}


def papila_patient_id(eye_id):
    """'papila_RET002OD' -> 'RET002' (both eyes of a patient cluster together for bootstrap)."""
    m = re.match(r"papila_(RET\d+)", eye_id)
    assert m, f"unexpected PAPILA eye_id format: {eye_id!r}"
    return m.group(1)


def axis_limits(v, margin_frac=0.05):
    """[lo, hi] covering `v` with a `margin_frac` pad on each side, sized to v's OWN span.

    Degenerate spans (all-identical values) fall back to a +/-1 dB window so the axis stays
    finite and the single value is not drawn on the frame.
    """
    lo, hi = float(np.min(v)), float(np.max(v))
    span = hi - lo
    pad = margin_frac * span if span > 0 else 1.0
    return lo - pad, hi + pad


# ============================================================== metrics
def cluster_bootstrap(idx, patient_ids, x_plot, y, n_boot=N_BOOT, seed=SEED):
    """Patient-clustered bootstrap over a subset `idx` of eyes. Resamples unique patients (both of
    a patient's eyes move together) with replacement `n_boot` times; returns (mean, lo, hi) 95% CI
    for Pearson r, Spearman r, and the MAE of the plotted x against y."""
    idx = np.asarray(idx)
    pid_sub = patient_ids[idx]
    uniq = np.unique(pid_sub)
    by = {p: idx[pid_sub == p] for p in uniq}
    rng = np.random.default_rng(seed)

    rs, rhos, maes = [], [], []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([by[p] for p in chosen])
        xb, yb = x_plot[rows], y[rows]
        if np.std(xb) < 1e-9 or np.std(yb) < 1e-9:
            continue
        rs.append(pearsonr(xb, yb)[0])
        rhos.append(spearmanr(xb, yb).statistic)
        maes.append(float(np.mean(np.abs(xb - yb))))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(np.mean(vals)), float(lo), float(hi)

    r_mean, r_lo, r_hi = ci(rs)
    rho_mean, rho_lo, rho_hi = ci(rhos)
    mae_mean, mae_lo, mae_hi = ci(maes)
    return dict(r_pearson_boot=r_mean, r_pearson_ci=[r_lo, r_hi],
                r_spearman_boot=rho_mean, r_spearman_ci=[rho_lo, rho_hi],
                mae_calibrated_boot=mae_mean, mae_calibrated_ci=[mae_lo, mae_hi])


def subset_report(idx, patient_ids, x_plot, y, x_raw=None, n_boot=N_BOOT):
    """Point estimates + patient-clustered CIs for one subset.

    `x_plot` is the quantity actually drawn (and the one MAE/`mae_calibrated` is measured on);
    `x_raw` is the pre-calibration quantity, reported as `mae_raw` for provenance. When `x_raw`
    is None the two coincide.
    """
    idx = np.asarray(idx)
    x, yy = x_plot[idx], y[idx]
    ok = np.std(x) > 1e-9 and np.std(yy) > 1e-9
    r_p = float(pearsonr(x, yy)[0]) if ok else float("nan")
    r_s = float(spearmanr(x, yy).statistic) if ok else float("nan")
    raw = x_plot if x_raw is None else x_raw
    boot = cluster_bootstrap(idx, patient_ids, x_plot, y, n_boot=n_boot)
    return dict(n_eyes=int(len(idx)), n_patients=int(len(np.unique(patient_ids[idx]))),
                r_pearson=r_p, r_spearman=r_s,
                mae_raw=float(np.mean(np.abs(raw[idx] - yy))),
                mae_calibrated=float(np.mean(np.abs(x - yy))),
                r_pearson_ci=boot["r_pearson_ci"], r_spearman_ci=boot["r_spearman_ci"],
                mae_calibrated_ci=boot["mae_calibrated_ci"])


# ============================================================== plotting
def save_scatter(x_plot, y, labels, out_path, xlabel, ylabel, title,
                 r_ci=None, identity=False, stats_loc="upper left", fit_line=True,
                 n_unit="eyes"):
    """The PAPILA scatter: one marker per eye, coloured by diagnostic label, with the
    least-squares fit and a stats box. `x_plot` is drawn as given -- no transform is applied here.

    `identity` draws a y=x reference line, which is only meaningful when BOTH axes carry the same
    quantity (i.e. the mean-deviation figure, not the mean-sensitivity one).

    `fit_line=False` omits the least-squares line (the fit is still computed and returned). The
    calibrated Figure 6 uses this so y = x is the only reference line drawn.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_plot = np.asarray(x_plot, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    labels = np.asarray(labels)

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.set_axisbelow(True)
    ax.grid(color="#d8d8d8", lw=0.6, alpha=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors="#444444", labelsize=9.5, length=3, width=0.8)

    # Draw largest stratum FIRST so the small ones land on top -- with 87 glaucoma vs 9 healthy
    # eyes over a shared cloud, painting in label order buried the healthy points entirely.
    # The white ring around each marker is what keeps overlapping points separable.
    for lab in sorted(LABELS, key=lambda l: -(labels == l).sum()):
        m = labels == lab
        if m.any():
            ax.scatter(x_plot[m], y[m], s=30, alpha=0.85, color=PALETTE[lab],
                       edgecolors="white", linewidths=0.6, label=f"{lab}  (n={m.sum()})",
                       zorder=3)

    # Scale each axis to its OWN data and draw the fit only over the x-range: the two axes can be
    # different quantities on different ranges (mean sensitivity ~0..35 dB vs mean deviation
    # ~-30..+5 dB), and one shared [lo, hi] across both used to leave every point in one corner.
    x_lo, x_hi = axis_limits(x_plot)
    y_lo, y_hi = axis_limits(y)

    if identity:
        # Only drawn when both axes are the same quantity; still a REFERENCE, not an expectation --
        # 24-2 and 30-2 mean deviation use different test patterns and normative databases.
        lo, hi = min(x_lo, y_lo), max(x_hi, y_hi)
        # Alone on the plot it carries the reading, so draw it darker than when it sits behind a fit.
        ax.plot([lo, hi], [lo, hi], "-" if fit_line else "--",
                color="#bbbbbb" if fit_line else "#555555", lw=1.2 if fit_line else 1.5,
                zorder=1, label="identity  (y = x)")

    sl2, ic2 = np.polyfit(x_plot, y, 1)
    if fit_line:
        xs = np.array([x_lo, x_hi])
        sign = "+" if ic2 >= 0 else "−"
        ax.plot(xs, sl2 * xs + ic2, "--", color="#555555", lw=1.5, zorder=2,
                label=f"least-squares fit:  y = {sl2:.2f}x {sign} {abs(ic2):.1f}")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    r_p = pearsonr(x_plot, y)[0]
    r_s = spearmanr(x_plot, y).statistic
    ax.set_xlabel(xlabel, fontsize=10.5, color="#222222", labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10.5, color="#222222", labelpad=8)
    ax.set_title(title, fontsize=12.5, color="#111111", pad=12, loc="left")

    # Stats live in an empty corner rather than a second title line: the cloud runs lower-left ->
    # upper-right, so upper-left and lower-right are the two free corners.
    ci = f"  [95% CI {r_ci[0]:.2f}, {r_ci[1]:.2f}]" if r_ci else ""
    txt = f"Pearson r = {r_p:.3f}{ci}\nn = {len(y)} {n_unit}"
    if stats_loc == "lower right":
        ax.text(0.975, 0.025, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=9.5,
                color="#333333", linespacing=1.55,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#dddddd", lw=0.8))
    else:
        ax.text(0.025, 0.975, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
                color="#333333", linespacing=1.55,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#dddddd", lw=0.8))
    # Legend goes OUTSIDE the axes, below the x-label. In-axes placement ("lower right") sat on
    # top of the sparse severe tail and silently hid a glaucoma marker behind its frame -- with a
    # cloud this diffuse there is no in-axes corner that stays empty.
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False,
                    fontsize=9.5, handletextpad=0.5, columnspacing=1.8)
    for t in leg.get_texts():
        t.set_color("#333333")

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"saved {out_path}")
    print(f"  x-range [{x_lo:.2f}, {x_hi:.2f}] | y-range [{y_lo:.2f}, {y_hi:.2f}]")
    print(f"  Pearson r={r_p:.4f}  Spearman rho={r_s:.4f}")
    plt.close(fig)
    return dict(x_lim=[x_lo, x_hi], y_lim=[y_lo, y_hi], r_pearson=float(r_p),
                r_spearman=float(r_s), fit_slope=float(sl2), fit_intercept=float(ic2))
