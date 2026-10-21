"""Target-domain calibration transfer: how many labelled eyes does it take to deploy this model
on a new cohort?

THE PROBLEM THIS ANSWERS.  Zero-shot on PAPILA the model *ranks* eyes well (Pearson r 0.765,
Spearman rho 0.643, glaucoma-vs-rest AUC ~0.81) but it never predicts a normal field: for the 74
PAPILA eyes whose measured MD is better than -2 dB it predicts -9.08 dB.  That 9 dB is two
independent things (see docs/specs/2026-08-30-octopus-scale-and-md-calibration-plan.md §1):

    3.98 dB   GRAPE's decibels are OCTOPUS-referenced (0 dB = 4,000 asb) but were scored against
              a Humphrey normative (0 dB = 10,000 asb).  10*log10(2.5) = 3.98 dB.  A unit bug.
    5.10 dB   the model never saw a healthy eye in training.  GRAPE's healthiest record is
              MD -3.1 dB raw, and there is exactly one of it.  A data limitation.

Neither is fixable by anything this script does.  What IS fixable is the *deployment* question:
if you are taking this model to a new cohort and you can measure a handful of fields there, how
many do you need before the predicted MD is usable in decibels rather than only in rank order?

THE DESIGN.  Fit the 2-parameter affine map (shift + stretch) on a small PATIENT-DISJOINT
calibration subset of the target cohort, then score the held-out remainder.  Sweep the size of
that subset.  Repeat over many random draws to get a distribution, not a single lucky split.
Both eyes of a patient always move together, so no patient is ever on both sides of the split.

WHAT ALREADY FAILED -- recorded so nobody re-attempts it:
  * A CONSTANT SHIFT CANNOT WORK.  Shifting so normal eyes land at 0 (+9.08 dB) makes the
    advanced eyes read 13.8 dB healthier than they are -- the worst eye, truly -30.5, reads -10.4.
    The cloud is ROTATED across y=x (fit slope ~1.7-1.9), not merely offset.
  * THE PAPER'S OWN VARIANCE-MATCHED DE-SHRINK DOES NOT TRANSFER.  Fitted on GRAPE eye-level MD
    the factor is k = 1.097 -- within GRAPE the model looks well calibrated.  The compression is
    real but it is NOT a GRAPE-estimable quantity: GRAPE's true MD spans only -33 to -3 and the
    miscalibration lives at the normal end GRAPE does not contain.
  * CO-TRAINING ON PAPILA MD failed a pre-registered gate (+0.019 < 0.02) and would destroy
    PAPILA's status as an external cohort.  Dead.

THE HARD RULE.  The in-sample affine fit -- coefficients fitted on all 164 PAPILA eyes and scored
on those same eyes -- gives ~2.9 dB and must NEVER be reported as an external result.  It is
emitted here only as a floor, under the key `in_sample_affine_DIAGNOSTIC_ONLY`, and drawn on the
figure as a floor line.  The reportable number is the mean HELD-OUT MAE.  See also
`decoder/papila_shared_axis_figs.py`, which carries the same warning on its recalibrated panel.

THE OCTOPUS SHIFT (--octopus-shift).  Fix 1 of the plan applies +3.98 dB to GRAPE sensitivities
once, at build time, in `scripts/vf_test_converter.py`.  Until that lands, this script applies it
to the predictions at read time -- the model's predicted sensitivities inherit GRAPE's scale, and
PAPILA's measured Humphrey MD does not.  It only moves the ZERO-SHOT baseline; every calibrated
number here is EXACTLY invariant to it, because an affine fit absorbs any constant offset (there
is a test asserting this to machine precision).  Once Fix 1 lands, pass `--octopus-shift 0`.
Because the constant is itself uncertain (3.98 theoretical / 4.07 measured / 5.06 from GRAPE's own
published MD gap), the zero-shot baseline is reported across all three rather than the most
favourable one.

INPUTS (all frozen, torch-free -- no checkpoint, no inference):
    decoder/results/auto/papila_pred_{tag}_f{0..4}.npz    the 5 folds' 52-point PAPILA predictions
    decoder/results/auto/papila_external_md_eval[_mode].json   ages, labels, measured 30-2 MD

    python decoder/papila_calibration_transfer.py

OUTPUTS:
    decoder/results/auto/papila_calibration_transfer.json
    decoder/results/auto/papila_calibration_transfer.png
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")

DEFAULT_TAG = "p1disc_denoise"          # the paper's reported model
N_FOLDS     = 5

# Octopus 900 -> Humphrey decibel reference.  0 dB is 10,000 asb on the HFA and 4,000 asb on the
# Octopus, so the same eye reads 10*log10(10000/4000) = 3.98 dB LOWER on the Octopus.  GRAPE
# (Sci Data 2023, doi:10.1038/s41597-023-02424-4) released raw Octopus G1 `Values` and asserted
# HFA equivalence without conversion or validation; the pattern was remapped, the units never were.
OCTOPUS_TO_HFA_DB = 3.98
# 3.98 theoretical | 4.07 GRAPE-vs-UWHVF measured mean-sensitivity gap | 5.06 GRAPE's own
# published MD (-7.21, Octopus normative) vs MD recomputed against a Humphrey normative (-12.27).
SHIFT_CANDIDATES = (0.0, 3.98, 4.07, 5.06)

# Calibration-set sizes in PATIENTS (PAPILA has 82; every patient contributes both eyes).
CAL_SIZES  = (2, 3, 5, 8, 10, 15, 20, 25, 30, 35, 41)
N_REPEATS  = 400
SEED       = 20260830
K_RECOMMEND = 20                        # where the curve saturates; the deployment recipe

MODE_REPORT = {"field":    "papila_external_md_eval.json",
               "grape-md": "papila_external_md_eval_grapemd.json",
               "sens-cal": "papila_external_md_eval_senscal.json"}
MODE_CMD    = {"field":    "python decoder/papila_md_scatter.py",
               "grape-md": "python decoder/papila_md_scatter.py --mode grape-md",
               "sens-cal": "python decoder/papila_md_scatter.py --mode sens-cal"}


# ============================================================== inputs
def ensemble_mean_sensitivity(tag=DEFAULT_TAG):
    """{eye_id: mean predicted sensitivity} from the 5 frozen PAPILA fold partials.

    Same ensemble the published figure uses: average the 52-point predictions over folds, then
    take the field mean.  Read straight from the npz so this stays torch-free.
    """
    acc, n = {}, 0
    for f in range(N_FOLDS):
        p = os.path.join(AUTO_DIR, f"papila_pred_{tag}_f{f}.npz")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}\nrun:  python decoder/eval_external_papila.py "
                             f"--fold {f} --no-tta")
        d = np.load(p, allow_pickle=True)
        for e, pr in zip(d["eye_id"], d["pred"]):
            acc[str(e)] = acc.get(str(e), 0.0) + np.asarray(pr, dtype=np.float64)
        n += 1
    return {e: float((v / n).mean()) for e, v in acc.items()}


def load_eyes(tag=DEFAULT_TAG, mode="field", shift=OCTOPUS_TO_HFA_DB):
    """The 164 PAPILA eyes as flat arrays, with the Octopus->HFA shift applied to predictions.

    Predictions come from the frozen fold partials; ages, diagnostic labels and the measured 30-2
    MD come from the cached md report (which is where PAPILA's ClinicalData spreadsheets were
    already parsed).  The two sources are cross-checked: the report's `pred_mean_sensitivity` must
    equal the ensemble recomputed here, or one of them is stale.
    """
    rep_name = MODE_REPORT[mode]
    if tag != DEFAULT_TAG:                  # papila_md_scatter.py tag-suffixes its reports
        rep_name = rep_name.replace(".json", f"_{tag}.json")
    rep_path = os.path.join(AUTO_DIR, rep_name)
    if not os.path.exists(rep_path):
        raise SystemExit(f"missing {rep_path} -- run `{MODE_CMD[mode]}` first")
    pe = json.load(open(rep_path))["per_eye"]

    eye_id = [str(e) for e in pe["eye_id"]]
    ens    = ensemble_mean_sensitivity(tag)
    missing = [e for e in eye_id if e not in ens]
    assert not missing, f"no frozen prediction for {len(missing)} eyes, e.g. {missing[:3]}"
    recomputed = np.array([ens[e] for e in eye_id], dtype=np.float64)
    cached     = np.asarray(pe["pred_mean_sensitivity"], dtype=np.float64)
    assert np.allclose(recomputed, cached, atol=1e-9), (
        f"{os.path.basename(rep_path)} disagrees with papila_pred_{tag}_f*.npz "
        f"(max |diff| {np.abs(recomputed - cached).max():.3e} dB) -- one of them is stale; "
        f"re-run `{MODE_CMD[mode]}`")

    return dict(
        eye_id=np.array(eye_id),
        patient_id=np.array([PSC.papila_patient_id(e) for e in eye_id]),
        label=np.asarray(pe["label"]),
        age=np.asarray(pe["age"], dtype=np.float64),
        pred_mean_sensitivity=recomputed,      # the published Figure 6 x-axis, unrescaled
        pred_md=np.asarray(pe["pred_md"], dtype=np.float64) + float(shift),
        true_md=np.asarray(pe["true_md"], dtype=np.float64),
        shift=float(shift), mode=mode, tag=tag, report=os.path.basename(rep_path),
    )


# ============================================================== the split
def calibration_splits(patient_ids, k, n_repeats=N_REPEATS, seed=SEED):
    """Yield (cal_mask, held_mask) for `n_repeats` patient-disjoint draws of `k` patients.

    Sampling is over UNIQUE PATIENTS without replacement, so both eyes of a calibration patient
    are in the calibration set and neither is ever scored.  The two masks partition the cohort
    exactly -- that is the leakage guard, and it is asserted here rather than left to the caller.
    The rng is keyed on (seed, k) so each sweep point is reproducible on its own.
    """
    patient_ids = np.asarray(patient_ids)
    uniq = np.unique(patient_ids)
    if not 2 <= k < len(uniq):
        raise ValueError(f"k must be in [2, {len(uniq) - 1}] (got {k}); need >=2 patients to fit "
                         f"a 2-parameter map and >=1 patient left to score")
    rng = np.random.default_rng([seed, k])
    for _ in range(n_repeats):
        chosen   = rng.choice(uniq, size=k, replace=False)
        cal_mask = np.isin(patient_ids, chosen)
        held_mask = ~cal_mask
        assert not (cal_mask & held_mask).any(), "calibration and held-out sets overlap"
        assert (cal_mask | held_mask).all(), "some eye is in neither set"
        yield cal_mask, held_mask


def affine_fit(x, y):
    """OLS shift-and-stretch mapping predicted MD onto measured MD.  Two parameters, nothing else:
    anything richer would start fitting the target cohort's noise off 10-40 eyes."""
    slope, intercept = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(slope), float(intercept)


def transfer_at(eyes, k, n_repeats=N_REPEATS, seed=SEED):
    """One point of the curve: held-out MAE over `n_repeats` draws of `k` calibration patients.

    Also accumulates, per eye, the mean calibrated prediction over ONLY the repeats in which that
    eye was held out -- so the per-eye vector returned is out-of-sample for every eye and is safe
    to plot.  `n_scored` records how many repeats contributed to each eye.
    """
    pred_md, true_md = eyes["pred_md"], eyes["true_md"]
    n = len(pred_md)
    maes, slopes, intercepts = [], [], []
    acc = np.zeros(n)
    cnt = np.zeros(n, dtype=int)

    for cal, held in calibration_splits(eyes["patient_id"], k, n_repeats, seed):
        xc = pred_md[cal]
        if np.std(xc) < 1e-9:            # degenerate draw: no spread to fit a slope on
            continue
        sl, ic = affine_fit(xc, true_md[cal])
        xh = sl * pred_md[held] + ic
        maes.append(float(np.mean(np.abs(xh - true_md[held]))))
        slopes.append(sl)
        intercepts.append(ic)
        acc[held] += xh
        cnt[held] += 1

    maes = np.asarray(maes)
    lo, hi = np.percentile(maes, [2.5, 97.5])
    with np.errstate(invalid="ignore"):
        per_eye = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return dict(
        n_calibration_patients=int(k), n_calibration_eyes=int(2 * k),
        n_held_out_eyes=int(n - 2 * k), n_repeats=int(len(maes)),
        mae_heldout_mean=float(maes.mean()), mae_heldout_median=float(np.median(maes)),
        mae_heldout_range95=[float(lo), float(hi)],
        mae_heldout_sd=float(maes.std(ddof=1)),
        slope_mean=float(np.mean(slopes)), intercept_mean=float(np.mean(intercepts)),
    ), per_eye, cnt


# ============================================================== zero-shot reference
def _auc(score, positive):
    """Mann-Whitney AUC of `score` for separating `positive` from the rest (higher = more positive)."""
    positive = np.asarray(positive, dtype=bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(np.asarray(score, float))
    return float((r[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _ranking(score, y, is_glaucoma, patient_ids, n_boot, seed):
    """Pearson/Spearman against measured MD plus a patient-clustered AUC CI for one score axis.

    `score` is a severity-descending quantity (higher = healthier), so glaucoma is scored by -score.
    All three metrics are invariant to any increasing affine map of `score`, which is why they do
    not change under --octopus-shift or after calibration.
    """
    uniq = np.unique(patient_ids)
    by = {p: np.where(patient_ids == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        rows = np.concatenate([by[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        a = _auc(-score[rows], is_glaucoma[rows])
        if np.isfinite(a):
            aucs.append(a)
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return dict(r_pearson=float(pearsonr(score, y)[0]),
                r_spearman=float(spearmanr(score, y).statistic),
                auc_glaucoma_vs_rest=float(_auc(-score, is_glaucoma)),
                auc_ci=[float(lo), float(hi)])


def zero_shot_report(eyes, n_boot=2000, seed=PSC.SEED):
    """The headline transfer result: ranking metrics (shift-invariant) plus the dB error at each
    candidate Octopus constant, because the dB error -- and only the dB error -- depends on it.

    Ranking is reported on TWO axes and they are not the same number.  `published_axis` is the
    model's predicted mean sensitivity -- what Figure 6 plots, and what `--mode grape-md` is an
    increasing affine image of -- giving the manuscript's r 0.765 / rho 0.643 / AUC 0.807.  The
    top-level `r_pearson` etc. are for whichever `--mode` is being calibrated; in the default
    `field` mode that axis additionally subtracts each eye's own age-adjusted normative, which
    injects age variance and costs ~0.02 of r.  Quoting one where the other belongs is the easiest
    way to misreport this result, so both are always emitted.
    """
    x, y = eyes["pred_md"], eyes["true_md"]
    pid, lab = eyes["patient_id"], eyes["label"]
    base = x - eyes["shift"]                       # undo, so each candidate is applied to raw
    is_g = lab == "glaucoma"                       # glaucoma vs (healthy + suspect)

    mode_rank = _ranking(x, y, is_g, pid, n_boot, seed)
    pub_rank  = _ranking(eyes["pred_mean_sensitivity"], y, is_g, pid, n_boot, seed)

    return dict(
        n_eyes=int(len(x)), n_patients=int(len(np.unique(pid))),
        **mode_rank,
        published_axis=dict(
            **pub_rank,
            axis="predicted per-eye mean sensitivity (GRAPE scale) -- the published Figure 6 "
                 "x-axis; `--mode grape-md` is an increasing affine image of it, so these are "
                 "also that mode's numbers",
        ),
        auc_note="ranking metrics are invariant to any increasing affine map, so they are "
                 "identical zero-shot and after calibration, and identical at every "
                 "--octopus-shift; the AUC CI is patient-clustered (both eyes resampled together)",
        mae_by_octopus_shift={f"{c:+.2f}": float(np.mean(np.abs(base + c - y)))
                              for c in SHIFT_CANDIDATES},
        mae_at_applied_shift=float(np.mean(np.abs(x - y))),
        mean_pred_md_for_normal_eyes=float(np.mean(x[y > -2.0])),
        n_normal_eyes=int((y > -2.0).sum()),
        normal_eye_note="PAPILA eyes with measured MD better than -2 dB; the model's predicted MD "
                        "for them is the 'it only ever guesses ~-10 dB' complaint, quantified",
    )


# ============================================================== figure
def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#d8d8d8", lw=0.6, alpha=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors="#444444", labelsize=9.5, length=3, width=0.8)


def make_figure(eyes, curve, zero_shot, in_sample_mae, per_eye_show, k_show, out_path):
    """Two panels: the saturation curve, and what the cohort looks like at the recommended size.

    Panel B plots each eye from the repeats in which it was HELD OUT, so no marker owes anything
    to its own measured field.  Averaging over repeats makes that panel's own MAE optimistic
    relative to the reportable per-repeat mean, so the stats box quotes the per-repeat number and
    the panel is labelled as an illustration.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks   = np.array([c["n_calibration_patients"] for c in curve], dtype=float)
    mean = np.array([c["mae_heldout_mean"] for c in curve])
    lo   = np.array([c["mae_heldout_range95"][0] for c in curve])
    hi   = np.array([c["mae_heldout_range95"][1] for c in curve])
    zs   = zero_shot["mae_at_applied_shift"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.6, 5.4))

    # ---------------- panel A: saturation curve
    _style(axA)
    axA.axhline(zs, ls="--", lw=1.5, color="#c1272d", zorder=2,
                label=f"zero-shot, no calibration  ({zs:.2f} dB)")
    axA.axhline(in_sample_mae, ls=":", lw=1.4, color="#888888", zorder=2,
                label=f"in-sample floor, all 164 eyes  ({in_sample_mae:.2f} dB) — diagnostic only")
    axA.fill_between(ks, lo, hi, color="#3182bd", alpha=0.15, lw=0, zorder=1,
                     label="95% of random calibration draws")
    axA.plot(ks, mean, "-o", color="#1a5b8f", lw=1.8, ms=5, mec="white", mew=0.9, zorder=4,
             label="mean held-out MAE")
    axA.axvline(k_show, color="#444444", lw=0.9, alpha=0.45, zorder=1)
    j = int(np.argmin(np.abs(ks - k_show)))
    axA.annotate(f"{k_show} patients ({2 * k_show} eyes)\n{mean[j]:.2f} dB "
                 f"[{lo[j]:.2f}, {hi[j]:.2f}]",
                 xy=(k_show, mean[j]), xytext=(k_show + 3.0, mean[j] + 1.15),
                 fontsize=9.5, color="#222222",
                 arrowprops=dict(arrowstyle="-", color="#666666", lw=0.9))
    axA.set_xlabel("Calibration patients drawn from the target cohort  (both eyes each)",
                   fontsize=10.5, color="#222222", labelpad=8)
    axA.set_ylabel("Held-out per-eye mean-deviation MAE  (dB)",
                   fontsize=10.5, color="#222222", labelpad=8)
    axA.set_title("a  How much of the target cohort you have to measure",
                  fontsize=12.0, color="#111111", pad=12, loc="left")
    # The 2- and 3-patient draws have a band running past 14 dB (four eyes is not enough to fit a
    # slope on), which flattens everything else into the bottom eighth of the panel. Crop to the
    # informative range and label every band that runs off the top, rather than crop silently.
    axA.set_xlim(0, ks.max() + 2)
    settled = hi[ks >= 5]
    y_top = float(max(settled.max(), zs)) + 0.6
    axA.set_ylim(min(in_sample_mae, lo.min()) - 0.4, y_top)
    span = y_top - axA.get_ylim()[0]
    for i, (kk, h) in enumerate(k for k in zip(ks, hi) if k[1] > y_top):
        # stagger vertically: the clipped sizes sit at adjacent x, so same-height labels collide
        axA.text(kk + 0.6, y_top - (0.10 + 0.075 * i) * span, f"band to {h:.1f} ↑",
                 fontsize=8.5, color="#3182bd", ha="left", va="top")
    leg = axA.legend(loc="upper right", frameon=False, fontsize=9.0, handletextpad=0.6)
    for t in leg.get_texts():
        t.set_color("#333333")

    # ---------------- panel B: the cohort at the recommended calibration size
    _style(axB)
    x = per_eye_show
    y = eyes["true_md"]
    lab = eyes["label"]
    lim_lo, lim_hi = PSC.axis_limits(np.concatenate([x[np.isfinite(x)], y]))
    axB.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "-", color="#bbbbbb", lw=1.2, zorder=1,
             label="identity  (y = x)")
    for l in sorted(PSC.LABELS, key=lambda l: -(lab == l).sum()):
        m = (lab == l) & np.isfinite(x)
        if m.any():
            axB.scatter(x[m], y[m], s=30, alpha=0.85, color=PSC.PALETTE[l],
                        edgecolors="white", linewidths=0.6, zorder=3,
                        label=f"{l}  (n={int(m.sum())})")
    axB.set_xlim(lim_lo, lim_hi)
    axB.set_ylim(lim_lo, lim_hi)
    axB.set_xlabel("Calibrated predicted mean deviation, 24-2  (dB)",
                   fontsize=10.5, color="#222222", labelpad=8)
    axB.set_ylabel("Measured mean deviation, Humphrey 30-2  (dB)",
                   fontsize=10.5, color="#222222", labelpad=8)
    axB.set_title(f"b  After calibrating on {k_show} patients — every eye held out",
                  fontsize=12.0, color="#111111", pad=12, loc="left")
    c = curve[j]
    txt = (f"held-out MAE = {c['mae_heldout_mean']:.2f} dB\n"
           f"95% of draws  [{c['mae_heldout_range95'][0]:.2f}, {c['mae_heldout_range95'][1]:.2f}]\n"
           f"Pearson r = {zero_shot['r_pearson']:.3f}  (unchanged)\n"
           f"n = {len(y)} eyes, {zero_shot['n_patients']} patients")
    axB.text(0.025, 0.975, txt, transform=axB.transAxes, va="top", ha="left", fontsize=9.5,
             color="#333333", linespacing=1.55,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#dddddd", lw=0.8))
    leg = axB.legend(loc="lower right", frameon=False, fontsize=9.0, handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color("#333333")

    fig.text(0.5, -0.035,
             "Each eye is plotted only from the repeats in which it was NOT a calibration eye. "
             "Averaging those repeats makes panel b look slightly tighter than the reportable "
             "number, which is the per-repeat mean quoted in the box.",
             ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(w_pad=3.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"saved {out_path}")
    plt.close(fig)


# ============================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"model tag (default {DEFAULT_TAG})")
    ap.add_argument("--mode", default="field", choices=tuple(MODE_REPORT),
                    help="which predicted-MD definition to calibrate -- see papila_md_scatter.py "
                         "(default: field, the raw predicted field's MD)")
    ap.add_argument("--octopus-shift", type=float, default=OCTOPUS_TO_HFA_DB,
                    help=f"dB added to predictions for the Octopus->HFA reference (default "
                         f"{OCTOPUS_TO_HFA_DB}). Pass 0 once the shift is applied at build time. "
                         f"Affects the zero-shot baseline ONLY -- calibrated results are invariant.")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--k-show", type=int, default=K_RECOMMEND,
                    help="calibration size illustrated in panel b")
    ap.add_argument("--out-png", default=None)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    tsuf     = "" if a.tag == DEFAULT_TAG else f"_{a.tag}"
    out_png  = a.out_png  or os.path.join(AUTO_DIR, f"papila_calibration_transfer{tsuf}.png")
    out_json = a.out_json or os.path.join(AUTO_DIR, f"papila_calibration_transfer{tsuf}.json")

    eyes = load_eyes(a.tag, a.mode, a.octopus_shift)
    zs   = zero_shot_report(eyes)

    n_patients = len(np.unique(eyes["patient_id"]))
    sizes = [k for k in CAL_SIZES if 2 <= k < n_patients]
    if a.k_show not in sizes:
        sizes = sorted(set(sizes) | {a.k_show})

    curve, per_eye_by_k = [], {}
    for k in sizes:
        pt, per_eye, cnt = transfer_at(eyes, k, a.repeats, a.seed)
        assert (cnt > 0).all(), f"k={k}: some eye was never held out -- leakage"
        curve.append(pt)
        per_eye_by_k[k] = per_eye

    # The floor, for the figure only.  Fitted on all 164 eyes and scored on those same eyes.
    sl_is, ic_is = affine_fit(eyes["pred_md"], eyes["true_md"])
    in_sample_mae = float(np.mean(np.abs(sl_is * eyes["pred_md"] + ic_is - eyes["true_md"])))

    make_figure(eyes, curve, zs, in_sample_mae, per_eye_by_k[a.k_show], a.k_show, out_png)

    # The calibrated result is exactly invariant to --octopus-shift, but NOT across --mode: the
    # `field` axis subtracts an age-dependent normative, which is not an affine map of the others.
    # Report all three at the recommended size so the choice of mode is visible, not hidden.
    mode_sens = {}
    for m in MODE_REPORT:
        try:
            e_m = load_eyes(a.tag, m, a.octopus_shift)
        except SystemExit as exc:
            mode_sens[m] = str(exc)
            continue
        pt_m, _, _ = transfer_at(e_m, a.k_show, a.repeats, a.seed)
        mode_sens[m] = dict(mae_heldout_mean=pt_m["mae_heldout_mean"],
                            mae_heldout_range95=pt_m["mae_heldout_range95"],
                            zero_shot_mae=float(np.mean(np.abs(e_m["pred_md"] - e_m["true_md"]))))

    rec = next(c for c in curve if c["n_calibration_patients"] == a.k_show)
    report = dict(
        method=dict(
            model=f"{a.tag} (5 GRAPE-only fold checkpoints, ensembled by averaging 52-pt preds)",
            mode=a.mode, source_report=eyes["report"],
            prediction_source=f"results/auto/papila_pred_{a.tag}_f{{0..4}}.npz (frozen, torch-free)",
            octopus_shift_db=eyes["shift"],
            octopus_shift_rationale="0 dB is 10,000 asb on the HFA and 4,000 asb on the Octopus "
                                    "900 GRAPE used; 10*log10(2.5) = 3.98 dB. Applied to "
                                    "predictions only -- PAPILA's measured MD is already Humphrey.",
            design="affine (shift + stretch) map fitted on a patient-disjoint calibration subset "
                   "of the target cohort, scored on the held-out remainder; both eyes of a "
                   "patient always move together, so no patient is ever on both sides.",
            n_repeats=a.repeats, seed=a.seed, calibration_sizes_patients=sizes,
            invariance="every calibrated number is exactly invariant to octopus_shift_db and to "
                       "any affine re-expression of the predictions; only the zero-shot dB error "
                       "moves. Ranking metrics (r, rho, AUC) are invariant to both.",
        ),
        zero_shot=zs,
        curve=curve,
        mode_sensitivity_at_k_show=dict(
            k=a.k_show, by_mode=mode_sens,
            note="held-out MAE is exactly invariant to --octopus-shift but not to --mode, because "
                 "`field` subtracts an age-dependent normative that is not an affine function of "
                 "the other axes. Spread across modes is ~0.1 dB; reported so it is not picked.",
        ),
        recommendation=dict(
            n_calibration_patients=a.k_show, n_calibration_eyes=2 * a.k_show,
            mae_heldout_mean=rec["mae_heldout_mean"],
            mae_heldout_range95=rec["mae_heldout_range95"],
            statement=f"Transferring this model to a new cohort takes roughly {2 * a.k_show} eyes "
                      f"with measured fields to calibrate; after that, out-of-sample per-eye mean-"
                      f"deviation error is {rec['mae_heldout_mean']:.2f} dB "
                      f"(95% of draws {rec['mae_heldout_range95'][0]:.2f}-"
                      f"{rec['mae_heldout_range95'][1]:.2f}). The curve is flat beyond this point.",
        ),
        in_sample_affine_DIAGNOSTIC_ONLY=dict(
            slope=sl_is, intercept=ic_is, mae=in_sample_mae, n_eyes=int(len(eyes["true_md"])),
            warning="NOT AN EXTERNAL-VALIDATION RESULT. Coefficients fitted on all 164 PAPILA "
                    "eyes and scored on those same eyes. Reported only as the floor the held-out "
                    "curve saturates toward. Never quote this number.",
        ),
        failed_alternatives=dict(
            constant_shift="cannot work -- shifting so normal eyes land at 0 (+9.08 dB) makes the "
                           "worst eye (truly -30.5 dB) read -10.4 dB. The cloud is rotated across "
                           "y=x (fit slope ~1.7-1.9), not offset.",
            grape_fitted_deshrink="the paper's variance-matched de-shrink gives k=1.097 on GRAPE "
                                  "eye-level MD -- within GRAPE the model looks calibrated. The "
                                  "miscalibration lives at the normal end GRAPE does not contain.",
            papila_md_cotrain="failed a pre-registered gate (+0.019 < 0.02) and would destroy "
                              "PAPILA's status as an external cohort.",
        ),
        per_eye=dict(
            eye_id=eyes["eye_id"].tolist(), label=eyes["label"].tolist(),
            age=eyes["age"].tolist(), true_md=eyes["true_md"].tolist(),
            pred_md_shifted=eyes["pred_md"].tolist(),
            heldout_calibrated_pred_md={str(k): np.asarray(v).tolist()
                                        for k, v in per_eye_by_k.items()},
            heldout_note="heldout_calibrated_pred_md[k][i] averages eye i's calibrated prediction "
                         "over ONLY the repeats in which eye i was held out.",
        ),
    )
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"saved {out_json}")

    # ---------------- console summary
    print("\n" + "=" * 92)
    print(f"PAPILA TARGET-DOMAIN CALIBRATION TRANSFER ({a.tag}, mode={a.mode}, "
          f"Octopus shift {eyes['shift']:+.2f} dB)")
    print("=" * 92)
    pub = zs["published_axis"]
    print(f"zero-shot ranking, published Figure 6 axis (predicted mean sensitivity):")
    print(f"            r={pub['r_pearson']:.3f}  rho={pub['r_spearman']:.3f}  "
          f"AUC(glaucoma vs rest)={pub['auc_glaucoma_vs_rest']:.3f} "
          f"[{pub['auc_ci'][0]:.3f}, {pub['auc_ci'][1]:.3f}]")
    print(f"zero-shot ranking, the axis being calibrated (--mode {a.mode}):")
    print(f"            r={zs['r_pearson']:.3f}  rho={zs['r_spearman']:.3f}  "
          f"AUC={zs['auc_glaucoma_vs_rest']:.3f} "
          f"[{zs['auc_ci'][0]:.3f}, {zs['auc_ci'][1]:.3f}]   <- unchanged by calibration")
    print(f"            predicted MD for the {zs['n_normal_eyes']} eyes with measured MD > -2 dB: "
          f"{zs['mean_pred_md_for_normal_eyes']:.2f} dB")
    print("            zero-shot MAE by Octopus constant: " +
          "  ".join(f"{k} -> {v:.2f}" for k, v in zs["mae_by_octopus_shift"].items()))
    print(f"\n{'cal patients':>13} {'cal eyes':>9} {'held-out':>9} {'MAE':>7}   95% of draws")
    print(f"{'none (zero-shot)':>13} {0:>9} {len(eyes['true_md']):>9} "
          f"{zs['mae_at_applied_shift']:>7.2f}   --")
    for c in curve:
        star = " *" if c["n_calibration_patients"] == a.k_show else ""
        print(f"{c['n_calibration_patients']:>13} {c['n_calibration_eyes']:>9} "
              f"{c['n_held_out_eyes']:>9} {c['mae_heldout_mean']:>7.2f}   "
              f"[{c['mae_heldout_range95'][0]:.2f}, {c['mae_heldout_range95'][1]:.2f}]{star}")
    print(f"\nin-sample affine on all 164 eyes: {in_sample_mae:.2f} dB  "
          f"*** DIAGNOSTIC ONLY -- never report ***")
    print(f"held-out MAE at k={a.k_show} by --mode: " + "  ".join(
        f"{m} -> {v['mae_heldout_mean']:.2f}" for m, v in mode_sens.items()
        if isinstance(v, dict)))
    print("=" * 92)
    print(report["recommendation"]["statement"])


if __name__ == "__main__":
    main()
