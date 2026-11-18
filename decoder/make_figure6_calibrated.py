"""Figure 6, CALIBRATED edition -- the paper figure, as PNG and print-ready TIFF.

The shipped Figure 6 plots the model's PAPILA predictions on GRAPE's scale, where the whole cloud
sits ~9 dB below the identity line: the ranking transfers (Pearson r 0.765) but the decibels do
not.  This version plots the same 164 eyes after the two-parameter (shift + stretch) map that
carries them onto PAPILA's own scale has been fitted -- OUT OF SAMPLE, by leave-one-patient-out,
so no eye ever contributes to its own calibration.  The points land on the identity line.

Why leave-one-patient-out rather than the 20-patient recipe in
`decoder/papila_calibration_transfer.py`: for a figure it is deterministic (no seed, no repeats),
every one of the 164 eyes is plotted, every point is strictly out of sample, and the construction
is one clause in a legend.  The calibration-size sweep -- the evidence that ~20 patients is
enough -- stays in that script; this is the picture of the result, not the sweep.

Honest consequence, stated because a reader will check it against the manuscript: Pearson r moves
0.765 -> 0.748.  A SINGLE affine map cannot change a correlation, but leave-one-patient-out fits
82 slightly different maps (a few extreme eyes carry real leverage), so the composite is not one
affine map.  The zero-shot r 0.765 remains the correlation to quote; 0.748 is what this figure's
own points show.

Title and both axis labels are the shipped Figure 6's, with ONE word changed: the x-axis said
"GRAPE-calibrated", and after this analysis the axis is calibrated on PAPILA, not on GRAPE.
Pass --x-label to override.

    python decoder/make_figure6_calibrated.py

Outputs the manuscript-draft PNG plus the numbers behind it:
    paper/figures/Figure6_papila_external_validation_calibrated.png
    decoder/results/auto/papila_figure6_calibrated.json

The SUBMISSION TIFF is not written here. `paper/submission/3_build/make_submission_figures.py`
owns that: it sizes every figure to an exact journal column width and audits that the lettering
still clears 7 pt at printed size, which a fixed-dpi transcode cannot do. It calls `draw()` below.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papila_calibration_transfer as PCT
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
FIG_DIR     = os.path.join(REPO_ROOT, "paper", "figures")
STEM        = "Figure6_papila_external_validation_calibrated"

# Verbatim from the shipped Figure 6 (decoder/papila_md_scatter.py --mode grape-md).
TITLE   = "External validation on PAPILA — an independent cohort"
Y_LABEL = "Measured mean deviation, Humphrey 30-2  (dB)"
X_LABEL = "Predicted mean deviation, PAPILA-calibrated 24-2  (dB)"

def leave_one_patient_out(pred_md, true_md, patient_ids):
    """Calibrated prediction for every eye, from coefficients fitted WITHOUT that eye's patient.

    Both eyes of a patient are withheld together -- fellow eyes are correlated, so calibrating on
    one to predict the other would be a half-leak.  Returns (calibrated x, per-patient fits).
    """
    pred_md, true_md = np.asarray(pred_md, float), np.asarray(true_md, float)
    patient_ids = np.asarray(patient_ids)
    out = np.empty_like(pred_md)
    fits = {}
    for p in np.unique(patient_ids):
        held = patient_ids == p
        slope, intercept = PCT.affine_fit(pred_md[~held], true_md[~held])
        out[held] = slope * pred_md[held] + intercept
        fits[str(p)] = dict(slope=slope, intercept=intercept, n_fit_eyes=int((~held).sum()))
        assert not held[~held].any()
    return out, fits


def draw(x, y, labels, out_path, r_ci=None, x_label=X_LABEL, stats_loc="upper left"):
    """Draw the calibrated Figure 6 through the shared Figure 6 plotter.

    Kept separate from any file-format work so the submission builder
    (`paper/submission/3_build/make_submission_figures.py`) can intercept `Figure.savefig` and
    render its own print-spec TIFF from the same call.
    """
    # One shared dB range on both axes: after calibration x and y are the same quantity on the
    # same scale, which is the entire point, and per-axis cropping would hide it.
    orig = PSC.axis_limits
    lo, hi = PSC.axis_limits(np.concatenate([x, y]))
    PSC.axis_limits = lambda v, margin_frac=0.05: (lo, hi)
    try:
        return PSC.save_scatter(x, y, labels, out_path, xlabel=x_label, ylabel=Y_LABEL,
                                title=TITLE, r_ci=r_ci, identity=True, stats_loc=stats_loc,
                                fit_line=False)
    finally:
        PSC.axis_limits = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=PCT.DEFAULT_TAG)
    ap.add_argument("--mode", default="grape-md", choices=tuple(PCT.MODE_REPORT),
                    help="prediction axis to calibrate; grape-md is the shipped Figure 6's axis")
    ap.add_argument("--x-label", default=X_LABEL)
    ap.add_argument("--stats-loc", default="upper left", choices=("upper left", "lower right"))
    ap.add_argument("--out-dir", default=FIG_DIR)
    a = ap.parse_args()

    eyes = PCT.load_eyes(a.tag, a.mode, shift=0.0)     # an affine fit absorbs any constant offset
    y, lab, pid = eyes["true_md"], eyes["label"], eyes["patient_id"]
    x_raw = eyes["pred_md"]
    x, fits = leave_one_patient_out(x_raw, y, pid)

    os.makedirs(a.out_dir, exist_ok=True)
    # Non-default tags get tag-suffixed outputs so they can never overwrite the reported model's.
    sfx = "" if a.tag == PCT.DEFAULT_TAG else "_" + a.tag.replace("p1disc_denoise_", "")
    stem = STEM + sfx
    png_path = os.path.join(a.out_dir, stem + ".png")

    overall = PSC.subset_report(np.arange(len(y)), pid, x, y, x_raw=x_raw)
    fig = draw(x, y, lab, png_path, overall["r_pearson_ci"], a.x_label, a.stats_loc)

    by_label = {}
    for l in PSC.LABELS:
        idx = np.where(lab == l)[0]
        by_label[l] = (PSC.subset_report(idx, pid, x, y) if len(idx) > 2 else dict(n_eyes=len(idx)))

    report = dict(
        method=dict(
            figure=stem, model=a.tag, axis=a.mode, x_label=a.x_label, y_label=Y_LABEL, title=TITLE,
            calibration="two-parameter affine (shift + stretch) from predicted to measured mean "
                        "deviation, fitted leave-one-patient-out: each eye's coefficients come "
                        "from the other 81 patients, so no eye informs its own calibration",
            n_fits=len(fits),
            octopus_shift_db=0.0,
            octopus_note="not applied: an affine calibration absorbs any constant offset exactly, "
                         "so this figure is identical with or without the Octopus->HFA correction",
            r_note=f"zero-shot Pearson r is {pearsonr(x_raw, y)[0]:.4f} and is the correlation the "
                   f"manuscript quotes; the plotted points give {overall['r_pearson']:.4f} because "
                   "leave-one-patient-out fits 82 slightly different maps, so the composite is not "
                   "a single affine map",
        ),
        zero_shot=dict(r_pearson=float(pearsonr(x_raw, y)[0]),
                       r_spearman=float(spearmanr(x_raw, y).statistic),
                       mae_vs_identity=float(np.mean(np.abs(x_raw - y)))),
        calibrated=overall,
        by_label=by_label,
        figure_geometry=fig,
        deployment_recipe_see=("decoder/results/auto/papila_calibration_transfer_grapemd.json "
                               "-- the calibration-size sweep behind '~20 patients is enough'"),
        per_eye=dict(eye_id=eyes["eye_id"].tolist(), label=lab.tolist(),
                     pred_md_zero_shot=x_raw.tolist(), pred_md_calibrated=x.tolist(),
                     true_md=y.tolist()),
        per_patient_fits=fits,
    )
    out_json = os.path.join(AUTO_DIR if not sfx else a.out_dir, "papila_figure6_calibrated" + sfx + ".json")
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"saved {out_json}")

    print("\n" + "=" * 88)
    print(f"FIGURE 6 (calibrated) -- {a.tag}, axis={a.mode}, leave-one-patient-out over "
          f"{len(fits)} patients")
    print("=" * 88)
    print(f"zero-shot   r={report['zero_shot']['r_pearson']:.4f}  "
          f"rho={report['zero_shot']['r_spearman']:.4f}  "
          f"MAE vs identity={report['zero_shot']['mae_vs_identity']:.2f} dB")
    print(f"calibrated  r={overall['r_pearson']:.4f}  rho={overall['r_spearman']:.4f}  "
          f"MAE={overall['mae_calibrated']:.2f} dB "
          f"CI{np.round(overall['mae_calibrated_ci'], 2).tolist()}")
    for l in PSC.LABELS:
        b = by_label[l]
        if b.get("n_eyes", 0) > 2:
            print(f"  {l:9s} n={b['n_eyes']:3d}  r={b['r_pearson']:.3f}  "
                  f"MAE={b['mae_calibrated']:.2f} dB")
    print("=" * 88)


if __name__ == "__main__":
    main()
