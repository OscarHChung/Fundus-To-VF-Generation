"""PAPILA external-validation scatter on a SHARED decibel axis, with a y=x reference.

`decoder/papila_md_scatter.py` scales each axis to its own data (as the published Figure 6 does),
which keeps the cloud legible but hides how far the predicted mean deviation sits from the
measured one. This script draws the same 164 eyes with ONE dB range on both axes so the offset is
visible, and emits two panels:

  papila_shared_asshipped.png   the predictions exactly as shipped (--mode grape-md).
                                MAE against the identity line is ~8.5 dB. The cloud is ROTATED
                                across y=x, not merely shifted: too pessimistic at the healthy end
                                and too optimistic at the severe end. That rotation is the
                                compression (fit slope ~1.9), and it is why no constant offset can
                                fix the figure.

  papila_shared_recalibrated.png  the same predictions after an affine shift-and-stretch fitted
                                ON PAPILA. MAE drops to ~2.9 dB and the cloud lands on y=x.
                                *** DIAGNOSTIC ONLY -- NOT AN EXTERNAL-VALIDATION RESULT. ***
                                The coefficients are fitted on the test cohort's own answers, so
                                the 2.9 dB is an in-sample best case. Pearson r and Spearman rho
                                are IDENTICAL to the as-shipped panel (an affine map cannot change
                                either), which is the point: the ranking is already right, only the
                                calibration is missing -- and it cannot be learned from GRAPE,
                                which contains no healthy eyes.

    python decoder/papila_shared_axis_figs.py

Outputs both PNGs to decoder/results/auto/. Torch-free; reads the frozen grape-md report.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
REPORT      = os.path.join(AUTO_DIR, "papila_external_md_eval_grapemd.json")
Y_LABEL     = "Measured mean deviation, Humphrey 30-2  (dB)"


def _shared_limits(*arrays):
    """Replacement for PSC.axis_limits that returns ONE range covering every array."""
    lo, hi = PSC.axis_limits(np.concatenate(arrays))
    return lambda v, margin_frac=0.05: (lo, hi)


def main():
    if not os.path.exists(REPORT):
        raise SystemExit(f"missing {REPORT} -- run "
                         f"`python decoder/papila_md_scatter.py --mode grape-md` first")
    rep = json.load(open(REPORT))
    pe  = rep["per_eye"]
    x   = np.asarray(pe["pred_md"], dtype=np.float64)
    y   = np.asarray(pe["true_md"], dtype=np.float64)
    lab = np.asarray(pe["label"])

    slope, intercept = np.polyfit(x, y, 1)
    x_recal = slope * x + intercept
    print(f"PAPILA-fitted recalibration (DIAGNOSTIC ONLY): x' = {slope:.3f}*x + {intercept:.3f}")

    panels = (
        ("papila_shared_asshipped.png", x,
         "Predicted mean deviation, GRAPE-calibrated 24-2  (dB)",
         "PAPILA — predictions as shipped (shared dB axis)"),
        ("papila_shared_recalibrated.png", x_recal,
         "Predicted mean deviation, recalibrated on PAPILA  (dB)",
         "PAPILA — affine recalibration fitted ON PAPILA (in-sample, not external)"),
    )
    orig = PSC.axis_limits
    for fname, xv, xlabel, title in panels:
        PSC.axis_limits = _shared_limits(xv, y)
        try:
            PSC.save_scatter(xv, y, lab, os.path.join(AUTO_DIR, fname),
                             xlabel=xlabel, ylabel=Y_LABEL, title=title,
                             r_ci=rep["overall"].get("r_pearson_ci"),
                             identity=True, stats_loc="lower right")
        finally:
            PSC.axis_limits = orig
        print(f"  MAE against the identity line = {np.mean(np.abs(xv - y)):.2f} dB\n")


if __name__ == "__main__":
    main()
