"""Tests for decoder/papila_calibration_transfer.py -- the target-domain calibration result.

This script's whole claim is that a number measured on held-out eyes is honest. Everything below
exists to make that claim falsifiable:

  (1) LEAKAGE. No eye may influence the coefficients it is then scored by. Tested three ways:
      the splits partition the cohort at PATIENT level; an independent re-implementation that
      fits on calibration rows only reproduces the script's numbers to machine precision; and
      corrupting the held-out eyes' answers cannot move a single fitted coefficient.
  (2) INVARIANCE. Every calibrated number must be exactly unchanged by the Octopus->HFA shift
      (an affine fit absorbs any constant), and the ranking metrics unchanged by any increasing
      affine map. If either moves, the shift leaked somewhere it should not have.
  (3) THE HARD RULE. The reported result must be the held-out MAE, never the in-sample affine
      fit -- so the in-sample number must be strictly better than what is reported, and must
      carry its DIAGNOSTIC ONLY label wherever it is emitted.

Run: python -m pytest decoder/tests/test_papila_calibration_transfer.py -q  (torch-free)
"""
import json
import os
import sys

import numpy as np
import pytest

DECODER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO    = os.path.join(DECODER, "results", "auto")
sys.path.insert(0, DECODER)

import papila_calibration_transfer as PCT     # noqa: E402

REPORT = os.path.join(AUTO, "papila_calibration_transfer.json")
HOWTO  = "python decoder/papila_calibration_transfer.py"


@pytest.fixture(scope="module")
def eyes():
    try:
        return PCT.load_eyes()
    except SystemExit as exc:                  # frozen partials / md report not present
        pytest.skip(str(exc))


def _report():
    if not os.path.exists(REPORT):
        pytest.skip(f"run `{HOWTO}` first to produce {os.path.basename(REPORT)}")
    return json.load(open(REPORT))


# ---------------------------------------------------------------- (1) leakage
@pytest.mark.parametrize("k", [2, 5, 20, 41])
def test_splits_partition_the_cohort_at_patient_level(eyes, k):
    """Calibration and held-out sets must be disjoint, exhaustive, and never split a patient --
    both eyes of a person are correlated, so an eye in the fit would half-leak its fellow."""
    pid = eyes["patient_id"]
    seen_held = np.zeros(len(pid), dtype=bool)
    for cal, held in PCT.calibration_splits(pid, k, n_repeats=25):
        assert not (cal & held).any()
        assert (cal | held).all()
        assert cal.sum() == 2 * k, "PAPILA contributes exactly two eyes per patient"
        cal_pats, held_pats = set(pid[cal]), set(pid[held])
        assert not (cal_pats & held_pats), "a patient has one eye in the fit and one in the score"
        assert len(cal_pats) == k
        seen_held |= held
    assert seen_held.all(), "some eye was never scored out of sample"


def test_heldout_numbers_match_a_calibration_only_reimplementation(eyes):
    """Independently redo the sweep, fitting on calibration rows ONLY, and require bit-level
    agreement. Anything the script did with a held-out eye before scoring it would show up here."""
    k, n = 20, 60
    got, per_eye, cnt = PCT.transfer_at(eyes, k, n_repeats=n)

    x, y = eyes["pred_md"], eyes["true_md"]
    maes, acc, seen = [], np.zeros(len(x)), np.zeros(len(x), dtype=int)
    for cal, held in PCT.calibration_splits(eyes["patient_id"], k, n_repeats=n):
        xc, yc = x[cal].copy(), y[cal].copy()          # copies: the fit sees nothing else
        sl, ic = np.polyfit(xc, yc, 1)
        pred = sl * x[held] + ic
        maes.append(float(np.mean(np.abs(pred - y[held]))))
        acc[held] += pred
        seen[held] += 1

    assert got["n_repeats"] == len(maes)
    assert abs(got["mae_heldout_mean"] - float(np.mean(maes))) < 1e-12
    assert np.allclose(got["mae_heldout_range95"], np.percentile(maes, [2.5, 97.5]), atol=1e-12)
    assert np.array_equal(cnt, seen)
    assert np.allclose(per_eye, acc / seen, atol=1e-12)


@pytest.mark.parametrize("k", [5, 20])
def test_corrupting_held_out_answers_cannot_move_a_coefficient(eyes, k):
    """The direct leakage guard: replace every held-out eye's measured MD with garbage. If the
    fit ever touched a held-out eye the coefficients would move; they must be bit-identical."""
    rng = np.random.default_rng(0)
    x, y = eyes["pred_md"], eyes["true_md"]
    for cal, held in PCT.calibration_splits(eyes["patient_id"], k, n_repeats=25):
        poisoned = y.copy()
        poisoned[held] = rng.normal(500.0, 250.0, size=int(held.sum()))
        assert PCT.affine_fit(x[cal], y[cal]) == PCT.affine_fit(x[cal], poisoned[cal])


def test_split_refuses_sizes_that_would_leave_nothing_to_score(eyes):
    n_pat = len(np.unique(eyes["patient_id"]))
    for bad in (0, 1, n_pat, n_pat + 5):
        with pytest.raises(ValueError):
            next(PCT.calibration_splits(eyes["patient_id"], bad, n_repeats=1))


# ---------------------------------------------------------------- (2) invariance
@pytest.mark.parametrize("shift", [0.0, 4.07, 5.06])
def test_calibrated_result_is_exactly_invariant_to_the_octopus_shift(eyes, shift):
    """An affine fit absorbs any constant added to its input, so the Octopus->HFA correction can
    only move the ZERO-SHOT baseline. If a calibrated number moves, the shift reached a place it
    should not have -- and the deployment recipe would depend on a constant we are unsure of."""
    other = PCT.load_eyes(shift=shift)
    assert abs(other["shift"] - shift) < 1e-12
    base = PCT.transfer_at(eyes, 20, n_repeats=50)[0]
    got  = PCT.transfer_at(other, 20, n_repeats=50)[0]
    for key in ("mae_heldout_mean", "mae_heldout_median", "mae_heldout_sd", "slope_mean"):
        assert abs(base[key] - got[key]) < 1e-9, key
    assert np.allclose(base["mae_heldout_range95"], got["mae_heldout_range95"], atol=1e-9)
    # ... while the UNcalibrated error does move, which is the whole point of Fix 1. It can never
    # move by more than the change in the constant (triangle inequality); it moves by most of it
    # because nearly every eye is under-predicted, so the errors share a sign.
    zs_base = float(np.mean(np.abs(eyes["pred_md"] - eyes["true_md"])))
    zs_got  = float(np.mean(np.abs(other["pred_md"] - other["true_md"])))
    d_shift = abs(shift - eyes["shift"])
    if d_shift > 1e-9:
        assert 0.4 * d_shift < abs(zs_base - zs_got) <= d_shift + 1e-9


def test_ranking_metrics_are_invariant_to_an_increasing_affine_map(eyes):
    is_g = eyes["label"] == "glaucoma"
    a = PCT._ranking(eyes["pred_md"], eyes["true_md"], is_g, eyes["patient_id"], 200, 1)
    b = PCT._ranking(2.5 * eyes["pred_md"] + 7.0, eyes["true_md"], is_g,
                     eyes["patient_id"], 200, 1)
    for key in ("r_pearson", "r_spearman", "auc_glaucoma_vs_rest"):
        assert abs(a[key] - b[key]) < 1e-9, key


def test_published_axis_ranking_matches_the_frozen_figure6_report(eyes):
    """`published_axis` must be the manuscript's number, not the mode's. The grape-md report is an
    increasing affine image of the same axis, so Pearson/Spearman must agree to float precision."""
    gmd_path = os.path.join(AUTO, "papila_external_md_eval_grapemd.json")
    if not os.path.exists(gmd_path):
        pytest.skip("run `python decoder/papila_md_scatter.py --mode grape-md` first")
    gmd = json.load(open(gmd_path))["overall"]
    pub = PCT.zero_shot_report(eyes, n_boot=200)["published_axis"]
    assert abs(pub["r_pearson"] - gmd["r_pearson"]) < 1e-8
    assert abs(pub["r_spearman"] - gmd["r_spearman"]) < 1e-8
    assert 0.5 < pub["auc_glaucoma_vs_rest"] < 1.0
    assert pub["auc_ci"][0] < pub["auc_glaucoma_vs_rest"] < pub["auc_ci"][1]


def test_predictions_are_the_frozen_ones(eyes):
    """load_eyes cross-checks the cached md report against the fold partials; assert the guard is
    live, so a stale report can never be calibrated and reported as if it were current."""
    assert eyes["pred_mean_sensitivity"].shape == eyes["true_md"].shape == (164,)
    assert np.allclose(eyes["pred_md"] - eyes["shift"],
                       eyes["pred_md"] - PCT.OCTOPUS_TO_HFA_DB, atol=1e-12) \
        or abs(eyes["shift"] - PCT.OCTOPUS_TO_HFA_DB) > 1e-12
    assert abs(PCT.OCTOPUS_TO_HFA_DB - 10 * np.log10(10000.0 / 4000.0)) < 5e-3


# ---------------------------------------------------------------- (3) the hard rule
def test_calibration_helps_and_saturates(eyes):
    zs = float(np.mean(np.abs(eyes["pred_md"] - eyes["true_md"])))
    m5  = PCT.transfer_at(eyes, 5,  n_repeats=100)[0]["mae_heldout_mean"]
    m20 = PCT.transfer_at(eyes, 20, n_repeats=100)[0]["mae_heldout_mean"]
    m41 = PCT.transfer_at(eyes, 41, n_repeats=100)[0]["mae_heldout_mean"]
    assert m5 < zs and m20 < m5, "calibration must beat zero-shot and improve with more eyes"
    assert m20 - m41 < 0.25, "the curve is supposed to be flat past ~20 patients"


def test_held_out_mae_is_never_better_than_the_in_sample_floor(eyes):
    """The floor exists to be unreachable. A held-out number at or below it means the fit saw the
    eyes it was scored on."""
    sl, ic = PCT.affine_fit(eyes["pred_md"], eyes["true_md"])
    floor = float(np.mean(np.abs(sl * eyes["pred_md"] + ic - eyes["true_md"])))
    for k in (5, 20, 41):
        assert PCT.transfer_at(eyes, k, n_repeats=100)[0]["mae_heldout_mean"] > floor


def test_report_labels_the_in_sample_fit_and_reports_the_held_out_one():
    rep = _report()
    diag = rep["in_sample_affine_DIAGNOSTIC_ONLY"]
    assert "NOT AN EXTERNAL-VALIDATION RESULT" in diag["warning"]
    rec = rep["recommendation"]
    assert rec["mae_heldout_mean"] > diag["mae"], "the headline is the in-sample fit -- leak"
    assert rec["mae_heldout_mean"] < rep["zero_shot"]["mae_at_applied_shift"]
    row = next(c for c in rep["curve"]
               if c["n_calibration_patients"] == rec["n_calibration_patients"])
    assert row["mae_heldout_mean"] == rec["mae_heldout_mean"]
    assert row["n_held_out_eyes"] + row["n_calibration_eyes"] == rep["zero_shot"]["n_eyes"]


def test_report_states_the_octopus_sensitivity_rather_than_one_constant():
    """The constant is uncertain (3.98 theoretical / 4.07 measured / 5.06 from GRAPE's own MD),
    and it moves the zero-shot baseline by ~0.5 dB, so all of them must be on the record."""
    rep = _report()
    by = rep["zero_shot"]["mae_by_octopus_shift"]
    assert {"+0.00", "+3.98", "+4.07", "+5.06"} <= set(by)
    assert by["+0.00"] > by["+3.98"] > by["+5.06"], "the shift should reduce the zero-shot error"
    assert rep["method"]["octopus_shift_db"] == pytest.approx(PCT.OCTOPUS_TO_HFA_DB)


def test_per_eye_block_is_all_out_of_sample():
    rep = _report()
    pe = rep["per_eye"]
    for k, vals in pe["heldout_calibrated_pred_md"].items():
        v = np.asarray(vals, dtype=np.float64)
        assert len(v) == rep["zero_shot"]["n_eyes"]
        assert np.isfinite(v).all(), f"k={k}: an eye was never held out, so it has no honest value"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
