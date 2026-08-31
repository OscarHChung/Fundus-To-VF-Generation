"""Tests for the PAPILA example-fields figure (decoder/make_papila_examples.py).

The load-bearing claims, in order of what would hurt most if it broke:

  (1) the severity bands are Hodapp-Parrish-Anderson stages on the eye's MEASURED 30-2 MD, with
      the cuts closed the same way at -6 and -12 dB. Silently shifting a boundary would relabel
      an eye's severity in a figure whose whole point is severity;
  (2) the exemplar choice is invariant to how predicted severity is scaled. The module picks on
      the OLS residual of measured MD on raw predicted mean sensitivity and claims that this is
      the same residual the calibrated Figure 6 fit produces. If that ever stopped holding, the
      figure's "closest to the cohort regression line" caption would be describing a different
      line from the one Figure 6 draws;
  (3) each row's printed numbers are the mean of the panel they sit under -- predicted MD is
      exactly the mean of the total-deviation panel above it, not a separately calibrated number;
  (4) nothing on the sensitivity panels is clipped by the fixed 0-34 dB colour range, which
      carries no `extend` arrow to admit clipping.

Run: python -m pytest decoder/tests/test_papila_examples.py -q   (torch-free -- numpy only)
"""
import json
import os
import sys

import numpy as np
import pytest

DECODER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO    = os.path.join(DECODER, "results", "auto")
sys.path.insert(0, DECODER)

import make_papila_examples as MPE        # noqa: E402
import normative_242 as NORM              # noqa: E402

BUILD_CMD = "python decoder/make_papila_examples.py"


@pytest.fixture(scope="module")
def table():
    """(rows, fit) for the reported model, or a skip when the frozen inputs are not present."""
    missing = [p for p in (os.path.join(AUTO, f"papila_pred_{MPE.DEFAULT_TAG}_f{f}.npz")
                           for f in range(MPE.N_FOLDS)) if not os.path.exists(p)]
    if missing or not os.path.exists(MPE.PAPILA_JSON) or not os.path.exists(NORM.CACHE_NPZ):
        pytest.skip("PAPILA fold partials / records / normative cache not present")
    return MPE.build_table(MPE.DEFAULT_TAG)


# ---------------------------------------------------------------- bands
def test_band_cuts_are_hodapp_parrish_anderson():
    # Boundaries close UPWARD into the BETTER band, matching how the manuscript writes its
    # pointwise bands ("mild >= 22 dB, moderate 15 to <22 dB"): the cut value belongs to the
    # healthier stratum, so Normal/Mild is MD >= -6 and Moderate is -12 <= MD < -6.
    assert MPE.band_of(0.0) == "Normal/Mild"
    assert MPE.band_of(-5.99) == "Normal/Mild"
    assert MPE.band_of(-6.0) == "Normal/Mild"
    assert MPE.band_of(-6.01) == "Moderate"
    assert MPE.band_of(-11.99) == "Moderate"
    assert MPE.band_of(-12.0) == "Moderate"
    assert MPE.band_of(-12.01) == "Severe"
    assert MPE.band_of(-30.0) == "Severe"


def test_bands_partition_the_line():
    """Every finite MD lands in exactly one band -- no gap, no overlap."""
    for md in np.linspace(-40.0, 10.0, 501):
        hits = [n for n, lo, hi in MPE.BANDS if lo <= md < hi]
        assert len(hits) == 1, f"MD {md} fell in {hits}"


# ---------------------------------------------------------------- selection criterion
def test_residual_ranking_is_affine_invariant():
    """The module's headline justification: OLS residuals of y on x do not move when x is
    rescaled, so picking on raw mean sensitivity picks the same eyes as picking on Figure 6's
    calibrated MD axis. Pure numpy -- this must hold before any data is involved."""
    rng = np.random.default_rng(0)
    x = rng.uniform(8.0, 28.0, size=200)
    y = -1.4 * x + 22.0 + rng.normal(0.0, 3.0, size=200)
    s0, i0 = np.polyfit(x, y, 1)
    base = y - (s0 * x + i0)
    for a, b in ((0.8329, -29.99), (1.0, -32.79), (-2.5, 7.0)):
        xa = a * x + b
        sa, ia = np.polyfit(xa, y, 1)
        assert np.allclose(base, y - (sa * xa + ia), atol=1e-9)


def test_cohort_fit_residuals_match_the_published_figure6_fit(table):
    """The same claim against the real data and the frozen Figure 6 report: the residual this
    module ranks on is the residual of the line that figure actually draws."""
    rep_path = os.path.join(AUTO, "papila_external_md_eval_grapemd.json")
    if not os.path.exists(rep_path):
        pytest.skip("run `python decoder/papila_md_scatter.py --mode grape-md` first")
    rep = json.load(open(rep_path))
    pe = rep["per_eye"]
    published = (np.asarray(pe["true_md"])
                 - (rep["figure"]["fit_slope"] * np.asarray(pe["pred_md"])
                    + rep["figure"]["fit_intercept"]))
    rows, _fit = table
    by_id = {r["eye_id"]: r["resid"] for r in rows}
    ours = np.array([by_id[e] for e in pe["eye_id"]])
    assert np.allclose(ours, published, atol=1e-9)


# ---------------------------------------------------------------- the chosen examples
def test_one_exemplar_per_band_and_each_is_its_band_argmin(table):
    rows, _fit = table
    examples = MPE.pick_examples(rows)
    assert [b for b, _ in examples] == [n for n, _, _ in MPE.BANDS]
    assert len({r["eye_id"] for _, r in examples}) == 3
    for band, r in examples:
        assert r["band"] == band, "an exemplar is filed under a band its own MD contradicts"
        best = min((q for q in rows if q["band"] == band), key=lambda q: abs(q["resid"]))
        assert r["eye_id"] == best["eye_id"]


def test_hand_pick_refuses_two_eyes_in_one_band(table):
    rows, _fit = table
    same_band = [r["eye_id"] for r in rows if r["band"] == "Severe"][:2]
    with pytest.raises(SystemExit):
        MPE.pick_examples(rows, same_band)


def test_hand_pick_accepts_bare_and_prefixed_ids(table):
    rows, _fit = table
    picked = [r["eye_id"] for _b, r in MPE.pick_examples(rows, ["RET021OS", "papila_RET055OS",
                                                               "RET045OS"])]
    assert set(picked) == {"papila_RET021OS", "papila_RET055OS", "papila_RET045OS"}


# ---------------------------------------------------------------- panel/number consistency
def test_printed_md_is_the_mean_of_the_td_panel(table):
    """Every number the figure prints must be the mean of the panel it labels -- the point of
    using the field-mode TD rather than a separately calibrated MD."""
    rows, _fit = table
    for r in rows:
        assert abs(r["pred_md"] - float(r["td52"].mean())) < 1e-9
        assert abs(r["pred_mean_sens"] - float(r["pred52"].mean())) < 1e-9


def test_td_is_prediction_minus_the_age_normative(table):
    rows, _fit = table
    coeffs = NORM.load()
    for r in rows[:20]:
        assert np.allclose(r["td52"], r["pred52"] - NORM.normal52(r["age"], coeffs), atol=1e-9)


def test_sensitivity_panels_do_not_clip(table):
    """The colourbar carries no `extend` arrow, so a value outside 0-34 dB would be silently
    painted as the endpoint. Checked over the WHOLE cohort, not just the three eyes on show, so a
    re-pick can never land on a clipped panel."""
    rows, _fit = table
    everything = np.concatenate([r["pred52"] for r in rows])
    assert MPE.SENS_VMIN <= everything.min() and everything.max() <= MPE.SENS_VMAX


def test_figure_has_no_total_deviation_panel():
    """The TD column was drafted and cut (see the module docstring): it duplicated the
    sensitivity panel's spatial pattern and printed a predicted MD next to PAPILA's measured 30-2
    MD, inviting the cross-pattern dB comparison guardrail 3 forbids. Pin it out."""
    for gone in ("TD_CMAP", "TD_VMIN", "TD_VMAX", "TD_EXTEND"):
        assert not hasattr(MPE, gone), f"{gone} is back — was the total-deviation column re-added?"


# ---------------------------------------------------------------- saved report
def test_report_matches_a_fresh_build(table):
    """The shipped JSON must still describe the figure the current code draws."""
    if not os.path.exists(MPE.OUT_JSON):
        pytest.skip(f"run `{BUILD_CMD}` first")
    rep = json.load(open(MPE.OUT_JSON))
    rows, fit = table
    examples = MPE.pick_examples(rows, rep["method"]["hand_picked"].split(",")
                                 if rep["method"]["hand_picked"] else None)
    assert [e["eye_id"] for e in rep["examples"]] == [r["eye_id"] for _b, r in examples]
    assert [e["band"] for e in rep["examples"]] == [b for b, _r in examples]
    assert np.isclose(rep["cohort_fit"]["slope"], fit["slope"])
    for saved, (_band, r) in zip(rep["examples"], examples):
        assert np.isclose(saved["measured_md_302"], r["true_md"])
        assert np.isclose(saved["predicted_md_242"], r["pred_md"])
        assert np.allclose(saved["predicted_sensitivity_52"], r["pred52"])
