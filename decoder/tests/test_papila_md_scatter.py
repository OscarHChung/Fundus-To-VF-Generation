"""Tests for the mean-deviation edition of the PAPILA external-validation figure
(decoder/papila_md_scatter.py + decoder/normative_242.py + decoder/papila_scatter_common.py).

The load-bearing claims, in order of what would hurt most if it broke:

  (1) the 24-2 age-normative is a RECOVERY, not a fit -- UWHVF's own normative is linear in age,
      so `normal = hvf - td` must come back with a near-zero residual;
  (2) MD of an eye can be taken from its mean sensitivity alone (subtract-then-average equals
      average-then-subtract) -- the whole script rests on this;
  (3) `--mode grape-md` is an AFFINE re-expression of the published figure's x-axis, so it must
      reproduce that figure's Pearson/Spearman EXACTLY. If those ever diverge, the MD figure and
      the manuscript's r are no longer the same number and one of them is wrong;
  (4) the saved per-eye block is internally consistent (pred_md == mean sensitivity - normative).

Run: python -m pytest decoder/tests/test_papila_md_scatter.py -q   (torch-free -- numpy + scipy)
"""
import json
import os
import sys

import numpy as np
import pytest

DECODER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO    = os.path.join(DECODER, "results", "auto")
sys.path.insert(0, DECODER)

import normative_242 as NORM              # noqa: E402
import papila_scatter_common as PSC       # noqa: E402

MD_REPORT      = os.path.join(AUTO, "papila_external_md_eval.json")
MD_REPORT_GMD  = os.path.join(AUTO, "papila_external_md_eval_grapemd.json")
SENS_REPORT    = os.path.join(AUTO, "papila_external_eval.json")
REQUIRED_KEYS  = {"r_pearson", "r_pearson_ci", "r_spearman", "r_spearman_ci", "mae_calibrated"}


def _load(path, how):
    if not os.path.exists(path):
        pytest.skip(f"run `{how}` first to produce {os.path.basename(path)}")
    return json.load(open(path))


# ---------------------------------------------------------------- normative
def test_normative_is_a_recovery_not_a_fit():
    """UWHVF's normative is linear in age by construction, so hvf - td must refit to ~0 residual.
    A residual that grows means the reconstruction picked up masked/blind-spot placeholders."""
    if not os.path.exists(NORM.UWHVF_JSON):
        pytest.skip("UWHVF not present (not in git)")
    a_slot, b_slot, resid = NORM._fit_from_uwhvf()
    assert resid.max() < 0.05, f"per-location residual too large: {resid.max():.4f} dB"
    assert a_slot.shape == b_slot.shape == (52,)
    # sensitivity declines with age, everywhere on the grid
    assert (a_slot < 0).all(), "age slope should be negative at every location"
    # and the normal hill sits in the physiological range
    assert 28.0 < NORM.normal_mean(60, (a_slot, b_slot)) < 36.0


def test_normative_cache_matches_fresh_fit():
    if not os.path.exists(NORM.CACHE_NPZ):
        pytest.skip("normative cache not built (run `python decoder/normative_242.py`)")
    if not os.path.exists(NORM.UWHVF_JSON):
        pytest.skip("UWHVF not present (not in git)")
    a_c, b_c = NORM.load()
    a_f, b_f, _ = NORM._fit_from_uwhvf()
    assert np.allclose(a_c, a_f) and np.allclose(b_c, b_f)


def test_md_from_mean_sensitivity_equals_pointwise_md():
    """Subtract-then-average == average-then-subtract. This is why a per-eye MD needs only the
    eye's mean sensitivity, which is what lets the figure be drawn from the cached partials."""
    a_slot, b_slot = np.linspace(-0.08, -0.03, 52), np.linspace(33.0, 37.0, 52)
    rng = np.random.default_rng(0)
    field = rng.uniform(5.0, 32.0, size=52)
    for age in (35.0, 62.5, 88.0):
        pointwise = float(np.mean(field - NORM.normal52(age, (a_slot, b_slot))))
        from_mean = float(NORM.md_from_mean_sensitivity(field.mean(), age, (a_slot, b_slot)))
        assert abs(pointwise - from_mean) < 1e-12


def test_normal_mean_declines_with_age():
    a_slot, b_slot = np.full(52, -0.05), np.full(52, 34.0)
    ages = np.array([20.0, 50.0, 80.0])
    vals = NORM.normal_mean(ages, (a_slot, b_slot))
    assert (np.diff(vals) < 0).all()


# ---------------------------------------------------------------- report schema
def test_md_report_schema():
    rep = _load(MD_REPORT, "python decoder/papila_md_scatter.py")
    assert REQUIRED_KEYS <= set(rep["overall"])
    for label in PSC.LABELS:
        assert label in rep["by_label"]
    assert rep["method"]["mode"] == "field"
    assert "mean deviation" in rep["method"]["x_axis"].lower()


def test_md_per_eye_block_is_internally_consistent():
    """pred_md must be exactly (predicted mean sensitivity - normative mean) in `field` mode --
    i.e. no rescaling sneaked into the axis the figure labels as a mean deviation."""
    rep = _load(MD_REPORT, "python decoder/papila_md_scatter.py")
    pe = rep["per_eye"]
    pred_md = np.asarray(pe["pred_md"])
    recomputed = np.asarray(pe["pred_mean_sensitivity"]) - np.asarray(pe["normative_mean"])
    assert np.allclose(pred_md, recomputed, atol=1e-9)
    # the normative each eye was scored against is its OWN age, not a cohort constant
    age = np.asarray(pe["age"])
    assert age.std() > 1.0 and np.asarray(pe["normative_mean"]).std() > 0.0
    assert len(pred_md) == rep["overall"]["n_eyes"] == 164


# ---------------------------------------------------------------- the affine-invariance guard
def test_grape_md_mode_reproduces_the_published_correlations_exactly():
    """`--mode grape-md` maps predicted mean sensitivity to MD through ONE affine map fit on
    GRAPE, so Pearson and Spearman must be bit-for-bit those of the published mean-sensitivity
    figure. This is the guarantee that the MD figure can replace Figure 6 without editing a
    single number in the manuscript -- if it ever fails, the two figures disagree."""
    md = _load(MD_REPORT_GMD, "python decoder/papila_md_scatter.py --mode grape-md")
    sens = _load(SENS_REPORT, "python decoder/eval_external_papila.py --combine --no-tta")
    # Not exactly 0: Pearson r is affine-invariant in exact arithmetic, but the two x-vectors
    # differ by a large shift (intercept ~-30 dB), so the variance sums cancel differently in
    # float64. Agreement to 1e-8 is the numerical floor, not a loosened claim -- any real
    # divergence (a different calibration, a dropped eye, a re-fit) moves r by >= 1e-3.
    TOL = 1e-8
    for k in ("r_pearson", "r_spearman"):
        assert abs(md["overall"][k] - sens["overall"][k]) < TOL, \
            f"overall.{k}: MD {md['overall'][k]!r} vs published {sens['overall'][k]!r}"
    for label in PSC.LABELS:
        if md["by_label"][label].get("n_eyes"):
            for k in ("r_pearson", "r_spearman", "r_pearson_ci", "r_spearman_ci"):
                assert np.allclose(md["by_label"][label][k], sens["by_label"][label][k], atol=TOL), \
                    f"by_label.{label}.{k} diverged"
    # the map really is affine and orientation-preserving (healthier eye -> less negative MD)
    assert md["calibration"]["slope"] > 0


def test_grape_md_x_axis_is_on_a_plausible_md_scale():
    md = _load(MD_REPORT_GMD, "python decoder/papila_md_scatter.py --mode grape-md")
    pred_md = np.asarray(md["per_eye"]["pred_md"])
    assert pred_md.max() < 5.0, "no eye should be predicted meaningfully better than normal"
    assert pred_md.min() > -35.0, "24-2 MD cannot go below the dynamic range of the test"


# ---------------------------------------------------------------- shared plumbing
def test_patient_clustering_pairs_both_eyes():
    assert PSC.papila_patient_id("papila_RET002OD") == PSC.papila_patient_id("papila_RET002OS")
    assert PSC.papila_patient_id("papila_RET002OD") != PSC.papila_patient_id("papila_RET020OD")


def test_axis_limits_pad_and_survive_a_degenerate_span():
    lo, hi = PSC.axis_limits(np.array([0.0, 10.0]), margin_frac=0.1)
    assert (lo, hi) == (-1.0, 11.0)
    lo, hi = PSC.axis_limits(np.array([4.0, 4.0]))
    assert lo < 4.0 < hi and np.isfinite([lo, hi]).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
