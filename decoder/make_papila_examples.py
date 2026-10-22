"""Example PAPILA fundus photographs and their predicted 24-2 fields, one per severity band —
the external-cohort counterpart to Figure 5 (`make_paper_figures.make_examples`).

  python decoder/make_papila_examples.py                     # the figure + its provenance JSON
  python decoder/make_papila_examples.py --list              # candidate ranking per band, no plot
  python decoder/make_papila_examples.py --eyes RET021OS,RET055OS,RET045OS   # hand-pick

Outputs (decoder/results/auto/):
  papila_examples.png    the figure
  papila_examples.json   which eyes were chosen, why, and every number printed on the figure

Torch-free: the 164-eye 52-point predictions come from the frozen fold partials
(`papila_pred_{tag}_f{0..4}.npz`, written by `eval_external_papila.py --fold N`), ensembled by
averaging the five folds exactly as the published PAPILA figures do. Ages come from PAPILA's own
ClinicalData sheets and the 24-2 age-normative from `normative_242` (recovered from UWHVF), so
this script reproduces from artefacts already in the repo.

WHY THIS FIGURE IS NOT A COPY OF FIGURE 5
-----------------------------------------
Figure 5 has three columns — fundus, MEASURED 24-2 field, predicted field. PAPILA publishes one
number per eye, its measured Humphrey 30-2 mean deviation, and no per-point field (Kovalyk et al.
2022), so the measured-field column has no external counterpart and is NOT faked. This figure
therefore has TWO columns, and claims correspondingly less: it shows what the model outputs on an
unseen cohort as measured severity worsens, and nothing about pointwise accuracy, which only
Figure 6's 164-eye correlation can speak to.

A third column carrying the same prediction as total deviation was drafted and CUT — do not
re-add it. Total deviation is the predicted field minus a smooth age-normative, so it reproduces
the sensitivity panel's spatial pattern with a near-constant subtracted and carries no
independent information. Worse, printing its per-eye mean set "predicted MD -7.8 dB" beside the
mild row's "measured MD -0.1 dB", inviting exactly the 24-2-versus-30-2 comparison that guardrail
3 forbids — a difference that is mostly the scale offset below, not model error, but that no
caption can stop a reader from making once both numbers are on the page.

Both remaining honest-framing constraints are enforced in what the figure prints:
  * No predicted-vs-measured dB error is claimed anywhere. 24-2 and 30-2 use different test
    patterns and normative databases (see DEVELOPMENT.md guardrail 3), so the row carries PAPILA's
    measured MD as the severity GRADE, never as a target the prediction is scored against.
  * Every predicted decibel on this figure is GRAPE-referenced, and GRAPE's decibels are
    OCTOPUS-referenced: GRAPE ships Octopus G1 fields and `scripts/vf_test_converter.py` remaps
    only their GEOMETRY onto the 24-2, with no dB scale conversion. Octopus 0 dB = 4000 asb vs
    Humphrey 10000 asb, i.e. 10*log10(10000/4000) = 3.98 dB, and the measured GRAPE-vs-UWHVF mean
    sensitivity gap is 4.07 dB. On top of that GRAPE holds no healthy eyes (best true MD -3.1 dB),
    so predicted MD tops out near -6.3 dB even on GRAPE's own held-out eyes. Together those two
    fully explain why a field-normal PAPILA eye still predicts about -8 dB of total deviation.
    The only absolute decibel the figure prints is each predicted field's own mean sensitivity,
    which the footer labels as Octopus-referenced so it is never read as a Humphrey value.

SEVERITY BANDS are the Hodapp-Parrish-Anderson stages already cited by the manuscript (ref 12):
graded on the eye's MEASURED 30-2 MD at -6 and -12 dB. The mild band is written "Normal/Mild"
because it also holds field-normal eyes (author's note [y] on the manuscript draft).

EXEMPLAR CHOICE is deliberate, not random, and not cherry-picked on an error the figure then
hides. Within each band the chosen eye is the one closest to the cohort's own least-squares line
of measured MD on predicted severity — i.e. the eye whose severity the model ranks most exactly
as the whole 164-eye cohort trend says it should. That residual is invariant to any affine
rescaling of predicted severity, so it is the same number whether severity is expressed as raw
mean sensitivity, as Figure 6's GRAPE-calibrated MD, or as this figure's field MD; the ranking
cannot be moved by choosing a calibration. Selecting instead on the raw |predicted - measured MD|
gap would be biased by the 24-2/30-2 offset, which crosses zero inside the severe band and would
hand every band's slot to whichever eye the offset happens to favour.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_paper_figures as MPF          # grid + orientation convention, shared with Figure 5
import normative_242 as NORM
import papila_md_scatter as PMD           # PAPILA age loader, shared with the Figure 6 variants

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
PAPILA_JSON = os.path.join(REPO_ROOT, "data", "external", "papila_records.json")

DEFAULT_TAG = "p1disc_denoise"          # the paper's reported model
N_FOLDS     = 5
OUT_PNG     = os.path.join(AUTO_DIR, "papila_examples.png")
OUT_JSON    = os.path.join(AUTO_DIR, "papila_examples.json")

# Hodapp-Parrish-Anderson stages on the eye's MEASURED 30-2 mean deviation (manuscript ref 12).
# Ordered worst-last so the figure's rows descend in severity, as Figure 5's do.
BANDS = (("Normal/Mild", -6.0, np.inf),
         ("Moderate",   -12.0,   -6.0),
         ("Severe",     -np.inf, -12.0))

# The VF column shares Figure 5's sensitivity encoding exactly — same colormap, same 0-34 dB
# limits — so a reader can hold the two figures side by side and compare colours cell for cell.
# The range is FIXED, not fitted to the three eyes on show, so any re-pick lands on the same
# colours; it is also wide enough that no PAPILA prediction clips (the cohort spans 4.8-29.6 dB),
# which is why the colourbar carries no `extend` arrow.
SENS_CMAP, SENS_VMIN, SENS_VMAX = "inferno", 0.0, 34.0


# ============================================================== inputs
def load_papila_pred_fields(tag):
    """{eye_id: 52-vector}, the 5-fold ensemble mean of the frozen PAPILA fold partials.

    Same ensemble `eval_external_papila.load_papila_partials` and `papila_md_scatter` use; kept
    here as the full 52-point field rather than collapsed to a per-eye mean.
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
    return {e: v / n for e, v in acc.items()}


def build_table(tag):
    """One row per PAPILA eye: prediction, severity grade, and the cohort-fit residual."""
    records = json.load(open(PAPILA_JSON))
    fields  = load_papila_pred_fields(tag)
    ages    = PMD.load_papila_ages()
    coeffs  = NORM.load()

    missing = [r["eye_id"] for r in records if r["eye_id"] not in ages]
    assert not missing, f"no PAPILA age for {len(missing)} eyes, e.g. {missing[:3]}"

    rows = []
    for r in records:
        e   = r["eye_id"]
        age = float(ages[e])
        pred52 = fields[e]
        td52   = pred52 - NORM.normal52(age, coeffs)
        rows.append(dict(eye_id=e, image=r["image"], lat=r["Laterality"], label=r["label"],
                         age=age, true_md=float(r["md"]),
                         pred52=pred52, td52=td52,
                         pred_mean_sens=float(pred52.mean()), pred_md=float(td52.mean())))

    # The cohort's own least-squares line, measured MD on predicted severity — the line drawn in
    # Figure 6. Fitting it on raw mean sensitivity rather than on a calibrated MD is deliberate:
    # OLS residuals are invariant under an affine change of x, so this reproduces the published
    # figure's residuals exactly (verified to 1e-14) while keeping the script free of the GRAPE
    # calibration, its spreadsheet reads, and any chance of the two drifting apart.
    x = np.array([r["pred_mean_sens"] for r in rows])
    y = np.array([r["true_md"] for r in rows])
    slope, intercept = np.polyfit(x, y, 1)
    for r, resid in zip(rows, y - (slope * x + intercept)):
        r["band"]  = band_of(r["true_md"])
        r["resid"] = float(resid)
    return rows, dict(slope=float(slope), intercept=float(intercept), n_eyes=len(rows),
                      basis="measured 30-2 MD regressed on predicted per-eye mean sensitivity; "
                            "OLS residuals are affine-invariant, so these match the residuals of "
                            "the calibrated Figure 6 fit exactly")


def band_of(true_md):
    for name, lo, hi in BANDS:
        if lo <= true_md < hi:
            return name
    raise ValueError(f"unbanded MD {true_md}")


def pick_examples(rows, eyes=None):
    """One exemplar per band: the eye with the smallest |residual| from the cohort fit.

    `eyes` overrides the choice with an explicit comma-separated list (bare PAPILA ids such as
    `RET021OS`, or full `papila_RET021OS` eye_ids), which is still assigned to bands by its own
    measured MD, so a hand-pick cannot silently relabel an eye's severity.
    """
    if eyes:
        want = {e if e.startswith("papila_") else f"papila_{e}" for e in eyes}
        by_id = {r["eye_id"]: r for r in rows}
        unknown = sorted(want - set(by_id))
        if unknown:
            raise SystemExit(f"unknown PAPILA eye_id(s): {unknown}")
        chosen = {}
        for e in sorted(want):
            r = by_id[e]
            if r["band"] in chosen:
                raise SystemExit(f"two eyes fall in the {r['band']} band: "
                                 f"{chosen[r['band']]['eye_id']} and {e}")
            chosen[r["band"]] = r
    else:
        chosen = {}
        for name, _lo, _hi in BANDS:
            sub = [r for r in rows if r["band"] == name]
            chosen[name] = min(sub, key=lambda r: abs(r["resid"]))

    out = []
    for name, _lo, _hi in BANDS:
        if name not in chosen:
            raise SystemExit(f"no exemplar for the {name} band")
        out.append((name, chosen[name]))
    return out


# ============================================================== figure
def _short(eye_id):
    """'papila_RET021OS' -> 'RET021 OS' (the id as PAPILA's own data descriptor writes it)."""
    core = eye_id.replace("papila_", "")
    return f"{core[:-2]} {core[-2:]}"


def _vf_panel(ax, vec52, eye, cmap, vmin, vmax):
    grid = np.ma.masked_invalid(MPF.vec_to_grid(vec52, eye))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("white")                      # blind spot + off-grid cells drop out, as in Figure 5
    im = ax.imshow(grid, cmap=cm, vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def make_figure(examples, out_png=OUT_PNG, humphrey_units=False):
    MPF.selftest_orientation()               # refuse to emit a mirrored panel (see Figure 4 guard)

    fig, ax = plt.subplots(3, 2, figsize=(8.8, 11.6))
    for j, t in enumerate(["Fundus photograph", "Predicted 24-2 sensitivity"]):
        ax[0, j].set_title(t, fontsize=13, fontweight="bold", pad=10)

    im_sens = None
    for i, (band, r) in enumerate(examples):
        eye = r["lat"]

        ax[i, 0].imshow(Image.open(r["image"]).convert("RGB"))
        ax[i, 0].set_xticks([]); ax[i, 0].set_yticks([])
        ax[i, 0].set_ylabel(f"{band}\nmeasured MD {r['true_md']:+.1f} dB",
                            fontsize=12, fontweight="bold", rotation=90, labelpad=12)
        # Neutral ink, NOT Figure 6's diagnostic-label colour: the exemplars can (and here do)
        # all share one label, so a coloured caption would paint the whole column one hue and
        # read as an alert rather than as a category.
        ax[i, 0].set_xlabel(f"{_short(r['eye_id'])}  ·  {r['label']}  ·  age {r['age']:.0f}",
                            fontsize=10, color="#333333", labelpad=6)

        im_sens = _vf_panel(ax[i, 1], r["pred52"], eye, SENS_CMAP, SENS_VMIN, SENS_VMAX)
        ax[i, 1].set_xlabel(f"mean {r['pred_mean_sens']:.1f} dB", fontsize=10,
                            color="#333333", labelpad=6)

    fig.suptitle("PAPILA (external cohort): fundus photograph → predicted 24-2 visual field, "
                 "by severity", fontsize=15, fontweight="bold", y=0.985)
    # The caveat is split in two on purpose: what the ROWS mean goes up here with the title, and
    # what the DECIBELS mean goes down beside the colourbar that carries them, where a reader who
    # is decoding a colour is actually looking.
    fig.text(0.5, 0.930,
             "Zero-shot - no PAPILA eye entered training. PAPILA publishes only a scalar 30-2 mean "
             "deviation per eye and no\nper-point field, so no measured field can be shown and no "
             "pointwise error is claimed. Rows are graded on that\nmeasured MD "
             "(Hodapp-Parrish-Anderson, cuts at -6 and -12 dB); each band's eye is the one closest "
             "to the cohort\nregression line of Figure 6.",
             ha="center", va="top", fontsize=10, style="italic", color="#444444", linespacing=1.6)

    # The colourbar sits under its own column rather than beside the whole figure, so the ramp is
    # bound to the panels it decodes and the fundus column is not implied to share it.
    fig.tight_layout(rect=[0.0, 0.085, 1.0, 0.880])
    p = ax[2, 1].get_position()
    cax = fig.add_axes([p.x0, 0.055, p.width, 0.013])
    cb = fig.colorbar(im_sens, cax=cax, orientation="horizontal")
    cb.set_label("Predicted sensitivity (dB)", fontsize=10, color="#333333")
    cb.ax.tick_params(labelsize=9, colors="#444444")
    cb.outline.set_visible(False)
    foot = ("Decibels are on the scale the model was trained on, which is Octopus-referenced and "
            "about 4 dB below Humphrey;\ncompare the panels with each other, not with a Humphrey "
            "value.")
    if humphrey_units:                       # `_hfa` tags are trained on GRAPE + 3.98 dB
        foot = ("Decibels are on the scale the model was trained on: GRAPE converted to Humphrey "
                "units (+3.98 dB);\nPAPILA's 30-2 test pattern still differs from the 24-2, so "
                "compare the panels with each other.")
    fig.text(0.5, 0.020, foot,
             ha="center", va="top", fontsize=9.5, style="italic", color="#555555", linespacing=1.55)

    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out_png}")
    return out_png


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"model tag (default {DEFAULT_TAG})")
    ap.add_argument("--eyes", default=None,
                    help="comma-separated PAPILA eye ids to plot instead of the automatic pick, "
                         "e.g. RET021OS,RET055OS,RET045OS (one per severity band)")
    ap.add_argument("--top", type=int, default=6, help="candidates per band shown by --list")
    ap.add_argument("--list", action="store_true",
                    help="print the per-band candidate ranking and exit without plotting")
    ap.add_argument("--out-png", default=None)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    # Non-default tags get tag-suffixed outputs so they never overwrite the reported model's.
    sfx = "" if a.tag == DEFAULT_TAG else "_" + a.tag
    a.out_png = a.out_png or OUT_PNG.replace(".png", sfx + ".png")
    a.out_json = a.out_json or OUT_JSON.replace(".json", sfx + ".json")

    rows, fit = build_table(a.tag)
    print(f"{len(rows)} PAPILA eyes | cohort fit: measured MD = "
          f"{fit['slope']:.3f} × predicted mean sensitivity {fit['intercept']:+.2f}")

    if a.list:
        for name, _lo, _hi in BANDS:
            sub = sorted((r for r in rows if r["band"] == name), key=lambda r: abs(r["resid"]))
            print(f"\n=== {name}  (n={len(sub)})  — ranked by |residual from the cohort fit| ===")
            for r in sub[:a.top]:
                print(f"  {_short(r['eye_id']):11s} {r['label']:9s} age {r['age']:3.0f} | "
                      f"measured MD {r['true_md']:7.2f} | predicted MD {r['pred_md']:7.2f} | "
                      f"mean sens {r['pred_mean_sens']:5.2f} | residual {r['resid']:+6.2f}")
        return

    examples = pick_examples(rows, a.eyes.split(",") if a.eyes else None)
    print()
    for band, r in examples:
        print(f"{band:12s} {_short(r['eye_id']):11s} {r['label']:9s} age {r['age']:3.0f} | "
              f"measured MD {r['true_md']:7.2f} | predicted MD {r['pred_md']:7.2f} | "
              f"mean sens {r['pred_mean_sens']:5.2f} | residual {r['resid']:+6.2f}")
    print()
    make_figure(examples, a.out_png, humphrey_units=a.tag.endswith("_hfa"))

    report = dict(
        method=dict(
            model=f"{a.tag} (5 GRAPE-only fold checkpoints, ensembled by averaging 52-pt preds)",
            source="decoder/results/auto/papila_pred_{tag}_f{0..4}.npz (frozen, torch-free)",
            bands="Hodapp-Parrish-Anderson stages on the eye's MEASURED Humphrey 30-2 mean "
                  "deviation, cuts at -6 and -12 dB",
            selection="per band, the eye with the smallest |residual| from the cohort's "
                      "least-squares line of measured MD on predicted severity",
            td_definition="predicted total deviation = predicted 24-2 sensitivity minus the "
                          "age-adjusted 24-2 normative recovered from UWHVF "
                          "(decoder/normative_242.py); predicted MD is its mean over 52 locations",
            caveat="PAPILA has no per-point measured field, so no predicted-vs-measured pointwise "
                   "error is computable or claimed here; its 30-2 MD grades the row's severity "
                   "only. Every predicted decibel is on GRAPE's Octopus-referenced scale (about "
                   "4 dB below Humphrey, because only the G1 geometry was remapped onto the 24-2) "
                   "and GRAPE holds no healthy eyes, so predicted total deviation carries a "
                   "systematic negative offset and must not be read as a Humphrey value.",
            hand_picked=a.eyes,
        ),
        cohort_fit=fit,
        examples=[dict(band=band, eye_id=r["eye_id"], image=os.path.relpath(r["image"], REPO_ROOT),
                       laterality=r["lat"], label=r["label"], age=r["age"],
                       measured_md_302=r["true_md"], predicted_md_242=r["pred_md"],
                       predicted_mean_sensitivity=r["pred_mean_sens"],
                       residual_from_cohort_fit=r["resid"],
                       predicted_sensitivity_52=r["pred52"].tolist(),
                       predicted_td_52=r["td52"].tolist())
                  for band, r in examples],
    )
    json.dump(report, open(a.out_json, "w"), indent=2)
    print(f"saved {a.out_json}")


if __name__ == "__main__":
    main()
