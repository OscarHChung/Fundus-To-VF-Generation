"""Figure 6, MEAN-DEVIATION edition: the PAPILA external-validation scatter with the x-axis in
mean deviation instead of mean sensitivity.

`decoder/eval_external_papila.py` plots the model's per-eye predicted MEAN SENSITIVITY (GRAPE's
severity convention: ~28 dB healthy, lower = worse) against PAPILA's measured Humphrey 30-2 MEAN
DEVIATION (~0 dB healthy, more negative = worse). The two axes are therefore different quantities
on different ranges, which is why that figure carries no identity line -- and why its axis label
does not match the manuscript's "predicted mean deviation versus measured 30-2 mean deviation".

This script re-expresses the SAME 164-eye predictions as mean deviation, so both axes carry the
same quantity in the same units:

    MD(eye) = mean_x [ sensitivity(x) - normal(age, x) ]
            = (per-eye mean predicted sensitivity) - (mean 24-2 normative at that eye's age)

The 24-2 age-normative comes from `decoder/normative_242.py` (recovered exactly from UWHVF as
hvf - td), and each PAPILA eye's age comes from PAPILA's own ClinicalData spreadsheets. No model
inference is involved: the per-eye 52-point predictions are read from the frozen fold partials
(decoder/results/auto/papila_pred_{tag}_f{0..4}.npz), so this is torch-free and runs in seconds.

Three x-axis definitions, because "the MD of the predicted field" is not one thing once the
prediction has been calibrated (--mode):

  field       (default) MD of the model's RAW predicted field: mean(pred52) - normal_mean(age).
              The literal reading of the manuscript's "computed the mean deviation of each
              predicted 24-2 field by the same procedure". No post-hoc rescaling anywhere.
  grape-md    The GRAPE severity calibration re-fit onto GRAPE's own MD scale: OLS from predicted
              mean sensitivity to TRUE GRAPE per-eye MD over all 631 out-of-fold GRAPE eyes, then
              applied to PAPILA. Because that map is affine in the predicted mean, Pearson and
              Spearman are IDENTICAL to the published mean-sensitivity figure (r 0.765 / rho
              0.643) -- this variant changes the axis units and nothing else. It also de-shrinks
              the compressed prediction, so its spread matches GRAPE's true MD spread.
  sens-cal    The existing mean-sensitivity calibration, then PAPILA's own age-normative
              subtracted. A hybrid; kept for completeness.

Every variant is fit ONLY on GRAPE. No PAPILA eye informs any coefficient.

Honest reading of the offsets: GRAPE-trained sensitivities are systematically below the UWHVF
normative hill, and 24-2 MD is not 30-2 MD (different test pattern, different normative
database), so points sit below the identity line by construction. The identity line is a
reference, not an expectation -- as in the manuscript, the correlation is the transferable
number, not the difference in decibels.

    python decoder/papila_md_scatter.py                     # default: --mode field
    python decoder/papila_md_scatter.py --mode grape-md     # r/rho identical to the published fig
    python decoder/papila_md_scatter.py --mode sens-cal

Outputs (suffixed by mode):
    decoder/results/auto/papila_external_md_scatter[_<mode>][_<tag>].png
    decoder/results/auto/papila_external_md_eval[_<mode>][_<tag>].json   (_<tag> only if tag != default)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normative_242 as NORM
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
CV_DIR      = os.path.join(CURRENT_DIR, "results", "cv_long")
OOF_DIR     = os.path.join(AUTO_DIR, "oof_cache_notta")
PAPILA_JSON = os.path.join(REPO_ROOT, "data", "external", "papila_records.json")
PAPILA_GLOB = os.path.join(REPO_ROOT, "data", "external", "papila", "PapilaDB-PAPILA-*")
GRAPE_XLSX  = os.path.join(REPO_ROOT, "data", "vf_tests", "grape_data.xlsx")

DEFAULT_TAG = "p1disc_denoise"          # the paper's reported model
N_FOLDS     = 5

Y_LABEL = "Measured mean deviation, Humphrey 30-2  (dB)"
TITLE   = "External validation on PAPILA — an independent cohort"
X_LABEL = {
    "field":    "Predicted mean deviation, 24-2  (dB)",
    "grape-md": "Predicted mean deviation, GRAPE-calibrated 24-2  (dB)",
    "sens-cal": "Predicted mean deviation, GRAPE-calibrated 24-2  (dB)",
}


# ============================================================== inputs
def load_papila_pred_means(tag):
    """Per-eye mean predicted sensitivity, ensembled over the 5 folds' 52-point PAPILA preds.

    Same quantity the published figure calls `pred_raw`; read from the frozen partials so this
    script never needs a checkpoint.
    """
    acc, n = {}, 0
    for f in range(N_FOLDS):
        p = os.path.join(AUTO_DIR, f"papila_pred_{tag}_f{f}.npz")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}\nrun:  python decoder/eval_external_papila.py --fold {f} --no-tta")
        d = np.load(p, allow_pickle=True)
        for e, pr in zip(d["eye_id"], d["pred"]):
            acc[str(e)] = acc.get(str(e), 0.0) + np.asarray(pr, dtype=np.float64)
        n += 1
    return {e: float((v / n).mean()) for e, v in acc.items()}


def load_papila_ages():
    """{eye_id: age} from PAPILA's own ClinicalData sheets (same _fix_df cleanup as the builder)."""
    import pandas as pd
    roots = sorted(p for p in glob.glob(PAPILA_GLOB) if os.path.isdir(p))
    if not roots:
        raise SystemExit(f"PAPILA extracted folder not found under {PAPILA_GLOB} -- "
                         f"see data/external/papila/SOURCE.md")
    root = roots[0]

    def fix(df):
        d = df.drop(["ID"], axis=0)
        d.columns = d.iloc[0, :]
        d.drop([np.nan], axis=0, inplace=True)
        d.columns.name = "ID"
        return d

    ages = {}
    for lat, fn in (("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")):
        df = fix(pd.read_excel(os.path.join(root, "ClinicalData", fn), index_col=[0]))
        for pid, row in df.iterrows():
            age = pd.to_numeric(row.get("Age"), errors="coerce")
            if pd.isna(age):
                continue
            ages[f"papila_RET{str(pid).lstrip('#').zfill(3)}{lat}"] = float(age)
    return ages


def grape_age_lookup():
    """(pid, laterality, visit) -> age, as decoder/td_report.py builds it: baseline age from the
    GRAPE Baseline sheet plus that visit's cumulative interval from the Follow-up sheet."""
    import openpyxl
    wb = openpyxl.load_workbook(GRAPE_XLSX, read_only=True)
    bs = list(wb["Baseline"].iter_rows(values_only=True)); bh = bs[0]
    iS, iL, iA = bh.index("Subject Number"), bh.index("Laterality"), bh.index("Age")
    base_age = {}
    for r in bs[1:]:
        if r[iS] is None or not isinstance(r[iA], (int, float)):
            continue
        base_age[(int(r[iS]), str(r[iL]).strip()[:2])] = float(r[iA])
    fu = list(wb["Follow-up"].iter_rows(values_only=True)); fh = fu[0]
    jS, jL, jV, jI = (fh.index("Subject Number"), fh.index("Laterality"),
                      fh.index("Visit Number"), fh.index("Interval Years"))
    cum_int = {}
    for r in fu[1:]:
        if r[jS] is None or r[jV] is None:
            continue
        cum_int[(int(r[jS]), str(r[jL]).strip()[:2], int(r[jV]))] = float(r[jI] or 0.0)
    cohort_mean = float(np.mean(list(base_age.values())))

    def age_of(pid, lat, visit):
        lat = str(lat).strip()[:2]
        return base_age.get((pid, lat), cohort_mean) + cum_int.get((pid, lat, visit), 0.0)

    return age_of


# ============================================================== calibrations
def fit_grape_md_calibration(tag, coeffs, cv_dir=CV_DIR):
    """OLS slope/intercept mapping predicted per-eye MEAN SENSITIVITY -> TRUE GRAPE per-eye MD,
    fit over all 631 GRAPE eyes' out-of-fold predictions.

    Identical in spirit to eval_external_papila.fit_grape_calibration, except the target is GRAPE's
    true MD (mean sensitivity minus that visit's age-normative) rather than its mean sensitivity.
    Fit on GRAPE only; applied unchanged to PAPILA.
    """
    age_of = grape_age_lookup()
    pred_mean, true_md = [], []
    for f in range(N_FOLDS):
        p = os.path.join(OOF_DIR, f"{tag}_f{f}.npz")
        if not os.path.exists(p):
            raise SystemExit(f"missing OOF cache {p} -- regenerate with "
                             f"`python decoder/eval_oof_cached.py --tag {tag} --no-tta`")
        d = np.load(p)
        recs = json.load(open(os.path.join(cv_dir, f"fold{f}_val.json")))
        assert len(recs) == len(d["vp"]), (f, len(recs), len(d["vp"]))
        for rec, vp, vt in zip(recs, d["vp"], d["vt"]):
            age = age_of(int(rec["PatientID"]), rec["Laterality"], int(rec["VisitNumber"]))
            nrm = NORM.normal_mean(age, coeffs)
            pred_mean.append(float(np.nanmean(vp)))
            true_md.append(float(np.nanmean(np.where(vt >= 99.0, np.nan, vt))) - nrm)
    pred_mean = np.asarray(pred_mean); true_md = np.asarray(true_md)
    slope, intercept = np.polyfit(pred_mean, true_md, 1)
    return dict(slope=float(slope), intercept=float(intercept), n_eyes=int(len(pred_mean)),
                md_corr=float(np.corrcoef(pred_mean, true_md)[0, 1]),
                grape_true_md_mean=float(true_md.mean()), grape_true_md_sd=float(true_md.std()),
                source=f"oof_cache_notta/{tag}_f{{0..4}}.npz + {os.path.basename(cv_dir)}/fold*_val.json + grape ages")


def sens_calibration(tag):
    """The published mean-sensitivity calibration, read back from the cached external report."""
    rep_path = os.path.join(AUTO_DIR, "papila_external_eval.json" if tag == DEFAULT_TAG
                            else f"papila_external_eval_{tag}.json")
    if not os.path.exists(rep_path):
        raise SystemExit(f"missing {rep_path} -- run `python decoder/eval_external_papila.py "
                         f"--combine --no-tta` first")
    return json.load(open(rep_path))["grape_calibration"]


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"model tag (default {DEFAULT_TAG})")
    ap.add_argument("--mode", default="field", choices=("field", "grape-md", "sens-cal"),
                    help="x-axis definition -- see module docstring (default: field)")
    ap.add_argument("--n-boot", type=int, default=PSC.N_BOOT)
    ap.add_argument("--identity", action="store_true",
                    help="draw a y=x reference line. Off by default: each axis is cropped to its "
                         "OWN data (as in the published figure), so x and y have different spans "
                         "and y=x is drawn at an angle that reads as a second fit line rather "
                         "than as a reference.")
    ap.add_argument("--cv-dir", default=CV_DIR,
                    help="folds dir holding fold{f}_val.json (default cv_long)")
    ap.add_argument("--out-png", default=None)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    suffix   = "" if a.mode == "field" else f"_{a.mode.replace('-', '')}"
    tsuf     = "" if a.tag == DEFAULT_TAG else f"_{a.tag}"
    out_png  = a.out_png  or os.path.join(AUTO_DIR, f"papila_external_md_scatter{suffix}{tsuf}.png")
    out_json = a.out_json or os.path.join(AUTO_DIR, f"papila_external_md_eval{suffix}{tsuf}.json")

    coeffs = NORM.load()
    records = json.load(open(PAPILA_JSON))
    ens     = load_papila_pred_means(a.tag)
    ages    = load_papila_ages()

    eye_ids = [r["eye_id"] for r in records]
    missing = [e for e in eye_ids if e not in ages]
    assert not missing, f"no PAPILA age for {len(missing)} eyes, e.g. {missing[:3]}"

    true_md     = np.array([r["md"] for r in records], dtype=np.float64)
    labels      = np.array([r["label"] for r in records])
    patient_ids = np.array([PSC.papila_patient_id(e) for e in eye_ids])
    pred_mean   = np.array([ens[e] for e in eye_ids], dtype=np.float64)
    age         = np.array([ages[e] for e in eye_ids], dtype=np.float64)
    norm_mean   = NORM.normal_mean(age, coeffs)

    calib = None
    if a.mode == "field":
        pred_md = pred_mean - norm_mean
    elif a.mode == "sens-cal":
        calib = sens_calibration(a.tag)
        pred_md = (calib["intercept"] + calib["slope"] * pred_mean) - norm_mean
    else:                                    # grape-md
        calib = fit_grape_md_calibration(a.tag, coeffs, a.cv_dir)
        pred_md = calib["intercept"] + calib["slope"] * pred_mean
        print(f"GRAPE MD calibration: slope={calib['slope']:.4f} intercept={calib['intercept']:.3f} "
              f"| md_corr={calib['md_corr']:.3f} over {calib['n_eyes']} eyes "
              f"(GRAPE true MD {calib['grape_true_md_mean']:.2f} ± {calib['grape_true_md_sd']:.2f} dB)")

    overall = PSC.subset_report(np.arange(len(eye_ids)), patient_ids, pred_md, true_md,
                                n_boot=a.n_boot)
    by_label = {}
    for lab in PSC.LABELS:
        idx = np.where(labels == lab)[0]
        by_label[lab] = (PSC.subset_report(idx, patient_ids, pred_md, true_md, n_boot=a.n_boot)
                         if len(idx) else dict(n_eyes=0))

    fig = PSC.save_scatter(pred_md, true_md, labels, out_png,
                           xlabel=X_LABEL[a.mode], ylabel=Y_LABEL, title=TITLE,
                           r_ci=overall["r_pearson_ci"], identity=a.identity)

    report = dict(
        method=dict(
            model=f"{a.tag} (5 GRAPE-only fold checkpoints, ensembled by averaging 52-pt preds)",
            x_axis=X_LABEL[a.mode], mode=a.mode, n_boot=a.n_boot,
            md_definition="MD = mean over the 52 analyzed 24-2 locations of (sensitivity - "
                          "age-adjusted normative); the normative is recovered from UWHVF as "
                          "hvf - td (decoder/normative_242.py).",
            papila_age_source="PAPILA ClinicalData/patient_data_{od,os}.xlsx, Age column",
            caveat="24-2 predicted MD and PAPILA's measured 30-2 MD use different test patterns "
                   "and normative databases, so the correlation transfers but the dB offset does "
                   "not; the identity line is a reference, not an expectation.",
        ),
        calibration=calib,
        figure=fig,
        overall=overall,
        by_label=by_label,
        per_eye=dict(eye_id=list(eye_ids), label=labels.tolist(), age=age.tolist(),
                     pred_mean_sensitivity=pred_mean.tolist(),
                     normative_mean=np.asarray(norm_mean, float).tolist(),
                     pred_md=pred_md.tolist(), true_md=true_md.tolist()),
    )
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"saved {out_json}")

    print("\n" + "=" * 92)
    print(f"PAPILA EXTERNAL VALIDATION -- predicted MEAN DEVIATION ({a.tag}, mode={a.mode})")
    print("=" * 92)
    o = overall
    print(f"OVERALL   n={o['n_eyes']} ({o['n_patients']} patients) | "
          f"Pearson r={o['r_pearson']:.3f} CI{np.round(o['r_pearson_ci'],3).tolist()} | "
          f"Spearman r={o['r_spearman']:.3f} CI{np.round(o['r_spearman_ci'],3).tolist()} | "
          f"MD MAE={o['mae_calibrated']:.2f} CI{np.round(o['mae_calibrated_ci'],2).tolist()}")
    for lab in PSC.LABELS:
        r = by_label[lab]
        if r.get("n_eyes"):
            print(f"  {lab:9s} n={r['n_eyes']:3d} | Pearson r={r['r_pearson']:.3f} "
                  f"CI{np.round(r['r_pearson_ci'],3).tolist()} | Spearman r={r['r_spearman']:.3f} | "
                  f"MD MAE={r['mae_calibrated']:.2f}")
        else:
            print(f"  {lab:9s} n=0")
    print("=" * 92)


if __name__ == "__main__":
    main()
