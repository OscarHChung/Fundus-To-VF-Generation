"""Figure 6, GRAPE edition: the zero-shot Figure 6 scatter (predicted vs measured mean deviation)
redrawn on GRAPE's own out-of-fold eyes, plus an independent re-computation of the mean deviation
on BOTH cohorts as a double check.

What is (re)computed, torch-free, from frozen inputs only:

  GRAPE measured MD   for each of the 631 out-of-fold eye-visits, three independent routes that
                      must agree to float precision:
                        (a) OOF-cache target `vt` (HFA units)            - normative mean(age)
                        (b) fold JSON `hvf` grid, cv_long_hfa (HFA units) - normative mean(age)
                        (c) fold JSON `hvf` grid, cv_long (raw Octopus) + db_offset - normative
                      age = GRAPE Baseline age + that visit's cumulative interval
                      (papila_md_scatter.grape_age_lookup, same as td_report.py).
  GRAPE predicted MD  per-eye mean predicted sensitivity mapped onto GRAPE's MD scale by the SAME
                      OLS map Figure 6 uses (`--mode grape-md`); refit here and asserted equal to
                      the coefficients stored in the Figure 6 report.
  PAPILA measured MD  re-read from PAPILA's own ClinicalData/patient_data_{od,os}.xlsx and compared
                      eye-by-eye against data/external/papila_records.json. (PAPILA releases MD
                      only -- no per-point fields -- so it cannot be recomputed from sensitivities.)

Caveat printed with the figure: on GRAPE the affine map is fit on the very eyes that are plotted
(2 parameters over 631 eye-visits), so the least-squares line is y = 1.00x + 0 by construction and
the in-sample MAE is slightly optimistic; a leave-one-patient-out MAE is reported alongside it.
Pearson/Spearman are invariant to the affine map, so they are the honest comparison with PAPILA.

    python decoder/grape_md_scatter.py                          # default tag p1disc_denoise_hfa
    python decoder/grape_md_scatter.py --tag p1disc_denoise --cv-dir decoder/results/cv_long

Outputs:
    decoder/results/auto/grape_internal_md_scatter_<tag>.png
    decoder/results/auto/grape_internal_md_eval_<tag>.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normative_242 as NORM
import papila_md_scatter as PMS
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
OOF_DIR     = os.path.join(AUTO_DIR, "oof_cache_notta")
DEFAULT_TAG = "p1disc_denoise_hfa"      # the model the manuscript's Figure 6 is drawn from
N_FOLDS     = 5


def _grid_mean(hvf):
    g = np.asarray(hvf, dtype=np.float64)
    return float(np.nanmean(np.where(g >= 99.0, np.nan, g))), int((g < 99.0).sum())


def grape_rows(tag, cv_dir, coeffs):
    age_of = PMS.grape_age_lookup()
    raw_dir = os.path.join(CURRENT_DIR, "results", "cv_long")
    out = dict(pid=[], eye=[], visit=[], age=[], norm=[], pred_mean=[],
               md_a=[], md_b=[], md_c=[], n_pts=[])
    for f in range(N_FOLDS):
        d = np.load(os.path.join(OOF_DIR, f"{tag}_f{f}.npz"))
        recs = json.load(open(os.path.join(cv_dir, f"fold{f}_val.json")))
        raw = {(r["PatientID"], r["Laterality"], r["VisitNumber"]): r
               for r in json.load(open(os.path.join(raw_dir, f"fold{f}_val.json")))}
        assert len(recs) == len(d["vp"])
        for rec, vp, vt in zip(recs, d["vp"], d["vt"]):
            key = (rec["PatientID"], rec["Laterality"], rec["VisitNumber"])
            age = age_of(int(key[0]), key[1], int(key[2]))
            nrm = float(NORM.normal_mean(age, coeffs))
            vt = np.asarray(vt, dtype=np.float64)
            mean_b, n_b = _grid_mean(rec["hvf"])
            mean_c, _ = _grid_mean(raw[key]["hvf"])
            off = float(rec.get("db_offset", 0.0))
            out["pid"].append(int(key[0])); out["eye"].append(f"{key[0]}{key[1]}")
            out["visit"].append(int(key[2])); out["age"].append(age); out["norm"].append(nrm)
            out["pred_mean"].append(float(np.mean(vp)))
            out["md_a"].append(float(np.nanmean(np.where(vt >= 99.0, np.nan, vt))) - nrm)
            out["md_b"].append(mean_b - nrm)
            out["md_c"].append(mean_c + off - nrm)
            out["n_pts"].append(n_b)
    return {k: np.asarray(v) for k, v in out.items()}


def papila_md_check():
    """Re-read PAPILA's measured MD from the source spreadsheets; compare to papila_records.json."""
    import glob
    import pandas as pd
    root = sorted(p for p in glob.glob(PMS.PAPILA_GLOB) if os.path.isdir(p))[0]

    def fix(df):
        d = df.drop(["ID"], axis=0)
        d.columns = d.iloc[0, :]
        d.drop([np.nan], axis=0, inplace=True)
        return d

    src = {}
    for lat, fn in (("OD", "patient_data_od.xlsx"), ("OS", "patient_data_os.xlsx")):
        df = fix(pd.read_excel(os.path.join(root, "ClinicalData", fn), index_col=[0]))
        md_col = [c for c in df.columns if str(c).strip().lower() in ("vf_md", "md")]
        assert md_col, f"no MD column in {fn}: {list(df.columns)}"
        for pid, row in df.iterrows():
            v = pd.to_numeric(row[md_col[0]], errors="coerce")
            if not pd.isna(v):
                src[f"papila_RET{str(pid).lstrip('#').zfill(3)}{lat}"] = float(v)
    recs = json.load(open(PMS.PAPILA_JSON))
    diffs = np.array([abs(src[r["eye_id"]] - r["md"]) for r in recs])
    md = np.array([r["md"] for r in recs]); lab = np.array([r["label"] for r in recs])
    return dict(n_records=len(recs), n_source_with_md=len(src), md_column=md_col[0],
                max_abs_diff=float(diffs.max()),
                mean=float(md.mean()), sd=float(md.std()), min=float(md.min()), max=float(md.max()),
                by_label={l: dict(n=int((lab == l).sum()), mean=float(md[lab == l].mean()))
                          for l in PSC.LABELS if (lab == l).any()})


def lopo_mae(x, y, groups):
    err = np.empty_like(y)
    for g in np.unique(groups):
        m = groups == g
        s, i = np.polyfit(x[~m], y[~m], 1)
        err[m] = np.abs(i + s * x[m] - y[m])
    return float(err.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG)
    ap.add_argument("--cv-dir", default=None, help="default: cv_long_hfa for *_hfa tags, else cv_long")
    ap.add_argument("--n-boot", type=int, default=PSC.N_BOOT)
    a = ap.parse_args()
    cv_dir = a.cv_dir or os.path.join(CURRENT_DIR, "results",
                                      "cv_long_hfa" if a.tag.endswith("_hfa") else "cv_long")
    coeffs = NORM.load()
    G = grape_rows(a.tag, cv_dir, coeffs)

    # --- double check 1: three routes to GRAPE measured MD agree
    dab = np.abs(G["md_a"] - G["md_b"]).max(); dac = np.abs(G["md_a"] - G["md_c"]).max()
    assert dab < 1e-4 and dac < 1e-4, (dab, dac)
    assert (G["n_pts"] == 52).all(), np.unique(G["n_pts"])
    y = G["md_a"]

    # --- double check 2: the grape-md map refits to Figure 6's stored coefficients
    slope, icpt = np.polyfit(G["pred_mean"], y, 1)
    rep_path = os.path.join(AUTO_DIR, f"papila_external_md_eval_grapemd_{a.tag}.json"
                            if a.tag != "p1disc_denoise" else "papila_external_md_eval_grapemd.json")
    stored = json.load(open(rep_path))["calibration"] if os.path.exists(rep_path) else None
    if stored:
        assert abs(slope - stored["slope"]) < 1e-9 and abs(icpt - stored["intercept"]) < 1e-9
    x = icpt + slope * G["pred_mean"]

    P = papila_md_check()

    overall = PSC.subset_report(np.arange(len(y)), G["pid"], x, y, n_boot=a.n_boot)
    mae_lopo = lopo_mae(G["pred_mean"], y, G["pid"])

    out_png = os.path.join(AUTO_DIR, f"grape_internal_md_scatter_{a.tag}.png")
    lo, hi = PSC.axis_limits(np.concatenate([x, y]))       # shared range, as in Figure 6
    orig = PSC.axis_limits
    PSC.axis_limits = lambda v, margin_frac=0.05: (lo, hi)
    try:
        fig = PSC.save_scatter(x, y, np.full(len(y), "glaucoma"), out_png,
                               xlabel="Predicted mean deviation, 24-2  (dB)",
                               ylabel="Measured mean deviation, 24-2  (dB)",
                               title="Internal validation on GRAPE — out-of-fold predictions",
                               r_ci=overall["r_pearson_ci"], identity=False,
                               n_unit=f"eye-visits ({len(np.unique(G['eye']))} eyes)")
    finally:
        PSC.axis_limits = orig

    report = dict(
        tag=a.tag, cv_dir=os.path.basename(cv_dir),
        grape=dict(n_eye_visits=int(len(y)), n_eyes=int(len(np.unique(G["eye"]))),
                   n_patients=int(len(np.unique(G["pid"]))),
                   measured_md=dict(mean=float(y.mean()), sd=float(y.std()), min=float(y.min()),
                                    max=float(y.max()), n_above_minus2=int((y > -2).sum())),
                   predicted_md=dict(mean=float(x.mean()), sd=float(x.std()), min=float(x.min()),
                                     max=float(x.max())),
                   route_max_abs_diff=dict(a_vs_b=float(dab), a_vs_c=float(dac)),
                   calibration=dict(slope=float(slope), intercept=float(icpt),
                                    matches_figure6_report=bool(stored)),
                   overall=overall, mae_lopo=mae_lopo, figure=fig),
        papila=P,
        per_eye_visit=dict(pid=G["pid"].tolist(), eye=G["eye"].tolist(), visit=G["visit"].tolist(),
                           age=G["age"].tolist(), pred_md=x.tolist(), true_md=y.tolist()),
    )
    out_json = os.path.join(AUTO_DIR, f"grape_internal_md_eval_{a.tag}.json")
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"saved {out_json}")

    o = overall
    print("\n" + "=" * 90)
    print(f"GRAPE ({a.tag}): {len(y)} eye-visits, {report['grape']['n_eyes']} eyes, "
          f"{report['grape']['n_patients']} patients")
    print(f"  measured MD  {y.mean():.2f} ± {y.std():.2f}  [{y.min():.2f}, {y.max():.2f}]  "
          f"| 3 routes agree to {max(dab, dac):.1e} dB")
    print(f"  predicted MD {x.mean():.2f} ± {x.std():.2f}  [{x.min():.2f}, {x.max():.2f}]")
    print(f"  grape-md map slope {slope:.4f} intercept {icpt:.3f} "
          f"({'== Figure 6 report' if stored else 'no stored report'})")
    print(f"  Pearson r {o['r_pearson']:.3f} {np.round(o['r_pearson_ci'], 3).tolist()} | "
          f"Spearman {o['r_spearman']:.3f} | MAE {o['mae_calibrated']:.2f} in-sample, "
          f"{mae_lopo:.2f} leave-one-patient-out")
    print(f"PAPILA: {P['n_records']} eyes, MD column '{P['md_column']}', "
          f"max |records - spreadsheet| = {P['max_abs_diff']:.2e}")
    print(f"  measured MD  {P['mean']:.2f} ± {P['sd']:.2f}  [{P['min']:.2f}, {P['max']:.2f}]  "
          + "  ".join(f"{k} n={v['n']} {v['mean']:.2f}" for k, v in P["by_label"].items()))
    print("=" * 90)


if __name__ == "__main__":
    main()
