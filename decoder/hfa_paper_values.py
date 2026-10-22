"""Every manuscript number for the Humphrey-unit model (tag p1disc_denoise_hfa), in one sheet.

GRAPE converted Octopus -> Humphrey (+3.98 dB, decoder/db_scale.py) for training AND evaluation;
per-eye severity staged on the average total deviation at -6 / -12 dB (the staging rule the
TDV-Net group publishes: Park et al., Sci Rep 2026, doi:10.1038/s41598-026-51152-3, Table 2
footnote), so GRAPE strata and the Park comparison use one definition. Torch-free: reads the
frozen OOF cache, the cached PAPILA reports, and composition_report.py's staging.

  python decoder/hfa_paper_values.py      # -> paper/hfa/values.md + values.json
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import composition_report as CR
import normative_242 as NORM
from papila_md_scatter import grape_age_lookup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO = os.path.join(ROOT, "decoder", "results", "auto")
OUT = os.path.join(ROOT, "paper", "hfa")
TAG, REF = "p1disc_denoise_hfa", "p1disc_denoise"
CV_HFA = os.path.join(ROOT, "decoder", "results", "cv_long_hfa")
CACHE = os.path.join(AUTO, "oof_cache_notta")
RELIABILITY = 0.845            # pooled test-retest reliability (ceiling design §2.2); shift-invariant


def jl(name):
    return json.load(open(os.path.join(AUTO, name)))


def pooled_stats(vp, vt):
    P = np.concatenate([p[~np.isnan(t)] for p, t in zip(vp, vt)])
    T = np.concatenate([t[~np.isnan(t)] for t in vt])
    d = P - T
    return dict(n=int(T.size), mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())),
                bias=float(d.mean()), r=float(np.corrcoef(T, P)[0, 1]),
                slope=float(np.cov(T, P, bias=True)[0, 1] / T.var()))


def eye_md(vt, recs):
    co, age_of = NORM.load(), grape_age_lookup()
    return np.array([np.nanmean(t) - NORM.normal_mean(
        age_of(int(r["PatientID"]), r["Laterality"], int(r["VisitNumber"])), co)
        for t, r in zip(vt, recs)])


def stages_at(md, lo, hi):
    return np.where(md >= hi, "mild", np.where(md >= lo, "moderate", "severe"))


def sector_mae(vp, vt, recs):
    gh = json.load(open(os.path.join(ROOT, "decoder", "garway_heath_sectors.json")))
    sid = {"OD": np.array(gh["sector_id_query_od"]), "OS": np.array(gh["sector_id_query_os"])}
    acc = {}
    for p, t, r in zip(vp, vt, recs):
        s = sid[r["Laterality"][:2]]; m = ~np.isnan(t)
        for k in np.unique(s[m]):
            acc.setdefault(int(k), []).append(np.abs(p - t)[m & (s == k)])
    return {gh["sector_names"][str(k)]: (float(np.concatenate(v).mean()), int(np.concatenate(v).size))
            for k, v in sorted(acc.items())}


def stage_slope(vp, vt, st, k):
    ii = [i for i in range(len(vp)) if st[i] == k]
    return pooled_stats([vp[i] for i in ii], [vt[i] for i in ii])["slope"]


def main():
    vp, vt, pid, recs = CR.load(TAG, CACHE, CV_HFA)
    cv = jl(f"{TAG}_cv.json"); comp = jl(f"composition_{TAG}_td.json"); pair = jl(f"paired_{TAG}_vs_{REF}.json")
    ps = pooled_stats(vp, vt)
    md = eye_md(vt, recs)
    st = stages_at(md, -12, -6)
    es = CR.eye_strata(vp, vt, st)
    n_eyes = {k: int((st == k).sum()) for k in CR.KEYS}
    oat = CR.pooled_under({k: es[k]["mae"] for k in CR.KEYS}, CR.TDV_COMP)
    tao = CR.pooled_under(CR.TDV, {k: es[k]["frac"] for k in CR.KEYS})

    # robustness: cuts +-1 dB, other Octopus->Humphrey constants, the full 180-pair grid
    C = 10 * np.log10(2.5)
    rob = {}
    for lab, lo, hi, extra in [("cuts -5/-11", -11, -5, 0), ("cuts -7/-13", -13, -7, 0),
                               ("constant +4.07", -12, -6, 4.07 - C), ("constant +5.06", -12, -6, 5.06 - C)]:
        s2 = stages_at(md + extra, lo, hi); e2 = CR.eye_strata(vp, vt, s2)
        rob[lab] = CR.pooled_under({k: e2[k]["mae"] for k in CR.KEYS}, CR.TDV_COMP)
    grid = []
    for hi in np.arange(-3, -9.01, -0.5):
        for lo in np.arange(-9, -16.01, -0.5):
            s2 = stages_at(md, lo, hi)
            if lo >= hi - 2 or min((s2 == k).sum() for k in CR.KEYS) < 20:
                continue
            e2 = CR.eye_strata(vp, vt, s2)
            grid.append(CR.pooled_under({k: e2[k]["mae"] for k in CR.KEYS}, CR.TDV_COMP))

    sec = sector_mae(vp, vt, recs)
    pap = jl(f"papila_external_md_eval_grapemd_{TAG}.json")
    cal = jl(f"papila_calibration_transfer_{TAG}.json")
    f6 = json.load(open(os.path.join(OUT, "papila_figure6_calibrated_hfa.json")))
    k40 = cal["recommendation"]

    V = dict(
        headline=dict(mae=ps["mae"], ci=comp["ci"], rmse=ps["rmse"], bias=ps["bias"], r=ps["r"],
                      raw_slope=ps["slope"], calibrated_slope=cv["calib"]["slope"],
                      disattenuated_slope=ps["slope"] / RELIABILITY, n_points=ps["n"],
                      per_fold_mae=[cv["per_fold"][str(f)]["mae"] for f in range(5)],
                      sev_corr=cv["severity"]["sev_corr"], res_corr=cv["severity"]["res_corr"]),
        vs_reported_model=dict(dmae=pair["dmae"], ci=pair["ci"], folds_better=pair["neg_folds"]),
        grape_md=dict(mean=float(md.mean()), sd=float(md.std()), best=float(md.max()), worst=float(md.min())),
        stages={k: dict(n_eyes=n_eyes[k], share_points=es[k]["frac"], mae=es[k]["mae"],
                        raw_slope=stage_slope(vp, vt, st, k), park_mae=CR.TDV[k]) for k in CR.KEYS},
        park=dict(ours_at_park_mix=[oat, *comp["ours_at_their_composition"][1:]],
                  park_at_our_mix=[tao, *comp["theirs_at_our_composition"][1:]],
                  robustness=rob, grid_n=len(grid), grid_range=[min(grid), max(grid)],
                  grid_all_below_391=bool(max(grid) < CR.TDV["pooled"])),
        sectors=sec,
        papila=dict(r=pap["overall"]["r_pearson"], r_ci=pap["overall"]["r_pearson_ci"],
                    r_glaucoma=pap["by_label"]["glaucoma"]["r_pearson"],
                    r_glaucoma_ci=pap["by_label"]["glaucoma"]["r_pearson_ci"],
                    spearman=pap["overall"]["r_spearman"],
                    auc=cal["zero_shot"]["auc_glaucoma_vs_rest"], auc_ci=cal["zero_shot"]["auc_ci"],
                    zero_shot_md_mae=cal["zero_shot"]["mae_at_applied_shift"],
                    pred_md_normal_eyes=cal["zero_shot"]["mean_pred_md_for_normal_eyes"],
                    cal40_mae=k40["mae_heldout_mean"], cal40_statement=k40["statement"],
                    fig6=f6))
    os.makedirs(OUT, exist_ok=True)
    json.dump(V, open(os.path.join(OUT, "values.json"), "w"), indent=1, default=float)
    write_md(V)
    print(open(os.path.join(OUT, "values.md")).read())


def write_md(V):
    h, s, pk, pa = V["headline"], V["stages"], V["park"], V["papila"]
    f = lambda x, d=2: f"{x:.{d}f}"
    L = ["# Manuscript values — Humphrey-unit model (`p1disc_denoise_hfa`)", "",
         "GRAPE converted Octopus → Humphrey (+3.98 dB) for training and evaluation. Per-eye severity is "
         "the average total deviation at −6 / −12 dB, the staging the TDV-Net group publishes (Park et al., "
         "Sci Rep 2026, doi:10.1038/s41598-026-51152-3). Regenerate: `python decoder/hfa_paper_values.py`.", "",
         "## Headline (5-fold OOF, 631 records / 263 eyes / 144 patients, 32,812 points)", "",
         "| metric | value |", "|---|---|",
         f"| pooled MAE | **{f(h['mae'])} dB** (95% CI {f(h['ci'][0])}–{f(h['ci'][1])}) |",
         f"| RMSE | {f(h['rmse'])} dB |", f"| bias (pred − true) | {h['bias']:+.2f} dB |",
         f"| Pearson r | {f(h['r'])} |", f"| raw slope | {f(h['raw_slope'])} (does not clear 0.60) |",
         f"| calibrated slope | {f(h['calibrated_slope'])} |",
         f"| disattenuated slope | {f(h['disattenuated_slope'])} |",
         f"| per-fold MAE | {' / '.join(f(x) for x in h['per_fold_mae'])} |",
         f"| vs Octopus-unit reported model (4.10) | ΔMAE {V['vs_reported_model']['dmae']:+.3f} dB "
         f"(95% CI {V['vs_reported_model']['ci'][0]:+.3f} to {V['vs_reported_model']['ci'][1]:+.3f}; not significant) |",
         "", "Native <4.0 dB is **not** claimable (CI upper above 4.0).", "",
         "## GRAPE severity (per eye, average TD)", "",
         f"Mean MD {f(V['grape_md']['mean'])} ± {f(V['grape_md']['sd'])} dB "
         f"(range {f(V['grape_md']['worst'])} to {V['grape_md']['best']:+.2f}).", "",
         "| stage | n eyes | share of points | our MAE | our raw slope | Park MAE |", "|---|---|---|---|---|---|"]
    names = {"mild": "Normal/mild (MD ≥ −6)", "moderate": "Moderate (−12 to −6)", "severe": "Severe (< −12)"}
    for k in CR.KEYS:
        L.append(f"| {names[k]} | {s[k]['n_eyes']} | {100*s[k]['share_points']:.1f}% | {f(s[k]['mae'])} | "
                 f"{f(s[k]['raw_slope'])} | {f(s[k]['park_mae'])} |")
    L += ["", "## Table 1 — sectoral MAE (Garway-Heath, per-eye map)", "",
          "| sector | MAE (dB) | n points |", "|---|---|---|"]
    for name, (m, n) in sorted(V["sectors"].items(), key=lambda x: x[1][0]):
        L.append(f"| {name} | {f(m)} | {n:,} |")
    L += ["", "## Table 2 — our row", "",
          f"Pooled MAE **{f(h['mae'])} ({f(pk['ours_at_park_mix'][0])} at Park et al.'s reported composition)**; "
          f"normal/mild / moderate / severe **{' / '.join(f(s[k]['mae']) for k in CR.KEYS)}**; "
          f"external validation PAPILA r {f(pa['r'], 3)}. Park row: 3.91 "
          f"({f(pk['park_at_our_mix'][0])} at our composition), 3.09 / 5.66 / 9.15.", "",
          "## Table 3 — composition-adjusted comparison vs Park et al. 2026", "",
          "| stage (per eye) | our MAE | our share | Park MAE | their share | Δ |", "|---|---|---|---|---|---|"]
    for k in CR.KEYS:
        L.append(f"| {names[k]} | {f(s[k]['mae'])} | {100*s[k]['share_points']:.1f}% | {f(CR.TDV[k])} | "
                 f"{100*CR.TDV_COMP[k]:.1f}% | {s[k]['mae']-CR.TDV[k]:+.2f} |")
    o, t = pk["ours_at_park_mix"], pk["park_at_our_mix"]
    L += [f"| pooled, own composition | {f(h['mae'])} | — | 3.91 | — | {h['mae']-3.91:+.2f} (case-mix inversion) |",
          f"| pooled at THEIR composition | **{f(o[0])}** (95% CI {f(o[1])}–{f(o[2])}) | — | 3.91 | — | **{o[0]-3.91:+.2f}** |",
          f"| pooled at OUR composition | {f(h['mae'])} | — | {f(t[0])} (95% CI {f(t[1])}–{f(t[2])}) | — | {h['mae']-t[0]:+.2f} |",
          "", "Robustness (ours at their composition, vs 3.91): " +
          "; ".join(f"{k} {f(v)}" for k, v in pk["robustness"].items()) +
          f"; all {pk['grid_n']} cut pairs (mild −3…−9, severe −9…−16 dB): {f(pk['grid_range'][0])}–{f(pk['grid_range'][1])}"
          f" ({'all' if pk['grid_all_below_391'] else 'NOT all'} below 3.91).", "",
          "## External validation — PAPILA (164 eyes / 82 patients)", "",
          "| metric | value |", "|---|---|",
          f"| Pearson r (overall) | **{f(pa['r'], 3)}** (95% CI {f(pa['r_ci'][0])}–{f(pa['r_ci'][1])}) |",
          f"| Pearson r (glaucoma, n=87) | {f(pa['r_glaucoma'], 3)} (95% CI {f(pa['r_glaucoma_ci'][0])}–{f(pa['r_glaucoma_ci'][1])}) |",
          f"| Spearman ρ | {f(pa['spearman'], 3)} |",
          f"| AUC glaucoma vs rest | {f(pa['auc'], 3)} (95% CI {f(pa['auc_ci'][0])}–{f(pa['auc_ci'][1])}) |",
          f"| zero-shot MD MAE (no post-hoc shift needed now) | {f(pa['zero_shot_md_mae'])} dB |",
          f"| predicted MD for PAPILA eyes with measured MD > −2 | {f(pa['pred_md_normal_eyes'])} dB |",
          f"| calibrated with 40 target eyes (held-out) | {f(pa['cal40_mae'])} dB |",
          f"| Figure 6 calibrated, leave-one-patient-out: MD MAE | {f(pa['fig6']['calibrated']['mae_calibrated'])} dB "
          f"(r of plotted points {f(pa['fig6']['calibrated']['r_pearson'], 3)}; quote the zero-shot r above) |", "",
          "## Figures (all in `paper/hfa/`)", "",
          "- Scatter (doc Figure 3): `p1disc_denoise_hfa_scatter_clean.png` — calibrated slope "
          f"{f(h['calibrated_slope'], 3)}; true values start at ~3 dB because Octopus 0 dB = +3.98 dB Humphrey.",
          "- Heatmap (doc Figure 4): `p1disc_denoise_hfa_mae_heatmap.png`.",
          "- Examples by severity (Figure 5): `p1disc_denoise_hfa_examples.png` — same three eyes "
          "(MD −3.1 / −11.4 / −20.9 dB), each still in its labelled stage.",
          "- Figure 6: `Figure6_papila_external_validation_calibrated_hfa.png`.",
          "- Supplement: `SuppFigure_papila_examples_by_severity_hfa.png`.", ""]
    open(os.path.join(OUT, "values.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
