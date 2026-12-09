"""Figure 6 side by side: GRAPE training eyes | GRAPE out-of-fold | PAPILA zero-shot.

Shows that the predicted-MD ceiling near -5 dB (the "wall") is a property of the trained model,
not of the external cohort: it sits at the same place on the eyes the model was trained on
(in-sample), on GRAPE's held-out eyes, and on PAPILA. In every panel the shaded band is the
healthiest-predicted quartile; its box gives mean predicted vs mean measured MD. In GRAPE (train
and OOF) those two agree (the wall is GRAPE's own mild-end average); on PAPILA the measured mean
is ~5 dB healthier.

Caveats: (1) the x-axis is the published Figure 6 axis (affine in predicted mean sensitivity, no age
term), so the hard edge is a ceiling in predicted mean SENSITIVITY (~29.8 dB HFA); subtracting an
age normal instead spreads it out (OOF max -2.2 dB), because the model gives every mild-looking disc
the same sensitivity regardless of age. (2) Panel A averages the 4 fold models that trained on each
eye and PAPILA averages all 5, while panel B is one model per eye, so A and C have slightly softer
edges.

All panels use the SAME map from predicted mean sensitivity to MD as the published Figure 6
(`--mode grape-md`, coefficients read from its report). Torch-free, frozen inputs only:
  oof_cache_notta/<tag>_f{0..4}.npz   vp/vt = held-out eyes, tp/tt = that fold's TRAINING eyes
  papila_external_md_eval_grapemd_<tag>.json

    python decoder/fig6_wall_side_by_side.py            # tag p1disc_denoise_hfa

Outputs decoder/results/auto/fig6_wall_side_by_side_<tag>.{png,json}
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normative_242 as NORM
import papila_md_scatter as PMS
import papila_scatter_common as PSC

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTO_DIR = os.path.join(CURRENT_DIR, "results", "auto")
WALL_DB = -4.5    # observed max predicted MD: -4.48 train, -4.43 OOF, -4.72 PAPILA


def grape_rows(tag, cv_dir, split, S, I, axis="grape-md"):
    """Per eye-visit (pred MD, true MD). Training eyes appear in 4 folds: average those 4 preds."""
    coeffs, age_of = NORM.load(), PMS.grape_age_lookup()
    kp, kt = ("tp", "tt") if split == "train" else ("vp", "vt")
    acc = {}
    for f in range(5):
        d = np.load(os.path.join(AUTO_DIR, "oof_cache_notta", f"{tag}_f{f}.npz"))
        recs = json.load(open(os.path.join(cv_dir, f"fold{f}_{split}.json")))
        assert len(recs) == len(d[kp])
        for r, p, t in zip(recs, d[kp], d[kt]):
            k = (r["PatientID"], r["Laterality"], r["VisitNumber"])
            nrm = float(NORM.normal_mean(age_of(int(k[0]), k[1], int(k[2])), coeffs))
            e = acc.setdefault(k, dict(p=[], t=float(np.mean(t)) - nrm, n=nrm))
            e["p"].append(float(np.mean(p)))
    ks = sorted(acc)
    if axis == "field":   # age-aware: predicted field minus the SAME age normal as the measured MD
        x = np.array([np.mean(acc[k]["p"]) - acc[k]["n"] for k in ks])
    else:
        x = np.array([I + S * np.mean(acc[k]["p"]) for k in ks])
    y = np.array([acc[k]["t"] for k in ks])
    return x, y, np.array([k[0] for k in ks]), {len(acc[k]["p"]) for k in ks}


def band_stats(x, y):
    cut = float(np.percentile(x, 75))
    m = x > cut
    return dict(cut=cut, n=int(m.sum()), mean_pred=float(x[m].mean()), mean_true=float(y[m].mean()),
                r_within=float(np.corrcoef(x[m], y[m])[0, 1]), pred_max=float(x.max()),
                r=float(np.corrcoef(x, y)[0, 1]), n_all=int(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p1disc_denoise_hfa")
    ap.add_argument("--axis", choices=("grape-md", "field"), default="grape-md",
                    help="grape-md = published Figure 6 axis (no age term); field = age-aware MD "
                         "(papila_md_scatter.py --mode field)")
    a = ap.parse_args()
    cv_dir = os.path.join(CURRENT_DIR, "results", "cv_long_hfa" if a.tag.endswith("_hfa") else "cv_long")
    rep = json.load(open(os.path.join(AUTO_DIR, f"papila_external_md_eval_grapemd_{a.tag}.json")))
    S, I = rep["calibration"]["slope"], rep["calibration"]["intercept"]
    if a.axis == "field":
        rep = json.load(open(os.path.join(AUTO_DIR, f"papila_external_md_eval_{a.tag}.json")))
        assert rep["method"]["mode"] == "field", rep["method"]["mode"]

    xt, yt, _, nf_t = grape_rows(a.tag, cv_dir, "train", S, I, a.axis)
    xv, yv, _, nf_v = grape_rows(a.tag, cv_dir, "val", S, I, a.axis)
    assert nf_t == {4} and nf_v == {1}, (nf_t, nf_v)
    pe = rep["per_eye"]
    xp, yp, lab = np.array(pe["pred_md"]), np.array(pe["true_md"]), np.array(pe["label"])

    panels = [("A  GRAPE training eyes (in-sample)", xt, yt, np.full(len(xt), "glaucoma"), "eye-visits"),
              ("B  GRAPE internal validation (out-of-fold)", xv, yv, np.full(len(xv), "glaucoma"), "eye-visits"),
              ("C  PAPILA external validation (zero-shot)", xp, yp, lab, "eyes")]
    lo, hi = PSC.axis_limits(np.concatenate([xt, yt, xv, yv, xp, yp]))

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), sharex=True, sharey=True)
    out = {}
    for ax, (title, x, y, lb, unit) in zip(axes, panels):
        b = band_stats(x, y)
        out[title[0]] = b
        ax.axvspan(b["cut"], hi, color="#888888", alpha=0.12, lw=0, zorder=0)
        if a.axis == "grape-md":
            ax.axvline(WALL_DB, color="#444444", lw=1.2, ls=":", zorder=1)
        ax.plot([lo, hi], [lo, hi], color="#555555", lw=1.5, ls="--", zorder=1)
        for L in PSC.LABELS:
            m = lb == L
            if m.any():
                ax.scatter(x[m], y[m], s=22, color=PSC.PALETTE[L], edgecolor="white", linewidth=0.5,
                           alpha=0.85, zorder=2, label=f"{L} (n={m.sum()})")
        ax.text(0.03, 0.97, f"r = {b['r']:.3f}   n = {b['n_all']} {unit}\nmax predicted MD = {b['pred_max']:.1f} dB",
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
        ax.text(0.97, 0.03, f"healthiest-predicted quartile (shaded, n={b['n']})\n"
                f"mean predicted {b['mean_pred']:.1f} dB\nmean measured {b['mean_true']:.1f} dB",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Predicted mean deviation, 24-2 (dB)")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.62), fontsize=9, frameon=False)
    axes[0].set_ylabel("Measured mean deviation (dB)\nGRAPE: 24-2   PAPILA: 30-2")
    if a.axis == "grape-md":
        fig.suptitle(f"Predicted MD stops near {WALL_DB:.1f} dB (dotted) in all three sets — "
                     f"dashed = identity (y = x)", fontsize=13)
    else:
        fig.suptitle("Age-aware predicted MD (predicted field minus the same age normal as measured MD) — "
                     "dashed = identity (y = x)", fontsize=13)
    fig.tight_layout()
    sfx = "" if a.axis == "grape-md" else "_field"
    png = os.path.join(AUTO_DIR, f"fig6_wall_side_by_side_{a.tag}{sfx}.png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    json.dump(dict(tag=a.tag, axis=a.axis, map=dict(slope=S, intercept=I) if a.axis == "grape-md" else "age-normal", panels=out),
              open(png.replace(".png", ".json"), "w"), indent=2)
    print(f"saved {png}")
    for k, b in out.items():
        print(f"  {k}: r {b['r']:.3f}  max pred {b['pred_max']:.2f}  top-quartile mean pred "
              f"{b['mean_pred']:.2f} vs measured {b['mean_true']:.2f}  (within r {b['r_within']:.2f})")


if __name__ == "__main__":
    main()
