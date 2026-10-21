"""Task 13 -- external validation of the champion fundus->VF model's SEVERITY (mean-deviation)
prediction on PAPILA, a fully independent cohort (Spanish, different camera, never in training).

This answers the "single small dataset / no external validation" reviewer objection. It is NOT a
per-point-VF validation -- PAPILA has no 52-point field, only a scalar clinical MD -- so we collapse
the champion's 52-point prediction to its per-eye MEAN (the model's implicit severity estimate) and
compare that against PAPILA's true mean deviation.

Model = `--tag` (default p1disc_denoise, the paper's REPORTED model): 5 GRAPE-only fold checkpoints
(decoder/results/auto/{tag}_f{0..4}_best.pth), each bundling the frozen RETFound encoder + the small
disc-ROI decoder. GRAPE-only training means ALL of PAPILA is a valid external test (never seen in
training, in any fold).

History: this was first run on `p1disc` (r 0.753), the champion at the time. Those checkpoints were
deleted in the 2026-07-27 replication cleanup (commit 1cf1960), which kept only p1disc_denoise --
so that result is no longer reproducible. It was re-run on p1disc_denoise on 2026-08-02, which also
removes the mismatch of externally validating a variant the paper does not report.

FOV choice (documented per the task brief -- this is a real methodological decision, not an
oversight): the champion's disc-only view is a FIXED laterality-mirrored crop of a MACULA-centered
GRAPE photo (disc_crop_pil in training.py; DISC_CX_OD=0.78/DISC_CX_OS=0.22, DISC_CY=0.49,
DISC_HALF=0.27). PAPILA's FundusImages are already DISC-CENTERED (Kovalyk et al. 2022) -- applying
GRAPE's fixed macula-relative crop coordinates to a disc-centered photo would crop an arbitrary
off-center region, not the disc. So for PAPILA we bypass disc_crop_pil entirely and feed the FULL
PAPILA image through the model's decoder at 224x224 (T.val_transform / T.get_tta_transforms, the
SAME resize+normalize pipeline used everywhere else in this repo) -- this is the closest FOV match
to the champion's intended disc view, and matches the precedent already established for PAPILA in
diag_papila_severity.py (that probe was removed in the 2026-07 cleanup; see git history). This
FOV/domain gap (crop framing, camera, population) is part of what is being tested, not something
to paper over.

Severity-scale harmonization (the removed probe's docstring carried the same note): GRAPE's
ground truth ("md" throughout this codebase, e.g. bakeoff_retfound_mae__disc224.npz) is per-eye
24-2 MEAN SENSITIVITY (~28 dB healthy, LOWER = worse -- GRAPE has no age-normative database, so
there is no literal clinical MD to fit against). PAPILA's `md` is genuine Humphrey 30-2 MEAN
DEVIATION (~0 dB healthy, MORE NEGATIVE = worse). Both increase with eye health, so no sign flip is
needed, but the scales differ. Pearson/Spearman r are scale-free (affine/monotonic invariant) so
they are unaffected by this and are the PRIMARY externally-meaningful numbers here. MAE is not
scale-free, so we fit ONE FIXED linear map (slope, intercept) from the champion's raw predicted
per-eye mean sensitivity to GRAPE's true per-eye mean sensitivity, using p1disc's own out-of-fold
(OOF) predictions over all 631 GRAPE eyes (5-fold, each eye scored only by the model that never saw
it in training) -- then apply that SAME fixed map to PAPILA's ensemble predictions. Because GRAPE's
target scale (~0-30 dB sensitivity) and PAPILA's target scale (~+2 to -30 dB deviation) are
genuinely different quantities, the resulting "mae_calibrated" is NOT expected to be a small,
flattering number -- it is reported honestly as the secondary, scale-sensitive metric it is; r is
the number that actually answers "does the fundus->severity map transfer to an unseen cohort."

The GRAPE calibration no longer costs any inference: it is fit from the frozen torch-free OOF cache
(results/auto/oof_cache_notta/{tag}_f{0..4}.npz, the repo's source of truth for every paper number),
which reproduces {tag}_cv.json exactly. Only the 164-eye PAPILA pass needs torch.

Usage -- run the folds ONE PER PROCESS (this box OOM-kills concurrent//long-lived torch processes;
each fold writes a partial npz so a kill costs at most one fold):
  for f in 0 1 2 3 4; do python decoder/eval_external_papila.py --fold $f --no-tta; done
  python decoder/eval_external_papila.py --combine --no-tta   # report + figure from the partials
  python decoder/eval_external_papila.py --replot             # figure only -- no inference at all
  python decoder/eval_external_papila.py --tag p1disc         # a different model (needs its ckpts)

Running with no mode flag does all 5 folds in-process then combines; prefer the loop above.

Outputs:
  decoder/results/auto/papila_external_eval.json   -- full numeric report (read by
                                                       tests_external_eval.py::test_report_schema)
  (both outputs get a `_<tag>` suffix before the extension when --tag is not the default)
  decoder/results/auto/papila_external_scatter.png  -- calibrated-pred vs true-MD scatter, by label
                                                       (copied to paper/figures/ as Figure 6 --
                                                       re-copy it there after regenerating)
"""
import argparse
import gc
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diagnostics as D
import eval_ckpt as EC
import papila_scatter_common as PSC
import training as T

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
AUTO_DIR    = os.path.join(CURRENT_DIR, "results", "auto")
PAPILA_JSON = os.path.join(REPO_ROOT, "data", "external", "papila_records.json")
OOF_DIR     = os.path.join(AUTO_DIR, "oof_cache_notta")

DEFAULT_TAG = "p1disc_denoise"          # the paper's reported model
ckpt_path   = lambda tag, f: os.path.join(AUTO_DIR, f"{tag}_f{f}_best.pth")
oof_path    = lambda tag, f: os.path.join(OOF_DIR, f"{tag}_f{f}.npz")
cv_path     = lambda tag: os.path.join(AUTO_DIR, f"{tag}_cv.json")
part_path   = lambda tag, f: os.path.join(AUTO_DIR, f"papila_pred_{tag}_f{f}.npz")

OUT_JSON = os.path.join(AUTO_DIR, "papila_external_eval.json")
OUT_PNG  = os.path.join(AUTO_DIR, "papila_external_scatter.png")


def out_paths(tag):
    """(json, png) outputs: the published names for the default tag, `<name>_<tag>.<ext>` otherwise."""
    if tag == DEFAULT_TAG:
        return OUT_JSON, OUT_PNG
    return (os.path.join(AUTO_DIR, f"papila_external_eval_{tag}.json"),
            os.path.join(AUTO_DIR, f"papila_external_scatter_{tag}.png"))

N_FOLDS  = 5
N_BOOT   = PSC.N_BOOT
SEED     = PSC.SEED
LABELS   = PSC.LABELS


# ============================================================== data
class PapilaFullImageDataset(Dataset):
    """One PAPILA eye -> a stack of TTA-augmented FULL-image (no crop) views.

    PAPILA images are already disc-centered (see module docstring for why the champion's
    macula-relative disc crop is NOT applied here); this mirrors T.MultiImageDataset's val-mode
    'full' view path exactly (T.get_tta_transforms() / T.val_transform), just against an absolute
    PAPILA image path instead of a GRAPE FUNDUS_DIR-relative one.
    """

    def __init__(self, records, use_tta=True):
        self.records = records
        self.use_tta = use_tta

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(r["image"]).convert("RGB")
        if self.use_tta:
            views = [tfm(img) for tfm in T.get_tta_transforms()]
        else:
            views = [T.val_transform(img)]
        return torch.stack(views), r["Laterality"], r["eye_id"]


def _identity_collate(batch):
    return batch[0]


papila_patient_id = PSC.papila_patient_id


# ============================================================== model pass (one fold)
@torch.no_grad()
def run_fold_papila(tag, f, papila_records, use_tta):
    """PAPILA full-image inference for ONE fold; writes a partial npz and returns the preds.

    Only PAPILA needs torch now -- the GRAPE side of this script used to re-score each fold's
    held-out split purely to fit the severity calibration, which the frozen OOF cache already
    contains (see fit_grape_calibration). Dropping it halves the work and removes the largest
    source of memory pressure.

    One fold per process is the intended way to drive this: the partial npz means an OOM kill
    costs at most the fold in flight, and an interrupted run resumes by re-running that fold.
    """
    ck = ckpt_path(tag, f)
    if not os.path.exists(ck):
        raise SystemExit(f"missing checkpoint {ck}\n(if this tag's folds were pruned in a repo "
                         f"cleanup they must be retrained -- see the module docstring)")
    print(f"[fold {f}] loading {os.path.basename(ck)} ...")
    model = EC.load_model(ck)
    model.eval()

    ds = PapilaFullImageDataset(papila_records, use_tta=use_tta)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=_identity_collate)
    eye_ids, preds = [], []
    for imgs, lat, eye_id in loader:
        imgs = imgs.to(T.DEVICE)
        latent = model._encode(imgs)
        preds.append(model.decode_latent(latent, lat, average_multi=True).cpu().numpy()[0])  # (52,)
        eye_ids.append(eye_id)
    print(f"[fold {f}] PAPILA: {len(eye_ids)} eyes scored")

    out = part_path(tag, f)
    np.savez_compressed(out, eye_id=np.array(eye_ids), pred=np.array(preds), tta=use_tta)
    print(f"[fold {f}] -> {os.path.basename(out)}")

    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return dict(zip(eye_ids, preds))


def load_papila_partials(tag, use_tta):
    """Ensemble = mean over the 5 folds' 52-point PAPILA predictions, per eye."""
    acc, n = {}, 0
    for f in range(N_FOLDS):
        p = part_path(tag, f)
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}\nrun:  python {os.path.basename(__file__)} --fold {f} "
                             f"{'--no-tta' if not use_tta else ''}".rstrip())
        d = np.load(p, allow_pickle=True)
        if bool(d["tta"]) != use_tta:
            raise SystemExit(f"{os.path.basename(p)} was built with tta={bool(d['tta'])} but this "
                             f"run asks for tta={use_tta} -- rebuild that fold or match the flag.")
        for e, pr in zip(d["eye_id"], d["pred"]):
            acc[str(e)] = acc.get(str(e), 0.0) + pr
        n += 1
    return {e: v / n for e, v in acc.items()}


# ============================================================== calibration
def fit_grape_calibration(tag):
    """slope, intercept such that intercept + slope*pred_mean_sensitivity ~= true GRAPE per-eye
    mean sensitivity ('GRAPE MD' by this codebase's convention), fit OLS over all 631 GRAPE eyes'
    OOF predictions pooled across the 5 folds.

    Read from the frozen no-TTA OOF cache rather than re-running the model: `vp`/`vt` in each
    {tag}_f{f}.npz are that fold's HELD-OUT (out-of-fold) per-eye 52-vectors, so pooling them over
    the 5 folds gives every GRAPE eye scored by a model that never trained on it -- identical to
    what the old in-process GRAPE pass computed, at zero inference cost.
    """
    preds, trues = [], []
    for f in range(N_FOLDS):
        p = oof_path(tag, f)
        if not os.path.exists(p):
            raise SystemExit(f"missing OOF cache {p} -- regenerate with "
                             f"`python decoder/eval_oof_cached.py --tag {tag} --no-tta`")
        d = np.load(p)
        preds += list(d["vp"]); trues += list(d["vt"])

    pred_mean = np.array([np.nanmean(p) for p in preds])
    true_mean = np.array([np.nanmean(t) for t in trues])
    slope, intercept = np.polyfit(pred_mean, true_mean, 1)
    sev_corr = float(np.corrcoef(pred_mean, true_mean)[0, 1])
    sev_mae  = float(np.mean(np.abs(pred_mean - true_mean)))

    pooled = D.pooled_metrics(preds, trues)
    # Must ASSERT, not just print -- a silent eval-path/cache regression would otherwise still
    # produce a "successful" external-validation report built on a model that no longer reproduces
    # its own reported CV number.
    with open(cv_path(tag)) as _f:
        stored = json.load(_f)["raw"]
    delta = abs(pooled["mae"] - stored["mae"])
    assert delta < 0.01, (
        f"GRAPE OOF reproduction check FAILED for {tag}: cache pooled MAE {pooled['mae']:.4f} vs "
        f"stored {cv_path(tag)} raw MAE {stored['mae']:.4f} (|Δ|={delta:.4f} >= 0.01) -- fix that "
        f"before trusting this external-validation run.")
    print(f"GRAPE OOF ({tag}, n={len(pred_mean)}): pooled MAE {pooled['mae']:.4f} "
          f"corr {pooled['corr']:.4f} slope {pooled['slope']:.4f}  [matches {tag}_cv.json]")
    print(f"GRAPE per-eye severity calibration: slope={slope:.4f} intercept={intercept:.3f} "
          f"| sev_corr={sev_corr:.3f} sev_mae={sev_mae:.3f}")
    return dict(slope=float(slope), intercept=float(intercept), n_eyes=int(len(pred_mean)),
                sev_corr=sev_corr, sev_mae=sev_mae,
                source=f"oof_cache_notta/{tag}_f{{0..4}}.npz (vp/vt, torch-free)",
                sanity_pooled_mae=pooled["mae"], sanity_pooled_corr=pooled["corr"],
                sanity_pooled_slope=pooled["slope"])


# ============================================================== metrics
# The shared helpers work on the quantity actually plotted, so this script's (slope, intercept)
# calibration of raw predicted mean sensitivity is applied here before handing over. Behaviour is
# unchanged: Pearson/Spearman are affine-invariant and the MAE was always measured on `cal`.
def cluster_bootstrap(idx, patient_ids, pred_raw, true_md, slope, intercept,
                       n_boot=N_BOOT, seed=SEED):
    return PSC.cluster_bootstrap(idx, patient_ids, intercept + slope * pred_raw, true_md,
                                 n_boot=n_boot, seed=seed)


def subset_report(idx, patient_ids, pred_raw, true_md, slope, intercept, n_boot=N_BOOT):
    return PSC.subset_report(idx, patient_ids, intercept + slope * pred_raw, true_md,
                             x_raw=pred_raw, n_boot=n_boot)


# ============================================================== plotting
# The two axes are DIFFERENT quantities on different ranges: x is calibrated predicted severity on
# GRAPE's mean-SENSITIVITY scale (~0..35 dB, higher=healthier), y is PAPILA's true 30-2 mean
# DEVIATION (~-30..+5 dB, 0=healthy). Deliberately NO equal aspect and NO identity line -- y=x has
# no meaning between two different quantities. (The companion figure, decoder/papila_md_scatter.py,
# re-expresses x as mean deviation, where an identity reference DOES mean something.)
X_LABEL = "Predicted severity, GRAPE-calibrated  (dB, mean-sensitivity scale)"
Y_LABEL = "Measured mean deviation, Humphrey 30-2  (dB)"
TITLE   = "External validation on PAPILA — an independent cohort"


def save_scatter(pred_raw, true_md, labels, slope, intercept, out_path, r_ci=None):
    return PSC.save_scatter(intercept + slope * np.asarray(pred_raw, dtype=np.float64), true_md,
                            labels, out_path, xlabel=X_LABEL, ylabel=Y_LABEL, title=TITLE,
                            r_ci=r_ci, identity=False)


def replot_from_cache(json_path=OUT_JSON, out_path=OUT_PNG):
    """Redraw the scatter from the cached report -- no checkpoint loads, no inference, seconds.

    (Importing this module still pulls in `training`, which costs ~6 s to bring up the frozen
    RETFound weights; what `--replot` avoids is the 5 x checkpoint-load + 164-eye inference pass,
    i.e. the 10-20 min part.)

    Needs the `per_eye` block that main() writes (per-eye raw predicted severity + true MD +
    label) plus the stored GRAPE calibration. Reports written before that block existed cannot
    be replotted: the per-eye predictions are not recoverable from the aggregate metrics, so the
    only path is a full main() re-run, which needs the p1disc fold checkpoints.
    """
    with open(json_path) as f:
        rep = json.load(f)
    pe = rep.get("per_eye")
    if not pe:
        raise SystemExit(
            f"{json_path} has no 'per_eye' block -- it predates prediction caching, and the 164\n"
            f"per-eye PAPILA predictions cannot be reconstructed from the aggregate metrics it does\n"
            f"store. Regenerate it with:  python {os.path.basename(__file__)} --combine --no-tta")
    calib = rep["grape_calibration"]
    res = save_scatter(np.asarray(pe["pred_raw"], dtype=np.float64),
                       np.asarray(pe["true_md"], dtype=np.float64),
                       np.asarray(pe["label"]),
                       calib["slope"], calib["intercept"], out_path,
                       r_ci=rep["overall"].get("r_pearson_ci"))
    # Guard: replot is an AXES-only operation. If r moved, the underlying analysis changed.
    stored_r = rep["overall"]["r_pearson"]
    assert abs(res["r_pearson"] - stored_r) < 1e-6, (
        f"replot changed Pearson r ({res['r_pearson']:.6f} vs stored {stored_r:.6f}) -- this is "
        f"supposed to touch axis limits only; the analysis has drifted.")
    return res


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=DEFAULT_TAG, help=f"model tag (default {DEFAULT_TAG})")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--fold", type=int, default=None,
                    help="run PAPILA inference for ONE fold and write its partial npz, then exit "
                         "(the OOM-safe way to drive this on a memory-tight box)")
    ap.add_argument("--combine", action="store_true",
                    help="build the report + figure from the 5 per-fold partials (no inference)")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the scatter from the cached report only -- no checkpoint loads, "
                         "no inference (needs a report with a 'per_eye' block)")
    a = ap.parse_args()
    use_tta = not a.no_tta
    tag = a.tag

    out_json, out_png = out_paths(tag)

    if a.replot:
        replot_from_cache(out_json, out_png)
        return

    papila_records = json.load(open(PAPILA_JSON))

    if a.fold is not None:
        run_fold_papila(tag, a.fold, papila_records, use_tta)
        return

    if not a.combine:                       # convenience path: all folds in-process, then combine
        for f in range(N_FOLDS):
            run_fold_papila(tag, f, papila_records, use_tta)

    ens = load_papila_partials(tag, use_tta)
    calib = fit_grape_calibration(tag)
    slope, intercept = calib["slope"], calib["intercept"]

    eye_ids   = [r["eye_id"] for r in papila_records]
    true_md   = np.array([r["md"] for r in papila_records], dtype=np.float64)
    labels    = np.array([r["label"] for r in papila_records])
    patient_ids = np.array([papila_patient_id(e) for e in eye_ids])
    # ensemble = mean over the 5 folds' 52-point predictions, per eye (task-13 brief step 1);
    # eye's predicted severity = mean of its (ensembled) 52 predicted sensitivities.
    pred_raw = np.array([ens[e].mean() for e in eye_ids], dtype=np.float64)

    overall = subset_report(np.arange(len(eye_ids)), patient_ids, pred_raw, true_md,
                            slope, intercept, n_boot=a.n_boot)
    by_label = {}
    for lab in LABELS:
        idx = np.where(labels == lab)[0]
        by_label[lab] = subset_report(idx, patient_ids, pred_raw, true_md, slope, intercept,
                                      n_boot=a.n_boot) if len(idx) else dict(n_eyes=0)

    report = dict(
        method=dict(
            model=f"{tag} (5 GRAPE-only fold checkpoints, ensembled by averaging 52-pt preds)",
            fov="FULL PAPILA image (already disc-centered) through the model's non-crop decode "
                "path -- GRAPE's fixed macula-relative disc-crop coords are NOT applied (see "
                "module docstring)",
            tta=use_tta, n_folds=N_FOLDS, n_boot=a.n_boot,
            grape_severity_convention="GRAPE 'md' = per-eye 24-2 mean sensitivity (higher=healthier); "
                                      "PAPILA 'md' = true Humphrey 30-2 mean deviation (higher=healthier, "
                                      "different scale/zero-point) -- Pearson/Spearman r are scale-free "
                                      "and are the primary numbers; MAE is calibrated but not scale-matched.",
        ),
        grape_calibration=calib,
        overall=overall,
        by_label=by_label,
        # Persisted so the figure can be redrawn with `--replot` (torch-free, seconds) instead of
        # re-running 5 checkpoint loads of inference. Everything the scatter needs lives here;
        # the calibration slope/intercept are in `grape_calibration` above.
        per_eye=dict(eye_id=list(eye_ids), label=labels.tolist(),
                     pred_raw=pred_raw.tolist(), true_md=true_md.tolist()),
    )
    json.dump(report, open(out_json, "w"), indent=2)
    print(f"\nsaved {out_json}")

    save_scatter(pred_raw, true_md, labels, slope, intercept, out_png,
                 r_ci=overall["r_pearson_ci"])

    print("\n" + "=" * 90)
    print(f"PAPILA EXTERNAL VALIDATION -- fundus->severity ({tag} 5-fold ensemble)")
    print("=" * 90)
    o = overall
    print(f"OVERALL   n={o['n_eyes']} ({o['n_patients']} patients) | "
          f"Pearson r={o['r_pearson']:.3f} CI{np.round(o['r_pearson_ci'],3).tolist()} | "
          f"Spearman r={o['r_spearman']:.3f} CI{np.round(o['r_spearman_ci'],3).tolist()} | "
          f"MAE raw={o['mae_raw']:.2f} calibrated={o['mae_calibrated']:.2f} "
          f"CI{np.round(o['mae_calibrated_ci'],2).tolist()}")
    for lab in LABELS:
        r = by_label[lab]
        if r.get("n_eyes"):
            print(f"  {lab:9s} n={r['n_eyes']:3d} | Pearson r={r['r_pearson']:.3f} | "
                  f"Spearman r={r['r_spearman']:.3f} | MAE cal={r['mae_calibrated']:.2f}")
        else:
            print(f"  {lab:9s} n=0")
    print("=" * 90)


if __name__ == "__main__":
    main()
