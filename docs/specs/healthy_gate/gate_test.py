"""Pre-registered healthy-eye gate test (docs/specs/2026-12-08-healthy-gate-prereg.md). Scores PAPILA once."""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = "/Users/oscarchung/Documents/Python Projects/Fundus-To-VF-Generation"
sys.path.insert(0, f"{REPO}/decoder")
import normative_242 as NORM
import papila_md_scatter as PMS

G = "/tmp/scratchpad/gate"
FE = "/tmp/scratchpad/probe/feats"
CS = np.logspace(-4, 1, 11)

X = np.load(f"{G}/public_feats.npy"); rows = json.load(open(f"{G}/public_rows.json"))
y = np.array([r["label"] for r in rows]); grp = np.array([r["group"] for r in rows])
src = np.array([r["source"] for r in rows])


def clf(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def pick_C(Xs, ys, gs):
    best = None
    for C in CS:
        p = np.zeros(len(ys))
        for tr, te in GroupKFold(5).split(Xs, ys, gs):
            p[te] = clf(C).fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
        a = roc_auc_score(ys, p)
        if best is None or a > best[1]:
            best = (C, a)
    return best


# P5: leave-one-source-out
loso = {}
for s in ("rimone", "hygd"):
    tr, te = src != s, src == s
    C, _ = pick_C(X[tr], y[tr], grp[tr])
    loso[s] = roc_auc_score(y[te], clf(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
C_all, auc_inner = pick_C(X, y, grp)
gate = clf(C_all).fit(X, y)

# PAPILA
rep = json.load(open(f"{REPO}/decoder/results/auto/papila_external_md_eval_grapemd_p1disc_denoise_hfa.json"))
pe = rep["per_eye"]
recs = json.load(open(f"{REPO}/data/external/papila_records.json"))
assert [r["eye_id"] for r in recs] == pe["eye_id"], "PAPILA feature order != report order"
pP = gate.predict_proba(np.load(f"{FE}/frozen_papila_full.npy"))[:, 1]
md0, mdt, lab = np.array(pe["pred_md"]), np.array(pe["true_md"]), np.array(pe["label"])
md1 = pP * md0
hs, gl = lab != "glaucoma", lab == "glaucoma"
b0, b1 = np.mean(md0[hs] - mdt[hs]), np.mean(md1[hs] - mdt[hs])
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
auc0 = roc_auc_score(gl, -md0); auc1 = roc_auc_score(gl, -md1)

# GRAPE pointwise
coeffs, age_of = NORM.load(), PMS.grape_age_lookup()
VP, VT, AG = [], [], []
for f in range(5):
    d = np.load(f"{REPO}/decoder/results/auto/oof_cache_notta/p1disc_denoise_hfa_f{f}.npz")
    for rr, vp, vt in zip(json.load(open(f"{REPO}/decoder/results/cv_long_hfa/fold{f}_val.json")), d["vp"], d["vt"]):
        VP.append(vp); VT.append(vt); AG.append(age_of(int(rr["PatientID"]), rr["Laterality"], int(rr["VisitNumber"])))
VP, VT, AG = map(np.asarray, (VP, VT, AG))
pG = gate.predict_proba(np.load(f"{FE}/frozen_grape_full.npy"))[:, 1]
assert len(pG) == len(VP)
NF = NORM.normal52(AG, coeffs)
VG = pG[:, None] * VP + (1 - pG[:, None]) * NF
mae0, mae1 = np.abs(VP - VT).mean(), np.abs(VG - VT).mean()

res = dict(
    gate=dict(C=float(C_all), inner_cv_auc=float(auc_inner), loso_auc=loso, loso_mean=float(np.mean(list(loso.values())))),
    P1=dict(bias_ungated=float(b0), bias_gated=float(b1), reduction=float(1 - abs(b1) / abs(b0)), pass_=bool(abs(b1) <= 0.5 * abs(b0))),
    P2=dict(r_all=(r(md0, mdt), r(md1, mdt)), r_glaucoma=(r(md0[gl], mdt[gl]), r(md1[gl], mdt[gl])),
            pass_=bool(r(md1, mdt) >= 0.745 and r(md1[gl], mdt[gl]) >= 0.746)),
    P3=dict(auc=(float(auc0), float(auc1)), pass_=bool(auc1 >= 0.78)),
    P4=dict(grape_mae=(float(mae0), float(mae1)), pass_=bool(mae1 <= mae0 + 0.05)),
    P5=dict(loso_mean=float(np.mean(list(loso.values()))), pass_=bool(np.mean(list(loso.values())) >= 0.80)),
    extra=dict(papila_md_mae=(float(np.abs(md0 - mdt).mean()), float(np.abs(md1 - mdt).mean())),
               per_label={L: dict(n=int((lab == L).sum()), p_mean=float(pP[lab == L].mean()),
                                  pred_ungated=float(md0[lab == L].mean()), pred_gated=float(md1[lab == L].mean()),
                                  measured=float(mdt[lab == L].mean())) for L in ("healthy", "suspect", "glaucoma")},
               papila_auc_gate_p=float(roc_auc_score(gl, pP)),
               grape_p=dict(mean=float(pG.mean()), p10=float(np.percentile(pG, 10)), frac_below_0_5=float((pG < 0.5).mean())),
               papila_max_pred=(float(md0.max()), float(md1.max()))),
)
res["ALL_PASS"] = all(res[k]["pass_"] for k in ("P1", "P2", "P3", "P4", "P5"))
json.dump(res, open(f"{G}/gate_result.json", "w"), indent=2)
np.savez(f"{G}/gate_preds.npz", pP=pP, md0=md0, md1=md1, mdt=mdt, lab=lab, pG=pG)
print(json.dumps(res, indent=1))
