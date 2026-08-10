"""The 24-2 age-normative hill of vision, reconstructed from UWHVF.

UWHVF ships both the raw sensitivity field (`hvf`) and its total deviation (`td`) for every
exam, so the normative value the device subtracted is recovered exactly as `normal = hvf - td`.
Pooling that over all UWHVF exams and fitting `normal = a*age + b` per location gives a
deterministic, per-location, age-dependent 24-2 normative (per-cell residual < 0.01 dB -- the
device's own normative IS linear in age, so this is a recovery, not a model).

    TD(x)   = sensitivity(x) - normal(age, x)     [per point]
    MD(eye) = mean_x TD(x)                        [per eye; unweighted approximation of HFA's
                                                   variance-weighted MD]

This is the same reconstruction `decoder/td_report.py` performs inline; it was lifted here so the
external-cohort MD figure (`decoder/papila_md_scatter.py`) uses one shared normative rather than a
second copy. The 52-vectors are in OD/OS query order, matching every other 52-vector in this repo.

The fit is cached to decoder/results/auto/normative_242.npz (UWHVF is a 50 MB JSON; the fit takes
~20 s, the cache load ~1 ms). Delete that file to force a rebuild.

    python decoder/normative_242.py      # rebuild + print a summary
"""
import json
import os

import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
UWHVF_JSON  = os.path.join(REPO_ROOT, "data", "vf_tests", "uwhvf_vf_tests.json")
CACHE_NPZ   = os.path.join(CURRENT_DIR, "results", "auto", "normative_242.npz")

# 24-2 mask, OD/right eye (inlined from diagnostics.py so this module stays torch-free).
mask_OD = np.array([
    [False, False, False, True,  True,  True,  True,  False, False],
    [False, False, True,  True,  True,  True,  True,  True,  False],
    [False, True,  True,  True,  True,  True,  True,  True,  True ],
    [True,  True,  True,  True,  True,  True,  True,  False, True ],
    [True,  True,  True,  True,  True,  True,  True,  False, True ],
    [False, True,  True,  True,  True,  True,  True,  True,  True ],
    [False, False, True,  True,  True,  True,  True,  True,  False],
    [False, False, False, True,  True,  True,  True,  False, False]], dtype=bool)
VALID_OD = [i for i, v in enumerate(mask_OD.flatten()) if v]     # 52 flat-grid indices, query order


def _fit_from_uwhvf():
    """Return (a_slot, b_slot, resid) -- per-location age slope / intercept / fit residual."""
    uw = json.load(open(UWHVF_JSON))
    acc_age = {c: [] for c in VALID_OD}
    acc_nrm = {c: [] for c in VALID_OD}
    for _pid, rec in uw["data"].items():
        for side in ("L", "R"):
            for v in rec.get(side, []) or []:
                age = v["age"]
                hvf = np.asarray(v["hvf"], float).flatten()
                td  = np.asarray(v["td"],  float).flatten()
                for c in VALID_OD:
                    h, t = hvf[c], td[c]
                    if h < 90 and abs(t) < 90:          # skip blind-spot placeholder / masked
                        acc_age[c].append(age)
                        acc_nrm[c].append(h - t)
    a_slot = np.zeros(52)
    b_slot = np.zeros(52)
    resid  = np.zeros(52)
    for j, c in enumerate(VALID_OD):
        A = np.asarray(acc_age[c], float)
        N = np.asarray(acc_nrm[c], float)
        a, b = np.polyfit(A, N, 1)
        a_slot[j], b_slot[j] = a, b
        resid[j] = float(np.std(N - (a * A + b)))
    return a_slot, b_slot, resid


def load(rebuild=False):
    """(a_slot, b_slot) 52-vectors in query order, from cache when available."""
    if not rebuild and os.path.exists(CACHE_NPZ):
        z = np.load(CACHE_NPZ)
        return z["a_slot"], z["b_slot"]
    a_slot, b_slot, resid = _fit_from_uwhvf()
    os.makedirs(os.path.dirname(CACHE_NPZ), exist_ok=True)
    np.savez(CACHE_NPZ, a_slot=a_slot, b_slot=b_slot, resid=resid)
    return a_slot, b_slot


def normal52(age, coeffs=None):
    """Age-adjusted normative sensitivity at each of the 52 analyzed 24-2 locations (dB)."""
    a_slot, b_slot = coeffs if coeffs is not None else load()
    age = np.asarray(age, float)
    return a_slot * age[..., None] + b_slot if age.ndim else a_slot * age + b_slot


def normal_mean(age, coeffs=None):
    """Mean normative sensitivity over the 52 analyzed locations -- the zero point of MD."""
    a_slot, b_slot = coeffs if coeffs is not None else load()
    return np.asarray(age, float) * float(a_slot.mean()) + float(b_slot.mean())


def md_from_mean_sensitivity(mean_sens, age, coeffs=None):
    """MD = mean_x[sensitivity(x) - normal(age, x)] = mean sensitivity - mean normative.

    Exact for a whole-field mean: subtracting a per-location normative and then averaging equals
    subtracting the averaged normative, so a per-eye MD needs only the eye's mean sensitivity.
    """
    return np.asarray(mean_sens, float) - normal_mean(age, coeffs)


if __name__ == "__main__":
    a_slot, b_slot, resid = _fit_from_uwhvf()
    os.makedirs(os.path.dirname(CACHE_NPZ), exist_ok=True)
    np.savez(CACHE_NPZ, a_slot=a_slot, b_slot=b_slot, resid=resid)
    print(f"wrote {CACHE_NPZ}")
    print(f"  per-location age-fit residual: mean {resid.mean():.4f} dB, max {resid.max():.4f} dB")
    print(f"  normal@age50 across 52 pts: {np.min(a_slot*50+b_slot):.1f}..{np.max(a_slot*50+b_slot):.1f} dB"
          f"  (mean {np.mean(a_slot*50+b_slot):.2f})")
    print(f"  age slope: mean {a_slot.mean():.4f} dB/yr")
    for age in (40, 60, 80):
        print(f"  mean normative @ age {age}: {normal_mean(age, (a_slot, b_slot)):.2f} dB")
