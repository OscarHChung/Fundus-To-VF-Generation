"""Humphrey-referenced copy of the FROZEN per-patient folds (decoder/results/cv_long ->
decoder/results/cv_long_hfa) for the HFA-unit experiment (see decoder/db_scale.py).

Never re-splits: every fold file keeps the exact records and order of cv_long; only the VF values
are taken from data/vf_tests/grape_longitudinal_hfa.json (built by
`build_longitudinal_grape.py --hfa`), joined by PatientID_Laterality_VisitNumber. Asserts that
the cv_long record equals the current Octopus build and that the HFA record differs from it by
exactly OCTOPUS_TO_HFA_DB on every real sensitivity and in nothing else.

  python scripts/build_longitudinal_grape.py --hfa && python scripts/build_hfa_folds.py
"""
import os, json
import numpy as np
import build_longitudinal_grape as BL
import vf_test_converter as C

CV = os.path.join(BL.ROOT, "decoder", "results", "cv_long")
CV_HFA = os.path.join(BL.ROOT, "decoder", "results", "cv_long_hfa")
VF_KEYS = ("hvf", "prior_hvf", "hvf_denoised", "mean_db")
MASK = 99.0


def _key(r):
    return f"{int(r['PatientID'])}_{r['Laterality']}_{int(r['VisitNumber'])}"


def _check_shift(raw, hfa, what):
    if raw is None or hfa is None:
        assert raw is None and hfa is None, what
        return
    a, b = np.asarray(raw, float), np.asarray(hfa, float)
    real = a < MASK
    assert np.array_equal(real, b < MASK), f"{what}: mask changed"
    assert np.array_equal(a[~real], b[~real]), f"{what}: masked sentinel shifted"
    assert np.allclose(b[real] - a[real], C.OCTOPUS_TO_HFA_DB, atol=1e-9), f"{what}: not a pure shift"


def main():
    raw = {_key(r): r for r in json.load(open(BL.OUT))}
    hfa = {_key(r): r for r in json.load(open(BL.OUT_HFA))}
    os.makedirs(CV_HFA, exist_ok=True)
    for name in sorted(os.listdir(CV)):
        if not name.endswith(".json"):
            continue
        out = []
        for r in json.load(open(os.path.join(CV, name))):
            k = _key(r)
            assert raw[k]["hvf"] == r["hvf"] and raw[k]["prior_hvf"] == r["prior_hvf"], \
                f"{name} {k}: frozen fold differs from the current Octopus build"
            h = hfa[k]
            for f in VF_KEYS:
                _check_shift(raw[k].get(f), h.get(f), f"{name} {k} {f}")
            for f in set(raw[k]) - set(VF_KEYS):
                assert raw[k][f] == h[f], f"{name} {k} {f}: non-VF field changed"
            rec = dict(r)
            rec.update({f: h[f] for f in ("hvf", "prior_hvf", "mean_db") if f in r})
            rec["db_offset"] = h["db_offset"]
            out.append(rec)
        json.dump(out, open(os.path.join(CV_HFA, name), "w"), indent=2)
        print(f"{name}: {len(out)} records -> {os.path.join(CV_HFA, name)}")


if __name__ == "__main__":
    main()
