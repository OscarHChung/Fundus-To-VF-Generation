"""Matched-composition / comparator report (design §3.1, §6.5 rule 6) — the publication floor.

Native pooled MAE does not clear 4.0, so the honest headline is the composition-adjusted
comparison: our fundus-only model vs the 31,443-photograph comparator (TDV-Net) at MATCHED
case-mix. Pooled MAE is not comparable across cohorts with different severity mixes; this
recomputes both models under each other's composition, from OUR pooled OOF (no training).

Park et al., Graefes Arch Clin Exp Ophthalmol 2026 (PMID 41790193, open access at PMC13342117):

  * Stage errors (their Table 2): 3.09 / 5.66 / 9.15 dB, pooled 3.91.
  * Stage DEFINITION (their Methods): the eye's **average total deviation**, boundaries at
    -6 and -12 dB. Stages are therefore assigned PER EYE, so the comparable strata on our side
    are the per-eye ones (each field graded on its own mean sensitivity, all its locations
    counted in that band), NOT the point-level ones.
  * Composition (their Table 1, test set): 4,956 normal/mild + 795 moderate + 685 severe
    = 6,436 photographs. It is reported; it does not need to be inferred.

An earlier version of this script inferred their composition by solving
`sum_k w_k * e_k = 3.91` over a grid. That inference is invalid: their pooled 3.91 dB is
reported over a smaller image set (1,899) than the union of their three stage groups
(1,631 + 343 + 276 = 2,250), which the paper itself notes, so the pooled value is not the
composition-weighted average of the stage errors. Their reported composition does not lie on
that solved line either. Use the reported numbers.

  python decoder/composition_report.py --tag p1disc_denoise

`--staging td` grades each eye on its average total deviation (mean sensitivity minus the
UWHVF 24-2 age-normative, decoder/normative_242.py) at their -6 / -12 dB cuts instead of the
>=22 / 15-22 / <15 dB mean-sensitivity proxy. TD needs Humphrey-referenced values, so it is
refused on the raw Octopus-referenced data unless `--shift` (added to predictions AND truths,
MAE-invariant) brings it there:

  python decoder/composition_report.py --tag p1disc_denoise_hfa --cv-dir decoder/results/cv_long_hfa --staging td
  python decoder/composition_report.py --tag p1disc_denoise --staging td --shift 3.98
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AUTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "auto")
CV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cv_long")

TDV = {'mild': 3.09, 'moderate': 5.66, 'severe': 9.15, 'pooled': 3.91}
TDV_COUNTS = {'mild': 4956, 'moderate': 795, 'severe': 685}          # their Table 1, test set
TDV_COMP = {k: v / sum(TDV_COUNTS.values()) for k, v in TDV_COUNTS.items()}
BANDS = [('severe', -1e9, 15), ('moderate', 15, 22), ('mild', 22, 1e9)]
KEYS = ('mild', 'moderate', 'severe')


def load(tag, cache_dir, cv_dir=CV_DIR, shift=0.0):
    vp, vt, pid, recs = [], [], [], []
    for f in range(5):
        d = np.load(os.path.join(cache_dir, f"{tag}_f{f}.npz"))
        items = json.load(open(os.path.join(cv_dir, f"fold{f}_val.json")))
        if len(items) != d['vp'].shape[0]:
            raise ValueError(f"{tag} fold{f}: {d['vp'].shape[0]} preds vs {len(items)} val records — "
                             f"row alignment broken (PatientID attach would be wrong)")
        for i in range(d['vp'].shape[0]):
            vp.append(d['vp'][i] + shift); vt.append(d['vt'][i] + shift)
            pid.append(int(items[i].get('PatientID', -1))); recs.append(items[i])
    return vp, vt, np.array(pid), recs


def eye_stages(vt, recs, staging, db_offset):
    """Per-eye stage labels: 'sens' = mean measured sensitivity >=22 / 15-22 / <15 dB;
    'td' = average total deviation >= -6 / -12..-6 / < -12 dB (Park et al.'s cuts)."""
    ms = np.array([np.nanmean(t) for t in vt])
    if staging == 'sens':
        score, cuts = ms, (15, 22)
    else:
        if db_offset == 0.0:
            raise SystemExit("--staging td needs Humphrey-referenced values: these are raw "
                             "Octopus-referenced (pass --shift 3.98 or use the _hfa tag/cv-dir)")
        import normative_242 as NORM
        from papila_md_scatter import grape_age_lookup
        coeffs, age_of = NORM.load(), grape_age_lookup()
        score = np.array([m - NORM.normal_mean(age_of(int(r['PatientID']), r['Laterality'],
                                                      int(r['VisitNumber'])), coeffs)
                          for m, r in zip(ms, recs)])
        cuts = (-12, -6)
    return np.where(score >= cuts[1], 'mild', np.where(score >= cuts[0], 'moderate', 'severe'))


def point_strata(vp, vt):
    """Point-level: pooled abs-err and composition by each point's own true sensitivity."""
    P = np.concatenate([p[~np.isnan(t)] for p, t in zip(vp, vt)])
    T = np.concatenate([t[~np.isnan(t)] for t in vt])
    ae = np.abs(P - T)
    out = {}
    for name, lo, hi in BANDS:
        m = (T >= lo) & (T < hi)
        out[name] = {'mae': float(ae[m].mean()), 'frac': float(m.mean()), 'n': int(m.sum())}
    return out, float(ae.mean())


def eye_strata(vp, vt, stages, idx=None):
    """Per-eye level (Park et al.'s convention): each FIELD graded once (see eye_stages);
    every location of that field counts toward the field's band."""
    idx = range(len(vp)) if idx is None else idx
    acc = {k: [] for k in KEYS}
    for i in idx:
        t = vt[i]; m = ~np.isnan(t)
        k = stages[i]
        acc[k].append(np.abs(vp[i][m] - t[m]))
    out = {}
    for k in KEYS:
        a = np.concatenate(acc[k]) if acc[k] else np.array([np.nan])
        out[k] = {'mae': float(np.mean(a)), 'n': int(a.size)}
    tot = sum(out[k]['n'] for k in KEYS)
    for k in KEYS:
        out[k]['frac'] = out[k]['n'] / tot
    return out


def pooled_under(strata_mae, comp):
    return sum(comp[k] * strata_mae[k] for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='p1disc_denoise')
    ap.add_argument('--cache-dir', default=os.path.join(AUTO, 'oof_cache_notta'))
    ap.add_argument('--boot', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cv-dir', default=CV_DIR, help='fold files row-aligned with the cache')
    ap.add_argument('--staging', choices=('sens', 'td'), default='sens',
                    help="per-eye stage: mean sensitivity 22/15 dB (default) or average TD -6/-12 dB")
    ap.add_argument('--shift', type=float, default=0.0,
                    help='dB added to predictions and truths (e.g. 3.98 Octopus->Humphrey)')
    a = ap.parse_args()

    vp, vt, pid, recs = load(a.tag, a.cache_dir, a.cv_dir, a.shift)
    db_offset = float(recs[0].get('db_offset', 0.0)) + a.shift
    stages = eye_stages(vt, recs, a.staging, db_offset)
    ps, pooled = point_strata(vp, vt)
    es = eye_strata(vp, vt, stages)
    our_eye_mae = {k: es[k]['mae'] for k in KEYS}
    our_eye_comp = {k: es[k]['frac'] for k in KEYS}

    print("=" * 96)
    print(f"MATCHED-COMPOSITION REPORT — {a.tag}   (comparator: Park et al. 2026, PMC13342117)")
    print(f"per-eye staging: {'average total deviation -6/-12 dB' if a.staging == 'td' else 'mean sensitivity 22/15 dB'}"
          f" | scale offset vs Octopus {db_offset:+.2f} dB")
    print("-" * 96)
    print("PER-EYE strata — the convention that matches theirs (they stage each eye on its "
          "average total deviation)")
    print(f"{'stage':<12}{'our MAE':>9}{'our share':>11}   {'their MAE':>10}{'their share':>13}   {'delta':>8}")
    for k in KEYS:
        print(f"{k:<12}{our_eye_mae[k]:>9.3f}{100*our_eye_comp[k]:>10.1f}%   {TDV[k]:>10.2f}"
              f"{100*TDV_COMP[k]:>12.1f}%   {our_eye_mae[k]-TDV[k]:>+8.2f}")
    print(f"{'pooled':<12}{pooled:>9.3f}{'':>11}   {TDV['pooled']:>10.2f}")
    print("-" * 96)
    print("POINT-level strata (each location graded on its own sensitivity) — reported alongside")
    for k in KEYS:
        print(f"  {k:<10}{ps[k]['mae']:>9.3f}{100*ps[k]['frac']:>10.1f}%")

    ours_at_theirs = pooled_under(our_eye_mae, TDV_COMP)
    theirs_at_ours = pooled_under(TDV, our_eye_comp)
    print("-" * 96)
    print(f"ours at THEIR reported composition   {ours_at_theirs:.3f} dB   vs their {TDV['pooled']:.2f}")
    print(f"theirs at OUR composition            {theirs_at_ours:.3f} dB   vs our  {pooled:.3f}")
    print(f"their stage errors under their own reported composition -> "
          f"{pooled_under(TDV, TDV_COMP):.3f} dB, not the {TDV['pooled']:.2f} they report "
          f"(their pooled covers a different image set)")

    # --- patient-clustered bootstrap ---
    uniq = np.unique(pid); by = {p: np.where(pid == p)[0] for p in uniq}
    aes = [np.abs(vp[i] - vt[i])[~np.isnan(vt[i])] for i in range(len(vp))]
    rng = np.random.default_rng(a.seed)
    b_native, b_ours_at_theirs, b_theirs_at_ours = [], [], []
    for _ in range(a.boot):
        idx = np.concatenate([by[p] for p in rng.choice(uniq, uniq.size, True)])
        b_native.append(np.concatenate([aes[i] for i in idx]).mean())
        e = eye_strata(vp, vt, stages, idx)
        if any(np.isnan(e[k]['mae']) for k in KEYS):
            continue
        b_ours_at_theirs.append(pooled_under({k: e[k]['mae'] for k in KEYS}, TDV_COMP))
        b_theirs_at_ours.append(pooled_under(TDV, {k: e[k]['frac'] for k in KEYS}))
    def ci(v):
        v = np.asarray(v); return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    lo, hi = ci(b_native); lo1, hi1 = ci(b_ours_at_theirs); lo2, hi2 = ci(b_theirs_at_ours)
    print("-" * 96)
    print(f"native pooled MAE {pooled:.3f}  patient-bootstrap 95% CI [{lo:.3f}, {hi:.3f}] "
          f"({len(uniq)} patients)")
    print(f"  §6.5-rule-5 native <4.0 claim: {'ALLOWED' if hi < 4.0 else 'NOT allowed (CI upper >= 4.0)'}")
    print(f"  ours at their composition   {ours_at_theirs:.2f}  95% CI [{lo1:.2f}, {hi1:.2f}]  vs 3.91")
    print(f"  theirs at our composition   {theirs_at_ours:.2f}  95% CI [{lo2:.2f}, {hi2:.2f}]  vs {pooled:.2f}")
    print("=" * 96)

    out = f"composition_{a.tag}.json" if (a.staging, a.shift) == ('sens', 0.0) else \
        f"composition_{a.tag}_{a.staging}{'_shift%.2f' % a.shift if a.shift else ''}.json"
    extra = {} if out == f"composition_{a.tag}.json" else {'staging': a.staging, 'shift': a.shift}
    json.dump({'tag': a.tag, **extra, 'pooled': pooled, 'ci': [lo, hi],
               'our_eye_mae': our_eye_mae, 'our_eye_comp': our_eye_comp,
               'our_point_mae': {k: ps[k]['mae'] for k in KEYS},
               'our_point_comp': {k: ps[k]['frac'] for k in KEYS},
               'park_stage_mae': {k: TDV[k] for k in KEYS}, 'park_comp': TDV_COMP,
               'ours_at_their_composition': [ours_at_theirs, lo1, hi1],
               'theirs_at_our_composition': [theirs_at_ours, lo2, hi2]},
              open(os.path.join(AUTO, out), 'w'), indent=2, default=float)


if __name__ == "__main__":
    main()
