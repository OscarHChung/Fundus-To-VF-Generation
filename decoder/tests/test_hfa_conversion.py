"""Octopus -> Humphrey (HFA) unit conversion for the HFA-unit experiment (decoder/db_scale.py).

Proves (1) g1_to_hvf adds OCTOPUS_TO_HFA_DB to every real sensitivity and never to the masked
sentinel, (2) the Theil-Sen denoised target is shift-equivariant, so build-time conversion equals
converting the finished targets, (3) VF_DB_OFFSET unset leaves every absolute-dB constant at its
reported-model value and VF_DB_OFFSET=3.98 moves each by exactly that amount, and (4) data and
checkpoints of the other scale are refused.

Run:  python -m pytest decoder/tests/test_hfa_conversion.py -q
"""
import os, sys, subprocess
import numpy as np
import pytest

DECODER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.abspath(os.path.join(DECODER, "..", "scripts"))
sys.path.insert(0, DECODER)
sys.path.insert(0, SCRIPTS)
import build_longitudinal_grape as BL
import vf_test_converter as C
import db_scale

C_DB = C.OCTOPUS_TO_HFA_DB


def test_constant_is_the_stimulus_reference_ratio():
    assert C_DB == pytest.approx(3.9794, abs=1e-4)
    assert db_scale.OCTOPUS_TO_HFA_DB == C_DB      # VF_DB_OFFSET=hfa matches the build exactly


def test_g1_to_hvf_shifts_real_cells_only():
    rng = np.random.default_rng(0)
    for lat in ("OD", "OS"):
        g1 = rng.integers(-1, 36, size=61).astype(float)
        raw = np.asarray(C.g1_to_hvf(g1, lat))
        hfa = np.asarray(C.g1_to_hvf(g1, lat, C_DB))
        real = raw < 99.0
        assert real.sum() == 52 and np.array_equal(real, hfa < 99.0)
        assert np.all(hfa[~real] == 100.0)
        assert np.allclose(hfa[real] - raw[real], C_DB, atol=1e-12)
        assert np.array_equal(np.asarray(C.g1_to_hvf(g1, lat, 0.0)), raw)


def test_denoised_target_is_shift_equivariant():
    rng = np.random.default_rng(1)
    g1s = [rng.integers(-1, 36, size=61).astype(float) for _ in range(4)]
    for off in (0.0, C_DB):
        visits = [{"visit": i + 1, "interval": 0.7 * i, "hvf": C.g1_to_hvf(g, "OD", off)}
                  for i, g in enumerate(g1s)]
        out = np.asarray(BL.compute_hvf_denoised(visits, 3))
        if off == 0.0:
            base = out
    real = base < 99.0
    assert np.allclose(out[real] - base[real], C_DB, atol=1e-9)
    assert np.array_equal(out[~real], base[~real])


def _constants(env_offset):
    """Absolute-dB constants as seen by a fresh interpreter (module constants read the env)."""
    env = dict(os.environ)
    env.pop("VF_DB_OFFSET", None)
    if env_offset is not None:
        env["VF_DB_OFFSET"] = str(env_offset)
    code = "import garway_heath_weighting as G, db_scale as S; print(S.DB_OFFSET, G.FLOOR_DB)"
    out = subprocess.run([sys.executable, "-c", code], cwd=DECODER, env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    return [float(x) for x in out]


def test_offset_defaults_to_reported_model_and_moves_floor():
    assert _constants(None) == [0.0, 12.0]
    off, floor = _constants("hfa")
    assert off == C_DB and floor == pytest.approx(12.0 + C_DB)


def test_training_constants_are_offset_expressions():
    # training.py imports RETFound at module load, so assert on the source expressions instead.
    src = open(os.path.join(DECODER, "training.py")).read()
    for line in ("PROJ_INIT_BIAS = 18.0 + DB_OFFSET", "MAX_DB         = 35.0 + DB_OFFSET",
                 "OUTLIER_CLIP_RANGE = (0 + DB_OFFSET, 35 + DB_OFFSET)",
                 "torch.clamp(hvf_tensor, *OUTLIER_CLIP_RANGE)",
                 "pred < 0.1 + DB_OFFSET", "check_records(self.data, json_path)"):
        assert line in src, line
    assert "torch.clamp(hvf_tensor, 0.0, 35.0)" not in src


def test_scale_mixing_is_refused(monkeypatch):
    monkeypatch.setattr(db_scale, "DB_OFFSET", 0.0)
    db_scale.check_records([{"hvf": []}])
    db_scale.check_ckpt({})
    with pytest.raises(ValueError):
        db_scale.check_records([{"db_offset": C_DB}])
    with pytest.raises(ValueError):
        db_scale.check_ckpt({"db_offset": C_DB})
    monkeypatch.setattr(db_scale, "DB_OFFSET", C_DB)
    db_scale.check_records([{"db_offset": C_DB}])
    with pytest.raises(ValueError):
        db_scale.check_records([{"hvf": []}])


def test_composition_td_staging_needs_humphrey_scale():
    import composition_report as CR
    vt = [np.full(52, 30.0), np.full(52, 18.0), np.full(52, 10.0)]
    assert list(CR.eye_stages(vt, [{}] * 3, 'sens', 0.0)) == ['mild', 'moderate', 'severe']
    with pytest.raises(SystemExit):
        CR.eye_stages(vt, [{}] * 3, 'td', 0.0)        # Octopus values vs a Humphrey normative
