"""Decibel reference of the VF data a run trains/evaluates on (Octopus-referenced vs Humphrey).

GRAPE ships raw Octopus G1 sensitivities (0 dB = 4,000 asb); Humphrey's 0 dB is 10,000 asb, so
the same eye reads 10*log10(10000/4000) = 3.98 dB higher on the Humphrey ruler
(scripts/vf_test_converter.OCTOPUS_TO_HFA_DB). The reported model trained on the raw Octopus
values (offset 0). The HFA-unit experiment converts the data at build time
(`build_longitudinal_grape.py --hfa`, `scripts/build_hfa_folds.py`) and runs with
VF_DB_OFFSET=hfa, which moves every ABSOLUTE-dB constant in the training/eval code (clip
range, value-weight ceiling, deep-floor threshold, output init) by the same amount, so the
recipe is unchanged up to the ruler. Unset (default 0.0) = byte-identical to the reported model.

Converted records carry "db_offset"; `check_records` refuses to mix scales.
"""
import math
import os

# Same expression as scripts/vf_test_converter.OCTOPUS_TO_HFA_DB (asserted equal in the tests).
OCTOPUS_TO_HFA_DB = float(10.0 * math.log10(10000.0 / 4000.0))
_env = os.environ.get("VF_DB_OFFSET", "0.0")
DB_OFFSET = OCTOPUS_TO_HFA_DB if _env.lower() == "hfa" else float(_env)   # VF_DB_OFFSET=hfa


def record_offset(rec):
    return float(rec.get("db_offset", 0.0))


def check_records(records, source="records"):
    """Raise unless every record's db_offset equals the run's DB_OFFSET."""
    bad = {record_offset(r) for r in records} - {DB_OFFSET}
    if bad:
        raise ValueError(f"{source}: data db_offset {sorted(bad)} != VF_DB_OFFSET={DB_OFFSET} "
                         f"(Octopus- vs Humphrey-referenced data mixed; set VF_DB_OFFSET to match)")


def check_ckpt(ckpt, source="checkpoint"):
    off = float(ckpt.get("db_offset", 0.0))
    if off != DB_OFFSET:
        raise ValueError(f"{source}: trained at db_offset={off} but VF_DB_OFFSET={DB_OFFSET}")
