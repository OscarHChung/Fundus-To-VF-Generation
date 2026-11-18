"""Figure 1 — G1-to-24-2 visual field mapping, rebuilt at publication resolution.

The manuscript's original Figure 1 exists only as a 875x410 JPEG embedded in
`paper/Fundus2VF Paper Draft.pdf` (117 dpi at full page width — unusable for print). It is
regenerated here from the two things the repo already holds:

  * the G1 and 24-2 degree coordinates + the KD-tree assignment  (scripts/vf_test_converter.py)
  * one GRAPE eye's raw 61-column G1 field                        (data/vf_tests/grape_data.xlsx)

so the figure is reproducible rather than hand-drawn, and can be emitted at any resolution.

  python decoder/make_figure1_mapping.py                  # -> decoder/results/auto/fig1_mapping.png

Defaults to patient 110, a RIGHT eye (OD) — the manuscript legend reads "An example right eye
(OD)". It was chosen because it has the largest superior/inferior hemifield asymmetry among GRAPE
OD baselines (superior mean 12.3 dB vs inferior 26.9 dB): a dense superior arcuate scotoma with a
nasal step over an intact inferior field. A localized defect like this shows that the KD-tree remap
keeps WHERE the damage is, which a near-normal field (the earlier default, patient 40) could not.
The pre-revision draft figure showed patient 40 OS; pass `--patient 40 --eye OS` to reproduce it.

The figure is authored at its final print width (190 mm, Elsevier double-column) with point sizes
set to what they should measure on paper, so no rescaling happens at submission time and every
label clears the 7 pt minimum.
"""
import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO = os.path.join(BASE, "decoder", "results", "auto")
sys.path.insert(0, os.path.join(BASE, "scripts"))

from vf_test_converter import (  # noqa: E402
    G1_LOCATIONS_RIGHT, G1_LOCATIONS_LEFT,
    VF24_2_RIGHT, VF24_2_LEFT,
    mask_OD, mask_OS, spiral_order, g1_to_hvf,
)

# Print geometry. 190 mm is Elsevier's double-column (full text width); the figure is built at
# that size so a 8 pt label is an 8 pt label on the page.
WIDTH_MM = 190.0
WIDTH_IN = WIDTH_MM / 25.4
HEIGHT_IN = WIDTH_IN * 0.46

F_TITLE, F_AXIS, F_TICK, F_CBAR = 9.0, 8.0, 7.5, 8.0

VMIN, VMAX = 0.0, 30.0
CMAP = "inferno"          # same ramp as Figures 3 and 5, so dB reads identically across the paper


def load_g1_field(patient_id, eye):
    """Return the eye's raw 61-value G1 field from the GRAPE Baseline sheet.

    Column layout is fixed by `_convert_baseline()` in scripts/vf_test_converter.py: patient id
    first, laterality second, the 61 G1 sensitivities last.
    """
    import pandas as pd
    xlsx = os.path.join(BASE, "data", "vf_tests", "grape_data.xlsx")
    grape = pd.read_excel(xlsx, sheet_name="Baseline")
    pids = grape.iloc[:, 0].values
    lats = grape.iloc[:, 1].values
    vals = grape.iloc[:, -61:].values

    for i, pid in enumerate(pids):
        if pd.isna(pid):
            continue
        if int(pid) == int(patient_id) and str(lats[i]).strip().upper() == eye:
            return np.asarray(vals[i], dtype=float)
    raise SystemExit(f"patient {patient_id} {eye} not found in the Baseline sheet")


def g1_points_and_values(g1_61, eye):
    """Drop the two blind-spot columns and reorder into G1_LOCATIONS order (as g1_to_hvf does)."""
    keep = np.ones(g1_61.shape[0], dtype=bool)
    keep[21] = False
    keep[32] = False
    v = g1_61[keep][spiral_order(eye)]
    pts = G1_LOCATIONS_RIGHT if eye == "OD" else G1_LOCATIONS_LEFT
    return pts, v


def draw(patient_id, eye, out):
    g1_61 = load_g1_field(patient_id, eye)
    pts, vals = g1_points_and_values(g1_61, eye)
    grid = np.asarray(g1_to_hvf(g1_61, eye), dtype=float)
    mask = mask_OD if eye == "OD" else mask_OS
    v24 = VF24_2_RIGHT if eye == "OD" else VF24_2_LEFT

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, HEIGHT_IN))

    # ---- left: the native Octopus G1 sampling pattern -------------------------------------
    ax = axes[0]
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=vals, cmap=CMAP, vmin=VMIN, vmax=VMAX,
                    s=54, edgecolors="#333333", linewidths=0.6, zorder=3)
    ax.set_title(f"Octopus G1 — {len(pts)} locations", fontsize=F_TITLE, pad=6)
    _degree_axes(ax)
    _colorbar(fig, ax, sc)

    # ---- right: the same field on the Humphrey 24-2 lattice --------------------------------
    ax = axes[1]
    shown = np.ma.masked_where(~mask, np.where(mask, grid, np.nan))
    # extent puts cell centres on the true 24-2 degree coordinates: columns step 6 deg from
    # -27..+27 (OD) and rows step 6 deg from +21..-21, so the two panels share one degree scale.
    x0, x1 = v24[:, 0].min(), v24[:, 0].max()
    im = ax.imshow(shown, cmap=CMAP, vmin=VMIN, vmax=VMAX,
                   extent=[x0 - 3, x1 + 3, -24, 24], origin="upper",
                   interpolation="nearest", zorder=2)
    ax.set_title("Humphrey 24-2 — 52 analyzed locations", fontsize=F_TITLE, pad=6)
    _degree_axes(ax)
    _colorbar(fig, ax, im)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}  ({eye}, patient {patient_id}, {WIDTH_MM:.0f} mm wide)")


def _degree_axes(ax):
    ax.set_xlabel("Degrees From Fixation", fontsize=F_AXIS, labelpad=3)
    ax.set_ylabel("Degrees From Fixation", fontsize=F_AXIS, labelpad=3)
    ax.set_xlim(-30, 30)
    ax.set_ylim(-30, 30)
    ax.set_aspect("equal")
    ax.set_xticks([-24, -12, 0, 12, 24])
    ax.set_yticks([-24, -12, 0, 12, 24])
    ax.tick_params(labelsize=F_TICK, length=2.5, width=0.7, colors="#444444")
    ax.grid(color="#e2e2e2", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
        ax.spines[s].set_linewidth(0.7)


def _colorbar(fig, ax, artist):
    cb = fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Visual Field Sensitivity (dB)", fontsize=F_CBAR, labelpad=4)
    cb.ax.tick_params(labelsize=F_TICK, length=2.5, width=0.7)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#999999")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", type=int, default=110,
                    help="110 OD: superior arcuate defect, intact inferior field")
    ap.add_argument("--eye", choices=("OD", "OS"), default="OD",
                    help="OD matches the manuscript legend; the pre-revision draft used OS")
    ap.add_argument("--out", default=os.path.join(AUTO, "fig1_mapping.png"))
    a = ap.parse_args()
    draw(a.patient, a.eye, a.out)


if __name__ == "__main__":
    main()
