"""Figure 4 (per-location MAE + measured sensitivity heatmap) display-orientation guard.

Each eye must be plotted in its OWN clinical orientation. The physiological blind spot is
TEMPORAL, so the two excluded 24-2 locations sit on the RIGHT of a right-eye (OD) plot and on
the LEFT of a left-eye (OS) plot. Mirroring OS into an OD-looking field — which
`make_paper_figures.vec_to_grid` used to do — puts both blind spots on the same side and makes
the OS panel anatomically wrong. That bug has been introduced twice; these tests pin it shut,
together with the second-order trap: `sector_disp` must keep its `fliplr(SECTOR_OD)` so the
Garway-Heath overlay stays mirror-aligned with the values it is drawn over.

Grid-only — no torch, no OOF cache, no fold JSONs.

Run:  python -m pytest decoder/tests/test_figure_orientation.py -q
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # decoder/
import make_paper_figures as MPF


def _grid(eye):
    """A display grid whose finite cells carry their own query index (identity payload)."""
    return MPF.vec_to_grid(np.arange(52, dtype=float), eye)


def test_blind_spot_is_temporal_in_each_eye():
    assert MPF._blind_spot_cells(_grid("OD")) == [(3, 7), (4, 7)]   # temporal = right in OD
    assert MPF._blind_spot_cells(_grid("OS")) == [(3, 1), (4, 1)]   # temporal = left  in OS


def test_os_is_not_mirrored_into_od_orientation():
    """The regression itself: identical blind-spot columns ⇒ one eye got flipped."""
    od = [c for _, c in MPF._blind_spot_cells(_grid("OD"))]
    os_ = [c for _, c in MPF._blind_spot_cells(_grid("OS"))]
    assert od != os_, "OD and OS blind spots on the same side — an eye is mirrored"
    assert max(os_) < 4 < min(od)


def test_field_outlines_are_mirror_images():
    """Same 52 points in both eyes, laid out as mirror images (incl. the 30-deg nasal column)."""
    od, os_ = _grid("OD"), _grid("OS")
    assert np.isfinite(od).sum() == np.isfinite(os_).sum() == 52
    assert np.array_equal(np.isnan(os_), np.fliplr(np.isnan(od)))
    # the two extra nasal points sit on the nasal side: col 0 in OD, col 8 in OS
    assert np.isfinite(od[3, 0]) and np.isnan(od[2, 0])
    assert np.isfinite(os_[3, 8]) and np.isnan(os_[2, 8])


def test_sector_overlay_aligned_with_value_grid():
    """Overlay footprint must match the values it annotates, per eye."""
    for eye in ("OD", "OS"):
        sd = MPF.sector_disp(eye)
        assert np.array_equal(np.isnan(sd) | (sd < 0), np.isnan(_grid(eye))), \
            f"{eye} Garway-Heath overlay is misaligned with the {eye} value grid"


def test_os_sector_map_is_mirror_of_od():
    """Guards the `fliplr(SECTOR_OD)` in sector_disp: dropping it now that vec_to_grid no longer
    flips would paint the OD sector map onto the OS field."""
    od = np.nan_to_num(MPF.sector_disp("OD"), nan=-9)
    os_ = np.nan_to_num(MPF.sector_disp("OS"), nan=-9)
    assert np.array_equal(os_, np.fliplr(od))


def test_selftest_orientation_runs_and_gates_the_figure():
    assert MPF.selftest_orientation() == {"OD": [(3, 7), (4, 7)], "OS": [(3, 1), (4, 1)]}


# ───────────────────────── Garway-Heath sector name overlay ─────────────────────────
# The labels exist so a reader never has to consult a separate sector key. A label that
# straddles a boundary or spills into the masked surround defeats that, and it is a purely
# geometric property, so it is checked geometrically rather than by looking at the figure.

def _heatmap(title="T\nT"):
    """The REAL Figure 4 canvas (print size, measured header, colourbars), built through the same
    `heatmap_figure` the paper figure uses -- so fit is tested at the geometry that prints. An
    earlier version of this helper hand-built a 13 x 11 in canvas the figure no longer had, and
    the labels passed here while straddling boundaries in the shrunk submission TIFF."""
    import matplotlib
    matplotlib.use("Agg")
    g = MPF.vec_to_grid(np.full(52, 5.0), "OS"), MPF.vec_to_grid(np.full(52, 5.0), "OD")
    return MPF.heatmap_figure(title, panels=[
        (g[0], "Left Eye (OS) — MAE per Location", 0, 10, "MAE (dB)", "OS"),
        (g[1], "Right Eye (OD) — MAE per Location", 0, 10, "MAE (dB)", "OD"),
    ])


def _panel_axes():
    """One Figure 4 MAE panel at its real printed cell size, with no labels on it yet."""
    fig, ax = _heatmap()
    return fig, ax[0, 0]


def _covered_cells(ax, text):
    """Grid cells the rendered label overlaps, from its pixel bbox."""
    fig = ax.figure
    fig.canvas.draw()
    bb = text.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    c0, c1 = sorted((x0, x1)); r0, r1 = sorted((y0, y1))
    return [(r, c) for r in range(8) for c in range(9)
            if not (c + 0.5 < c0 or c - 0.5 > c1 or r + 0.5 < r0 or r - 0.5 > r1)]


def test_every_sector_is_labelled_in_both_eyes():
    import matplotlib.pyplot as plt
    for eye in ("OD", "OS"):
        fig, ax = _panel_axes()
        placed = MPF.label_sectors(ax, MPF.sector_disp(eye), MPF.SECTOR_NAMES)
        assert set(placed) == set(MPF.SECTOR_NAMES), f"{eye}: unlabelled sector(s)"
        plt.close(fig)


def test_labels_never_straddle_a_sector_boundary():
    """The core guarantee: each label lies wholly within the sector it names."""
    import matplotlib.pyplot as plt
    for eye in ("OD", "OS"):
        fig, ax = _panel_axes()
        sg = MPF.sector_disp(eye)
        MPF.label_sectors(ax, sg, MPF.SECTOR_NAMES)
        by_name = {MPF.sector_label_text(v): k for k, v in MPF.SECTOR_NAMES.items()}
        for t in ax.texts:
            sid = by_name[t.get_text()]
            foreign = [(r, c) for r, c in _covered_cells(ax, t) if sg[r, c] != sid]
            assert not foreign, f"{eye}: '{t.get_text()}' spills into {foreign}"
        plt.close(fig)


def test_single_cell_column_sector_is_rotated_not_cramped():
    """`Nasal` is one cell wide; a horizontal word there is edge-to-edge, so it must take the
    rotated strategy along its 4-cell column instead."""
    import matplotlib.pyplot as plt
    for eye in ("OD", "OS"):
        fig, ax = _panel_axes()
        placed = MPF.label_sectors(ax, MPF.sector_disp(eye), MPF.SECTOR_NAMES)
        nasal = [s for s, n in MPF.SECTOR_NAMES.items() if n == "Nasal"][0]
        assert placed[nasal][0] == "v", f"{eye}: Nasal should be rotated, got {placed[nasal][0]}"
        plt.close(fig)


def test_label_strategies_mirror_between_eyes():
    import matplotlib.pyplot as plt
    strat = {}
    for eye in ("OD", "OS"):
        fig, ax = _panel_axes()
        strat[eye] = {s: v[0] for s, v in
                      MPF.label_sectors(ax, MPF.sector_disp(eye), MPF.SECTOR_NAMES).items()}
        plt.close(fig)
    assert strat["OD"] == strat["OS"]


def test_leader_line_fallback_when_nothing_fits():
    """A sector too small for its name in either orientation must get an outside label with a
    leader line rather than an overflowing one. Exercised on a synthetic 1-cell sector."""
    import matplotlib.pyplot as plt
    sg = np.full((8, 9), -1.0)
    sg[3, 4] = 0                              # lone cell, masked on every side
    fig, ax = _panel_axes()
    placed = MPF.label_sectors(ax, sg, {0: "Inferotemporal"})
    assert placed[0][0] == "leader", f"expected leader fallback, got {placed[0][0]}"
    ann = [t for t in ax.texts
           if t.get_text() == MPF.sector_label_text("Inferotemporal")]
    assert len(ann) == 1 and ann[0].arrow_patch is not None, "leader line missing"
    plt.close(fig)


def test_shared_label_size_fits_inside_every_sector_at_print_size():
    """Both eyes labelled together, as the paper figure does: one font size, >= the 7 pt print
    minimum, and every name inside its own sector (no leader, no centred overflow)."""
    import matplotlib.pyplot as plt
    fig, ax = _heatmap()
    panels = [(ax[0, 0], MPF.sector_disp("OS")), (ax[0, 1], MPF.sector_disp("OD"))]
    fs, placed = MPF.label_all_sectors(panels)
    assert fs >= MPF.LABEL_MIN_FS >= 7.0
    for p in placed:
        assert {v[0] for v in p.values()} <= {"h", "v"}, p
    by_name = {MPF.sector_label_text(v): k for k, v in MPF.SECTOR_NAMES.items()}
    for a, sg in panels:
        for t in a.texts:
            sid = by_name[t.get_text()]
            assert t.get_fontsize() == fs
            foreign = [(r, c) for r, c in _covered_cells(a, t) if sg[r, c] != sid]
            assert not foreign, f"'{t.get_text()}' spills into {foreign}"
    plt.close(fig)


def test_heatmap_header_never_overlaps():
    """Title, subtitle and the panel titles are stacked by measured extent, so none overlap --
    even with a much longer title than the paper's. (The old figure placed them at hard-coded
    figure fractions and the title ran into the subtitle once the canvas was shrunk.)"""
    import matplotlib.pyplot as plt
    long_title = ("A deliberately long title line that runs nearly the full width of the page\n"
                  "Second line\nThird line")
    for title in ("T\nT", long_title):
        fig, ax = _heatmap(title)
        rend = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer=rend) for t in fig.texts]
        boxes += [a.title.get_window_extent(renderer=rend) for a in ax.flat]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].overlaps(boxes[j]), f"header blocks {i} and {j} overlap"
        plt.close(fig)


def test_heatmap_is_authored_at_print_width():
    """Figure 4 must not need shrinking to fit 190 mm: its fonts are set in printed points and
    its label fit is only valid at the geometry it was measured on."""
    import matplotlib.pyplot as plt
    fig, _ = _heatmap()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bb.width <= 190.0 / 25.4 + 1e-6, f"{bb.width:.2f} in wider than the 190 mm column"
    plt.close(fig)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
