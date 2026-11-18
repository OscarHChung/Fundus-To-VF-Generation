"""Paper figures for the fundus-only reported model (p1disc_denoise), built directly from the
frozen OOF cache + fold val JSONs — NO torch, NO live inference.

  python decoder/make_paper_figures.py
  python decoder/make_paper_figures.py --tag p1disc_denoise_hfa --cv-dir decoder/results/cv_long_hfa --out-dir paper/hfa

A non-default --tag writes {tag}_*.png into --out-dir; colour and axis ranges move by the folds'
db_offset (Humphrey-referenced data sit +3.98 dB above the Octopus-referenced default).

Outputs (decoder/results/auto/), numbered as in the current manuscript revision
(paper/Fundus2VF_paper_revision.md: 3 scatter -> 4 heatmap -> 5 examples):
  p1disc_denoise_scatter_clean.png Figure 3 — pooled pred-vs-true pointwise sensitivity
  p1disc_denoise_mae_heatmap.png   Figure 4 — bilateral per-location MAE
  p1disc_denoise_examples.png      Figure 5 — best fundus->VF example per severity (mild/mod/severe)

Row i of oof_cache_notta/p1disc_denoise_f{f}.npz maps to record i of cv_long/fold{f}_val.json
(the eval loader is batch_size=1, shuffle=False, one row per record — verified).
"""
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from PIL import Image

BASE  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTO  = os.path.join(BASE, "decoder", "results", "auto")
CVDIR = os.path.join(BASE, "decoder", "results", "cv_long")
CACHE = os.path.join(AUTO, "oof_cache_notta")
FUND  = os.path.join(BASE, "data", "fundus", "grape_fundus_images")
TAG, OUT_DIR, OFF = "p1disc_denoise", AUTO, 0.0      # set by --tag / --out-dir / the folds' db_offset

# ── VF 24-2 grid (inlined) + canonical Garway–Heath 6-sector map (query-order convention A) ──
#   Formerly loaded from a since-deleted scratchpad grid.json; the sector map is now read from the
#   single source of truth (decoder/garway_heath_sectors.json), so a re-section propagates here
#   automatically.
mask_OD = np.array([
    [False, False, False, True,  True,  True,  True,  False, False],
    [False, False, True,  True,  True,  True,  True,  True,  False],
    [False, True,  True,  True,  True,  True,  True,  True,  True ],
    [True,  True,  True,  True,  True,  True,  True,  False, True ],
    [True,  True,  True,  True,  True,  True,  True,  False, True ],
    [False, True,  True,  True,  True,  True,  True,  True,  True ],
    [False, False, True,  True,  True,  True,  True,  True,  False],
    [False, False, False, True,  True,  True,  True,  False, False],
], dtype=bool)
VALID_OD = np.array([i for i, v in enumerate(mask_OD.flatten()) if v], int)
VALID_OS = np.array([i for i, v in enumerate(np.fliplr(mask_OD).flatten()) if v], int)
_SECTORS = json.load(open(os.path.join(BASE, "decoder", "garway_heath_sectors.json")))
SECTOR_OD = np.array(_SECTORS["sector_grid"], float)                       # 8x9, -1 masked
SECTOR_NAMES = {int(k): v for k, v in _SECTORS["sector_names"].items()}    # 0..5 -> disc sector


def vec_to_grid(vec52, eye):
    """Place a 52-vector (native query order for `eye`) into an 8x9 display grid.

    Each eye is rendered in its OWN true clinical orientation, i.e. exactly the mask it was
    gathered with: VALID_OD (blind spot at col 7, extra 30-deg nasal points at col 0) for the
    right eye, VALID_OS = fliplr(mask_OD) (blind spot at col 1, nasal points at col 8) for the
    left eye. NO mirroring — an OS field must not be flipped into a right-eye-looking plot,
    because the blind spot is temporal and so sits on opposite sides in the two eyes."""
    g = np.full(72, np.nan)
    vi = VALID_OD if eye == "OD" else VALID_OS
    g[vi] = vec52
    return g.reshape(8, 9)


def sector_disp(eye):
    """Sector-id grid in the SAME display orientation `vec_to_grid` produces for `eye`, so the
    boundary overlay lines up cell-for-cell with the MAE grid for either eye.

    CAREFUL — this function and `vec_to_grid` interact. SECTOR_OD is defined on the OD grid, so
    the anatomically-correct left-eye map is its mirror image, `fliplr(SECTOR_OD)` (same
    derivation as `_SECTOR_GRID_OS` in garway_heath_weighting.py). Feeding it through
    `vec_to_grid` with VALID_OS then lands each sector id on the OS cell it belongs to. Two
    earlier bugs to not reintroduce: (1) overlaying a raw `fliplr(SECTOR_OD)` on an OS panel
    that vec_to_grid had itself flipped — mirror-misaligned; (2) dropping this `fliplr` now that
    vec_to_grid no longer flips — that would paint the OD sector map onto the OS field.
    `selftest_orientation()` locks both down."""
    src = SECTOR_OD if eye == "OD" else np.fliplr(SECTOR_OD)
    vi = VALID_OD if eye == "OD" else VALID_OS
    return vec_to_grid(np.array([src.flat[i] for i in vi], float), eye)


def _blind_spot_cells(grid):
    """(row, col) of the interior NaN cells of a display grid — the 2 excluded blind-spot points.
    Interior = flanked by measured cells on both sides within its own row, which is what separates
    the blind spot from the NaN padding outside the field outline."""
    out = []
    for r in range(8):
        vi = [c for c in range(9) if not np.isnan(grid[r, c])]
        if vi:
            out += [(r, c) for c in range(min(vi), max(vi)) if np.isnan(grid[r, c])]
    return out


def selftest_orientation():
    """Assert each eye renders in its own true orientation and the sector overlay is aligned.

    The blind spot is temporal, so it must sit on the RIGHT of an OD plot and the LEFT of an OS
    plot. Both on the same side ⇒ one eye is mirrored (the bug this guards)."""
    grids = {e: vec_to_grid(np.arange(52, dtype=float), e) for e in ("OD", "OS")}
    bs = {e: _blind_spot_cells(g) for e, g in grids.items()}
    assert bs["OD"] == [(3, 7), (4, 7)], f"OD blind spot not temporal-right: {bs['OD']}"
    assert bs["OS"] == [(3, 1), (4, 1)], f"OS blind spot not temporal-left: {bs['OS']}"
    assert np.array_equal(np.isnan(grids["OS"]), np.fliplr(np.isnan(grids["OD"]))), \
        "OD/OS field outlines are not mirror images"
    for e in ("OD", "OS"):
        sd = sector_disp(e)
        assert np.array_equal(np.isnan(sd) | (sd < 0), np.isnan(grids[e])), \
            f"{e} sector overlay is misaligned with the {e} value grid"
    assert np.array_equal(np.nan_to_num(sector_disp("OS"), nan=-9),
                          np.fliplr(np.nan_to_num(sector_disp("OD"), nan=-9))), \
        "OS sector map is not the mirror of the OD sector map"
    return bs


def load_records():
    recs = []
    for f in range(5):
        js = json.load(open(os.path.join(CVDIR, f"fold{f}_val.json")))
        z = np.load(os.path.join(CACHE, f"{TAG}_f{f}.npz"))
        vp, vt = z["vp"], z["vt"]
        assert len(js) == vp.shape[0]
        for i, r in enumerate(js):
            t = vt[i].astype(float); p = vp[i].astype(float)
            m = t < 99.0
            img = r["FundusImage"][0] if isinstance(r["FundusImage"], list) else r["FundusImage"]
            recs.append(dict(lat=r["Laterality"], img=img, pred=p, true=t, mask=m,
                             mae=float(np.abs(p[m] - t[m]).mean()),
                             mgt=float(t[m].mean()), npts=int(m.sum())))
    return recs


def plot_grid(ax, grid, title, cmap, vmin, vmax, cbar_label, boundaries=None):
    masked = np.ma.masked_invalid(grid)
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("white")
    im = ax.imshow(masked, cmap=cm, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=HM_PANEL_FS, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label, fontsize=HM_CBAR_FS, labelpad=3)
    cb.ax.tick_params(labelsize=HM_TICK_FS, length=2.5, width=0.6)
    cb.outline.set_linewidth(0.6)
    if boundaries is not None:
        sg = boundaries
        def valid(v):
            return not (np.isnan(v) or v < 0)
        for r in range(8):
            for c in range(9):
                s = sg[r, c]
                if not valid(s):
                    continue
                # interior boundaries only (both cells valid, different sector) → no
                # lines protruding into the masked/blind-spot white space
                if c + 1 < 9 and valid(sg[r, c + 1]) and sg[r, c + 1] != s:
                    ax.plot([c + 0.5, c + 0.5], [r - 0.5, r + 0.5], "k-", lw=HM_BOUNDARY_LW)
                if r + 1 < 8 and valid(sg[r + 1, c]) and sg[r + 1, c] != s:
                    ax.plot([c - 0.5, c + 0.5], [r + 0.5, r + 0.5], "k-", lw=HM_BOUNDARY_LW)


# ─────────────────────────── Garway–Heath sector name overlay ───────────────────────────
# Writes each sector's name inside the sector so the reader never has to consult a separate
# key. Placement is MEASURED, not guessed: a label is only committed once its rendered extent
# is known to fit the run of cells it sits on, so it can never straddle a boundary or spill
# into the masked surround. Three strategies, tried in order, first that fits wins:
#   1. horizontal, centred on the sector's longest horizontal run of cells
#   2. rotated 90°, centred on its longest vertical run  (this is what carries `Nasal`, a
#      single-cell-wide column where no horizontal word could fit)
#   3. set in the white masked surround with a thin leader line back to the sector
# Names are the DISC sector (Garway-Heath 2000), so e.g. the superotemporal disc sector maps to
# the inferonasal visual field — the labels are meant to read as "the field region served by
# this disc sector", which is the whole point of the sector map.
# Figure 4 is AUTHORED AT ITS PRINT SIZE (190 mm = Elsevier double column), with every font in
# the points it will measure on paper. It used to be drawn at 13 x 11 in and shrunk 0.80x by the
# submission builder with the fonts held fixed; at that geometry the letterspaced names no longer
# fitted their sectors, fell through to a centre-of-mass placement across the boundaries, and the
# title (positioned by hard-coded figure fractions) ran into the subtitle. Drawing at print size
# means the fit test below runs on the real printed geometry, so what passes here is what prints.
HM_WIDTH_IN = 190.0 / 25.4
HM_HEIGHT_IN = 3.7       # one row of two MAE panels (was 6.9 with the sensitivity row)
HM_TITLE_FS = 9.5        # every size here is >= 7 pt, Elsevier's printed minimum
HM_SUB_FS = 7.5
HM_PANEL_FS = 8.5
HM_CBAR_FS = 7.5
HM_TICK_FS = 7.0
HM_BOUNDARY_LW = 1.0
HM_HEADER_TOP_PT = 2.0   # gap above the title
HM_HEADER_GAP_PT = 5.0   # gap title -> subtitle, and subtitle -> panel titles

LABEL_FS = 8.0           # pt — preferred sector-label size (between colourbar label and panel title)
LABEL_MIN_FS = 7.0       # pt — never go below the printed minimum to make a label fit
LABEL_PAD_CELLS = 0.50   # min clearance to the run's ends, in cell widths. Tuned: this is what
                         # rejects a horizontal "Nasal" inside its 1-cell-wide column — it does
                         # technically fit, but edge-to-edge with no breathing room, so the fit
                         # test hands it to the rotated strategy instead. Lowering it below ~0.45
                         # brings that cramped placement back.
LABEL_TRACKING = " "   # thin space between letters


def sector_label_text(name):
    """Render a sector name as letterspaced caps.

    Deliberately NOT bold-white-with-a-thick-outline: that reads as a caption stuck on top of
    the plot. Tracked capitals in the figure's own sans face, at normal weight over a soft
    shadow, are the standard cartographic idiom for naming a *region* rather than marking a
    point — the annotation layer recedes and the data keeps the foreground."""
    return LABEL_TRACKING.join(name.upper())


def _sector_runs(sg, sid, vertical):
    """Maximal runs of sector `sid` in display grid `sg`, as (length, row, col) with row/col the
    run's midpoint. `vertical` walks down a column instead of along a row."""
    out, (n_out, n_in) = [], ((9, 8) if vertical else (8, 9))
    get = (lambda i, j: sg[j, i]) if vertical else (lambda i, j: sg[i, j])
    for i in range(n_out):
        j = 0
        while j < n_in:
            if get(i, j) != sid:
                j += 1
                continue
            j0 = j
            while j < n_in and get(i, j) == sid:
                j += 1
            mid = (j0 + j - 1) / 2
            out.append((j - j0, mid, i) if vertical else (j - j0, i, mid))
    return out


def _cell_px(ax):
    """(width, height) of one grid cell in display pixels — valid only after layout is final."""
    p0 = ax.transData.transform((0.0, 0.0))
    p1 = ax.transData.transform((1.0, 1.0))
    return abs(p1[0] - p0[0]), abs(p1[1] - p0[1])


def _free_anchor(sg, r0, c0, need_cells):
    """Nearest masked-surround cell to (r0, c0) with `need_cells` of free width around it —
    a clean white spot to set a label that will not fit inside its sector."""
    free = np.isnan(sg) | (sg < 0)
    best = None
    for r in range(8):
        for c in range(9):
            if not free[r, c]:
                continue
            lo = hi = c
            while lo - 1 >= 0 and free[r, lo - 1]:
                lo -= 1
            while hi + 1 < 9 and free[r, hi + 1]:
                hi += 1
            if hi - lo + 1 < need_cells:
                continue
            d = abs(r - r0) + abs(c - c0)
            if best is None or d < best[0]:
                best = (d, r, (lo + hi) / 2)
    return None if best is None else (best[1], best[2])


def label_sectors(ax, sg, names, fontsize=LABEL_FS):
    """Draw the sector names onto `ax`. Call AFTER the figure layout is final (tight_layout),
    because the fit test is done in rendered pixels against the axes' final size."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cw, ch = _cell_px(ax)
    style = dict(ha="center", va="center", fontsize=fontsize, color="#ffffff",
                 fontweight="normal", zorder=6,
                 path_effects=[pe.withStroke(linewidth=1.3, foreground=(0, 0, 0, 0.35))])
    placed = {}
    for sid in sorted(names):
        name = sector_label_text(names[sid])
        cells = np.argwhere(sg == sid)
        if not len(cells):
            continue
        cr, cc = cells[:, 0].mean(), cells[:, 1].mean()
        for vertical in (False, True):
            runs = _sector_runs(sg, sid, vertical)
            if not runs:
                continue
            # longest run wins; ties break toward the sector's centre of mass
            L, r, c = max(runs, key=lambda t: (t[0], -(abs(t[1] - cr) + abs(t[2] - cc))))
            t = ax.text(c, r, name, rotation=90 if vertical else 0, **style)
            bb = t.get_window_extent(renderer=rend)
            # along the run: needs the run's length minus a clearance at each end.
            # across it: the run is 1 cell thick, so the glyph height must clear a single cell.
            along, avail = ((bb.height, L * ch) if vertical else (bb.width, L * cw))
            across, across_avail = ((bb.width, cw) if vertical else (bb.height, ch))
            if (along <= avail - LABEL_PAD_CELLS * (ch if vertical else cw)
                    and across <= across_avail):
                placed[sid] = ("v" if vertical else "h", r, c)
                break
            t.remove()
        else:
            # too tight for any run — set it in the white surround with a leader line
            k = int(np.ceil((len(name) * fontsize * 0.62) / max(cw, 1e-6)))
            near = min(cells, key=lambda x: abs(x[0] - cr) + abs(x[1] - cc))
            anchor = _free_anchor(sg, near[0], near[1], k)
            if anchor is None:                       # nowhere clean: centre it, but SAY so
                ax.text(cc, cr, name, **style)
                placed[sid] = ("overflow", cr, cc)
                continue
            ar, ac = anchor
            ax.annotate(name, xy=(near[1], near[0]), xytext=(ac, ar),
                        ha="center", va="center", fontsize=fontsize, color="#1a1a1a",
                        fontweight="semibold", zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.9, color="#555555",
                                        shrinkA=3, shrinkB=3))
            placed[sid] = ("leader", ar, ac)
    return placed


def label_all_sectors(panels, names=None):
    """Label every panel's sectors at ONE shared font size: the largest, in 0.25 pt steps from
    LABEL_FS down to LABEL_MIN_FS, at which every name in every panel fits wholly inside its own
    sector (horizontal or rotated run). Sharing the size keeps the two eyes typographically
    identical. Only if nothing fits even at LABEL_MIN_FS does it accept leader lines, and it
    reports that loudly rather than shipping a label that crosses a boundary.

    `panels` is [(ax, sector_grid), ...]; returns (fontsize, [placed per panel])."""
    names = SECTOR_NAMES if names is None else names
    fs = LABEL_FS
    while True:
        before = [len(ax.texts) for ax, _ in panels]
        placed = [label_sectors(ax, sg, names, fontsize=fs) for ax, sg in panels]
        inside = all(v[0] in ("h", "v") for p in placed for v in p.values())
        if inside or fs - 0.25 < LABEL_MIN_FS - 1e-9:
            break
        for (ax, _), n0 in zip(panels, before):          # roll back this trial and shrink
            for t in ax.texts[n0:]:
                t.remove()
        fs -= 0.25
    if not inside:
        bad = sorted({names[k] for p in placed for k, v in p.items() if v[0] not in ("h", "v")})
        print(f"WARNING: sector label(s) {bad} do not fit inside their sector at "
              f"{LABEL_MIN_FS} pt; placed outside with a leader line (or centred).")
    return fs, placed


# ---------------------------------------------------------------- Figure 4: heatmap
# Panels run OS (left eye) on the LEFT, OD (right eye) on the RIGHT — i.e. the two fields laid
# out as the patient's own left/right, each in its true clinical orientation, so the temporal
# blind spot appears on the outside of each panel and the pair reads as mirror images.
HM_SUBTITLE = ("Each eye in its own clinical orientation; the blind spot (white pair) is "
               "temporal — left in OS, right in OD.\nOverlaid regions are the six canonical "
               "Garway-Heath optic-disc sectors, labelled by the disc sector each field region "
               "drains to.")


def _stack_header(fig, blocks):
    """Stack centred text blocks down from the top of `fig`, each placed just under the MEASURED
    bottom of the one above. Returns the figure-fraction y of the last block's bottom edge.

    Positions come from rendered extents, not hard-coded figure fractions, so the header cannot
    overlap itself at any figure size or font size."""
    H = fig.get_figheight() * 72.0
    rend = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    y = 1.0 - HM_HEADER_TOP_PT / H
    for text, kw in blocks:
        t = fig.text(0.5, y, text, ha="center", va="top", **kw)
        bb = t.get_window_extent(renderer=rend).transformed(to_fig)
        y = bb.y0 - HM_HEADER_GAP_PT / H
    return y


def heatmap_figure(title, panels, subtitle=HM_SUBTITLE):
    """Figure 4's canvas at print size: measured header, then one row of panels laid out to
    fit beneath it. `panels` is (grid, title, vmin, vmax, cbar_label, sector_eye|None) tuples in
    reading order; `ax` is always 2-D (1 x n). Returns (fig, ax) with the layout FINAL (no sector names yet). The tests build
    their axes through this same function, so they check the geometry that actually prints."""
    fig, ax = plt.subplots(1, len(panels), figsize=(HM_WIDTH_IN, HM_HEIGHT_IN), squeeze=False)
    fig.canvas.draw()
    top = _stack_header(fig, [
        (title, dict(fontsize=HM_TITLE_FS, fontweight="bold", linespacing=1.35)),
        (subtitle, dict(fontsize=HM_SUB_FS, style="italic", color="#444444", linespacing=1.4)),
    ])
    for a, (grid, ptitle, vmin, vmax, clabel, eye) in zip(ax.flat, panels):
        plot_grid(a, grid, ptitle, "inferno", vmin, vmax, clabel,
                  boundaries=sector_disp(eye) if eye else None)
    fig.tight_layout(rect=[0, 0, 1, top], h_pad=1.2, w_pad=1.0)
    fig.canvas.draw()
    return fig, ax


def make_heatmap(recs):
    selftest_orientation()          # refuse to emit a mirrored panel
    res = {}
    for eye in ("OD", "OS"):
        sub = [r for r in recs if r["lat"].startswith(eye)]
        P = np.stack([r["pred"] for r in sub]); T = np.stack([r["true"] for r in sub])
        M = T < 99.0
        ae = np.abs(P - T)
        mean_ae = np.array([ae[M[:, j], j].mean() for j in range(52)])
        pooled = ae[M].mean()
        res[eye] = dict(mae=vec_to_grid(mean_ae, eye),
                        pooled=pooled, n=len(sub))
    comb = np.average([res["OD"]["pooled"], res["OS"]["pooled"]],
                      weights=[res["OD"]["n"], res["OS"]["n"]])

    title = ("VF Prediction — Per-Location MAE  |  5-Fold Out-of-Fold "
             "(631 Records, 263 Eyes)\n"
             f"OS MAE: {res['OS']['pooled']:.2f} dB   |   OD MAE: {res['OD']['pooled']:.2f} dB"
             f"   |   Combined: {comb:.2f} dB")
    fig, ax = heatmap_figure(title, panels=[
        (res["OS"]["mae"], "Left Eye (OS) — MAE per Location", 0, 10, "MAE (dB)", "OS"),
        (res["OD"]["mae"], "Right Eye (OD) — MAE per Location", 0, 10, "MAE (dB)", "OD"),
    ])
    # AFTER the layout is final: label_sectors measures rendered text against the axes' FINAL
    # size, so anything placed before the layout settles would be fitted against the wrong geometry.
    fs, _ = label_all_sectors([(ax[0, 0], sector_disp("OS")), (ax[0, 1], sector_disp("OD"))])
    print(f"sector labels at {fs:.2f} pt")
    out = os.path.join(OUT_DIR, f"{TAG}_mae_heatmap.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    print("wrote", out, f"(OD {res['OD']['n']} / OS {res['OS']['n']} eyes, combined {comb:.2f} dB)")


# ---------------------------------------------------------------- Figure 5: examples
EXAMPLES = [("Normal/mild", "40_OD_2.jpg"), ("Moderate", "34_OD_1.jpg"), ("Severe", "120_OD_4.jpg")]

def make_examples(recs):
    by_img = {r["img"]: r for r in recs}
    fig, ax = plt.subplots(3, 3, figsize=(11, 11))
    col_titles = ["Fundus photograph", "Measured VF", "Predicted VF"]
    for j, t in enumerate(col_titles):
        ax[0, j].set_title(t, fontsize=13, fontweight="bold", pad=10)
    im_vf = None
    for i, (label, img) in enumerate(EXAMPLES):
        r = by_img[img]; eye = r["lat"]
        # fundus
        ax[i, 0].imshow(Image.open(os.path.join(FUND, img)).convert("RGB"))
        ax[i, 0].set_xticks([]); ax[i, 0].set_yticks([])
        ax[i, 0].set_ylabel(f"{label}\nMAE {r['mae']:.1f} dB", fontsize=12,
                            fontweight="bold", rotation=90, labelpad=12)
        # true / pred VF
        for j, key in enumerate(["true", "pred"], start=1):
            vec = r[key].copy()
            if key == "true":
                vec = np.where(r["mask"], vec, np.nan)
            g = vec_to_grid(vec, eye)
            masked = np.ma.masked_invalid(g)
            cm = plt.get_cmap("inferno").copy(); cm.set_bad("white")
            im_vf = ax[i, j].imshow(masked, cmap=cm, vmin=0, vmax=34 + OFF)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for s in ax[i, j].spines.values():
                s.set_visible(False)
    fig.suptitle("Fundus photograph → predicted 24-2 visual field, by severity",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.92, 0.95])
    cax = fig.add_axes([0.94, 0.12, 0.015, 0.76])
    cb = fig.colorbar(im_vf, cax=cax); cb.set_label("Sensitivity (dB)", fontsize=11)
    out = os.path.join(OUT_DIR, f"{TAG}_examples.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def _ols(x, y):
    b, a = np.polyfit(x, y, 1)            # slope, intercept
    return b, a


# ------------------------------------------- scatter (paper Figure 3; "Figure 4" = old numbering)
# The variance-matched calibrated predictions as points plus the y = x identity line only: no fit
# line, no slope, no pooled MAE / r in the panel (those belong in the Results text).
# Raw and calibrated slopes are still computed and printed to stdout for the text.
def make_scatter():
    xr, yr, yc = [], [], []               # true, raw pred, calibrated pred (pooled valid points)
    for f in range(5):
        z = np.load(os.path.join(CACHE, f"{TAG}_f{f}.npz"))
        vp, vt, tp, tt = z["vp"], z["vt"], z["tp"], z["tt"]
        # variance-match calibration fit on this fold's TRAIN points (eval_ckpt.pooled_stats/apply_calib)
        mt = ~np.isnan(tt); mp = ~np.isnan(tt)
        mu_p, sig_p = tp[mp].mean(), tp[mp].std()
        mu_t, sig_t = tt[mt].mean(), tt[mt].std()
        b = sig_t / (sig_p + 1e-8)
        m = ~np.isnan(vt)
        xr.append(vt[m]); yr.append(vp[m])
        yc.append(np.clip(mu_t + b * (vp[m] - mu_p), OFF, 35 + OFF))
    x = np.concatenate(xr); yraw = np.concatenate(yr); ycal = np.concatenate(yc)
    sr, ir = _ols(x, yraw); sc, ic = _ols(x, ycal)
    mae = np.abs(yraw - x).mean(); r = np.corrcoef(x, yraw)[0, 1]
    print(f"scatter: n={x.size}  MAE={mae:.3f}  r={r:.3f}  raw {sr:.3f}x+{ir:.2f}  calib {sc:.3f}x+{ic:.2f}")

    # Plain single-colour scatter: overlap of semi-transparent points is what shows density, so the
    # crowded 20-30 dB core reads darkest while sparse points stay light. No jitter, no colour map.
    fig, ax = plt.subplots(figsize=(7.6, 7.6))
    ax.scatter(x, ycal, s=6, c="#1f4e79", alpha=0.08, edgecolors="none", rasterized=True)
    lim = 36 + 4 * (OFF > 0)
    line = np.array([0, lim])
    ax.plot(line, line, "--", color="#8a8f99", lw=1.8, label="y = x")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_xlabel("True 24-2 Sensitivity (dB)", fontsize=12)
    ax.set_ylabel("Predicted Sensitivity (dB)", fontsize=12)
    ax.set_title("Predicted vs. true 24-2 visual field sensitivity",
                 fontsize=14, fontweight="bold")
    ax.text(1.5, lim - 2, f"n = {x.size:,} points (631 records, 263 eyes, 5-fold OOF)",
            fontsize=11, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#d0d0d0"))
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.15)
    out = os.path.join(OUT_DIR, f"{TAG}_scatter_clean.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--cv-dir", default=CVDIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    TAG, CVDIR, OUT_DIR = a.tag, a.cv_dir, a.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    OFF = float(json.load(open(os.path.join(CVDIR, "fold0_val.json")))[0].get("db_offset", 0.0))
    recs = load_records()
    print(f"loaded {len(recs)} OOF records")
    make_heatmap(recs)
    make_examples(recs)
    make_scatter()
