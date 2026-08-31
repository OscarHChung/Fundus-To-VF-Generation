"""Render the three paper tables as clean PNG images for pasting into Google Docs.

Usage:  python paper/tables/render_table_images.py
Output: Table1_sectoral_mae.png, Table2_comparison_prior_studies.png,
        Table3_composition_adjusted.png  (next to this script)
"""
import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))

HEADER_BG = "#d9e2f3"
HIGHLIGHT_BG = "#eef4ff"
ALT_BG = "#f7f9fc"
EDGE = "#5a6b8c"


def wrap(cell, width):
    return "\n".join(textwrap.wrap(str(cell), width)) if width else str(cell)


def render(fname, title, columns, rows, col_widths, wrap_widths,
           highlight_rows=(), legend="", row_scale=1.0):
    ncols = len(columns)
    # wrap long cells
    body = [[wrap(rows[r][c], wrap_widths[c]) for c in range(ncols)] for r in range(len(rows))]
    hdr = [wrap(columns[c], wrap_widths[c]) for c in range(ncols)]

    def nlines(cell):
        return cell.count("\n") + 1
    row_heights = [max(nlines(body[r][c]) for c in range(ncols)) for r in range(len(rows))]
    hdr_h = max(nlines(hdr[c]) for c in range(ncols))
    total_lines = hdr_h + sum(row_heights)

    fig_w = sum(col_widths) * 1.05
    fig_h = 0.34 * total_lines * row_scale + (1.1 if legend else 0.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=10)

    tbl = ax.table(cellText=body, colLabels=hdr, cellLoc="left", loc="upper left",
                   colWidths=[w / sum(col_widths) for w in col_widths])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(EDGE)
        cell.set_linewidth(0.8)
        cell.PAD = 0.04
        if r == 0:  # header
            cell.set_facecolor(HEADER_BG)
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * hdr_h * 0.9)
        else:
            data_r = r - 1
            cell.set_height(cell.get_height() * row_heights[data_r] * 0.9)
            if data_r in highlight_rows:
                cell.set_facecolor(HIGHLIGHT_BG)
                cell.set_text_props(fontweight="bold")
            elif data_r % 2 == 1:
                cell.set_facecolor(ALT_BG)

    if legend:
        fig.text(0.01, 0.01, legend, fontsize=8, color="#333", va="bottom", wrap=True)

    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


# ---- Table 1 -------------------------------------------------------------
render(
    "Table1_sectoral_mae.png",
    "Table 1 — Sectoral MAE (canonical Garway-Heath 6-sector map)",
    ["Garway-Heath sector", "MAE (dB)", "n points"],
    [["Temporal (papillomacular)", "3.79", "3,786"], ["Nasal (temporal-wedge field)", "3.79", "2,524"],
     ["Superonasal", "3.92", "6,941"], ["Superotemporal", "3.99", "6,310"],
     ["Inferonasal", "4.35", "4,417"], ["Inferotemporal", "4.43", "8,834"]],
    col_widths=[3.6, 1.2, 1.2], wrap_widths=[0, 0, 0],
    legend="Legend. Pooled per-location MAE within each canonical Garway-Heath disc sector\n"
           "(6-sector map, Garway-Heath 2000; out-of-fold leak-free 5-fold CV; pooled 4.10 dB).\n"
           "Lowest in the temporal (papillomacular) and nasal (temporal-wedge) sectors, highest in\n"
           "the inferotemporal and inferonasal sectors — the inferior-disc sectors serving the\n"
           "superior field, where glaucomatous arcuate defects concentrate.",
)

# ---- Table 2 -------------------------------------------------------------
render(
    "Table2_comparison_prior_studies.png",
    "Table 2 — Comparison with prior fundus-to-VF studies",
    ["Study", "Data (source)", "Prediction target", "Pooled MAE (dB)",
     "Normal/mild / Mod / Severe (dB)", "External validation"],
    [["This study", "GRAPE, open-access (631 records)", "24-2 raw sensitivity",
      "4.10 (3.45 at Park et al.'s reported composition)", "2.66 / 5.14 / 7.19",
      "PAPILA, public, r 0.765"],
     ["Park et al. 2026 (6)", "Private, 2 tertiary hospitals (37,879 photos)",
      "24-2 total deviation", "3.91 (4.81 at our composition)", "3.09 / 5.66 / 9.15",
      "None reported"],
     ["Huang et al. 2025 (7)", "Private (1,129 eyes)", "Octopus 59-point sensitivity†",
      "3.90 internal, 4.42 external", "—", "Private second hospital (446 records)"],
     ["Kang et al. 2024 (5)", "Private", "VF image (cGAN)‡", "—", "—", "None reported"]],
    col_widths=[1.7, 2.3, 1.7, 2.1, 1.6, 1.7],
    wrap_widths=[16, 22, 16, 20, 15, 16],
    highlight_rows=[0],
    legend="Legend. † Different device, point layout and dynamic range — not directly comparable to "
           "24-2 dB. Huang et al.'s 3.10 dB configuration also\nconsumes clinical narratives and prior "
           "visual fields; its fundus-only configuration is 3.90 dB internal, 4.42 dB external. "
           "‡ Image-translation\noutput judged by MSE 57.99 / PSNR 30.61 dB, not clinical sensitivity "
           "error. Severity stages follow Park et al.: graded per eye on average total\ndeviation, "
           "boundaries −6 and −12 dB; our per-eye bands (mean sensitivity ≥22, 15–22, <15 dB) "
           "correspond to about −6 and −13 dB. Pooled MAE is\nquoted as published and is not comparable "
           "across rows, because it depends on each cohort's severity mix; matched values in parentheses.",
)

# ---- Table 3 -------------------------------------------------------------
render(
    "Table3_composition_adjusted.png",
    "Table 3 — Composition-adjusted comparison vs Park et al. 2026",
    ["Severity stage (per eye)", "Our MAE (dB)", "Our share", "Park et al. MAE (dB)",
     "Their share", "Δ (ours − theirs)"],
    [["Normal/mild", "2.66", "55.0%", "3.09", "77.0%", "−0.43"],
     ["Moderate", "5.14", "29.0%", "5.66", "12.4%", "−0.52"],
     ["Severe", "7.19", "16.0%", "9.15", "10.6%", "−1.96"],
     ["Pooled, own composition", "4.10", "—", "3.91", "—", "+0.19 (case-mix inversion)"],
     ["Pooled at their composition", "3.45 (95% CI 3.30–3.62)", "—", "3.91", "—", "−0.46"],
     ["Pooled at our composition", "4.10", "—", "4.81 (95% CI 4.50–5.14)", "—", "−0.71"]],
    col_widths=[3.4, 2.9, 1.3, 3.0, 1.3, 3.1], wrap_widths=[0, 0, 0, 0, 0, 0],
    highlight_rows=[4, 5],
    legend="Legend. Severity stages are Park et al.'s: graded per eye on the average total deviation, "
           "boundaries −6 and −12 dB. Our per-eye bands\n(mean measured sensitivity ≥22, 15–22, <15 dB) "
           "correspond to about −6 and −13 dB, so any residual mismatch places more damaged eyes in\nour "
           "severe band. Their composition is from their Table 1: 4,956 normal/mild, 795 moderate, 685 "
           "severe of 6,436 test photographs. Each\nmodel is recomputed under the other's composition "
           "from its own published stage errors; neither was retrained. Intervals are 5,000-sample\n"
           "patient-clustered bootstraps of our out-of-fold predictions.",
)
print("done")
