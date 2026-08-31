# Table 2 — Comparison with prior fundus-to-VF studies

| Study | Data (source) | Prediction target | Pooled MAE (dB) | Normal/mild / Mod / Severe (dB) | External validation |
|---|---|---|---|---|---|
| **This study** | GRAPE, open-access (631 records) | 24-2 raw sensitivity | **4.10 (3.45 at Park et al.'s reported composition)** | 2.66 / 5.14 / 7.19 | **PAPILA, public, r 0.765** |
| Park et al. 2026 (6) | Private, 2 tertiary hospitals (37,879 photos) | 24-2 total deviation | 3.91 (4.81 at our composition) | 3.09 / 5.66 / 9.15 | None reported |
| Huang et al. 2025 (7) | Private (1,129 eyes) | Octopus 59-point sensitivity† | 3.90 internal, 4.42 external | — | Private second hospital (446 records) |
| Kang et al. 2024 (5) | Private | VF image (cGAN)‡ | — | — | None reported |

**Legend.**
† Different device, point layout and dynamic range — not directly comparable to 24-2 dB. Huang
et al.'s 3.10 dB configuration additionally consumes clinical narratives and the eye's prior
visual fields; the fundus-only configuration is 3.90 dB internal and 4.42 dB on their external
cohort.
‡ Image-translation output judged by MSE 57.99 and PSNR 30.61 dB, not clinical sensitivity error.

Severity stages follow Park et al.: graded per eye on the average total deviation, with
boundaries at −6 and −12 dB. Our equivalent per-eye bands are cut on mean measured sensitivity at
≥22, 15–22 and <15 dB, which correspond to about −6 and −13 dB of mean deviation. Pooled MAE is
quoted as published and is not comparable across rows because it depends on each cohort's
severity mix; the composition-matched values are given in parentheses.
