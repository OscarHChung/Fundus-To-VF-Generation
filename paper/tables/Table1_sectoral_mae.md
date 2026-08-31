# Table 1 — Sectoral MAE (canonical Garway-Heath 6-sector map)

| Garway-Heath sector | MAE (dB) | n points |
|---|---|---|
| Temporal (papillomacular) | 3.79 | 3,786 |
| Nasal (temporal-wedge field) | 3.79 | 2,524 |
| Superonasal | 3.92 | 6,941 |
| Superotemporal | 3.99 | 6,310 |
| Inferonasal | 4.35 | 4,417 |
| Inferotemporal | 4.43 | 8,834 |

**Legend.** Pooled per-location MAE within each of the six canonical Garway-Heath optic-disc
sectors, over all 32,812 analyzed locations from leak-free per-patient 5-fold cross-validation.
The location-weighted mean is the pooled 4.10 dB. Sectors are named for the optic-disc region
they occupy, and the map crosses, so superior-field points map to inferior-disc sectors. Error is
lowest in the temporal (papillomacular) and nasal sectors and highest in the inferotemporal and
inferonasal sectors.

Sector ids come from `decoder/garway_heath_sectors.json` applied **per eye**
(`sector_id_vector('OD'|'OS')`) — the 52-vectors are in each eye's own query order, so applying
the OD map to OS records permutes the sectors and silently produces wrong per-sector means.
