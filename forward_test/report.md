# Forward test: results so far (forward)

Nights 4 (2026-11-05 to 2026-11-25). Basket, bp a night, after costs. Rules and verdicts: `docs/forward_test_preregistration.md`. First verdict after 2027-10-29.

| Test | Result | Verdict so far |
|---|---|---|
| FT1 filter v1 (primary) | kept 2: -12.92; skipped 2: -14.81; difference 1.89 (t 0.08) | consistent |
| FT2 kept nights (v1) | -12.92 (t n/a) | not supported |
| FT3 stop 80 bp | -13.87 vs -13.87 without; worst -39 vs -39; CVaR5 open loss -39 vs -39 | keeps the gain: True; cuts the loss: False |
| S2 stop 100 bp | -13.87 vs -13.87 without; worst -39 vs -39; CVaR5 open loss -39 vs -39 | keeps the gain: True; cuts the loss: False |
| FT4 the trade | -13.87 (t -1.35), 25% winners | contradicted |
| FT5 filter v2 (secondary) | kept 3: -21.48; skipped 1: 8.96; difference -30.44 (t n/a) | not supported |
| FW1 sizing by v1 p (exploratory, not a verdict) | weighted -13.89 vs -13.87 (80 bp stop); difference -0.02 (t -0.02) | information |
| FW2 5th-20th vs 25th / month-end (exploratory, not a verdict) | 3: -21.48 vs 1: 8.96 (t n/a) | information |

## Nights

| Night | No stop | Stop 80 bp | Stop 100 bp | v1 p(win) | v1 | v2 p(win) | v2 |
|---|---|---|---|---|---|---|---|
| 2026-11-05 | -21.1 | -21.1 | -21.1 | 0.607 | trade | 0.523 | trade |
| 2026-11-13 | -4.7 | -4.7 | -4.7 | 0.537 | trade | 0.508 | trade |
| 2026-11-20 | -38.6 | -38.6 | -38.6 | 0.507 | skip | 0.706 | trade |
| 2026-11-25 | +9.0 | +9.0 | +9.0 | 0.439 | skip | 0.475 | skip |
