# v3 flights: all vs flights with no drone stuck on one square for >= 300 s (post hoc, descriptive)

Stuck = a tracking UAV kept the same TRACK target for 300 s or more (pose_<tag>.csv). Means over flights, not per scenario: the subset leaves scenarios uneven, so no contrasts are drawn. All files are kept; this is a sensitivity view, not a replacement for the full table.

### all flights
| measure | patrol2 | A | B | C100 | C10 | R10 |
|---|---|---|---|---|---|---|
| flights | 8 of 8 | 24 of 24 | 24 of 24 | 24 of 24 | 24 of 24 | 16 of 16 |
| F1 fire in view | 0.019 | 0.056 | 0.024 | 0.052 | 0.050 | 0.023 |
| F3 fire on map | 0.000 | 0.094 | 0.066 | 0.084 | 0.081 | 0.030 |
| F5 fire covered | 0.322 | 0.246 | 0.244 | 0.247 | 0.248 | 0.168 |
| F4 wrong squares | 0.00 | 0.07 | 3.85 | 0.08 | 0.51 | 2.09 |
| F8 false-alarm s | 0 | 9 | 586 | 11 | 114 | 636 |
| F7 first detection s | 900 | 425 | 426 | 439 | 445 | 376 |

### no stuck drone
| measure | patrol2 | A | B | C100 | C10 | R10 |
|---|---|---|---|---|---|---|
| flights | 8 of 8 | 15 of 24 | 21 of 24 | 16 of 24 | 18 of 24 | 4 of 16 |
| F1 fire in view | 0.019 | 0.049 | 0.028 | 0.039 | 0.044 | 0.029 |
| F3 fire on map | 0.000 | 0.105 | 0.075 | 0.082 | 0.083 | 0.049 |
| F5 fire covered | 0.322 | 0.267 | 0.277 | 0.264 | 0.257 | 0.275 |
| F4 wrong squares | 0.00 | 0.08 | 4.06 | 0.10 | 0.65 | 2.95 |
| F8 false-alarm s | 0 | 10 | 514 | 11 | 144 | 560 |
| F7 first detection s | 900 | 483 | 359 | 498 | 475 | 459 |
