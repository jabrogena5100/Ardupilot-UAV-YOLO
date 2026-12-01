# Level 2 evaluation matrix

conf floor 0.001, NMS IoU 0.7, imgsz 640; @op = IoU 0.5 at conf >= 0.25. Same code path for every row (`eval/run_matrix.py` -> `eval/metrics.py`).

| train -> test | images | mAP50 | mAP50-95 | P@op | R@op | FNR@op | FP/img@op | empty-img FP | mean conf (TP) | mean IoU (TP) |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic -> fasdd_smoke_positive | 2149 | 0.420 | 0.214 | 0.472 | 0.406 | 0.594 | 0.606 | n/a | 0.912 | 0.770 |
| synthetic -> fasdd_smoke_positive | 2149 | 0.401 | 0.207 | 0.430 | 0.421 | 0.579 | 0.746 | n/a | 0.877 | 0.777 |
| synthetic -> fasdd_smoke_positive | 2149 | 0.403 | 0.226 | 0.475 | 0.409 | 0.591 | 0.606 | n/a | 0.905 | 0.793 |
| real -> fasdd_smoke_positive | 2149 | 0.237 | 0.135 | 0.633 | 0.231 | 0.769 | 0.180 | n/a | 0.693 | 0.781 |
| real -> fasdd_smoke_positive | 2149 | 0.249 | 0.136 | 0.560 | 0.225 | 0.775 | 0.237 | n/a | 0.698 | 0.772 |
| real -> fasdd_smoke_positive | 2149 | 0.185 | 0.105 | 0.686 | 0.149 | 0.851 | 0.091 | n/a | 0.709 | 0.787 |
| mixed -> fasdd_smoke_positive | 2149 | 0.396 | 0.247 | 0.572 | 0.372 | 0.628 | 0.373 | n/a | 0.847 | 0.825 |
| mixed -> fasdd_smoke_positive | 2149 | 0.383 | 0.225 | 0.757 | 0.327 | 0.673 | 0.141 | n/a | 0.773 | 0.815 |
| mixed -> fasdd_smoke_positive | 2149 | 0.263 | 0.138 | 0.405 | 0.282 | 0.718 | 0.555 | n/a | 0.743 | 0.760 |
| mixed -> fasdd_smoke_positive | 2149 | 0.404 | 0.242 | 0.517 | 0.365 | 0.635 | 0.457 | n/a | 0.850 | 0.809 |
| mixed -> fasdd_smoke_positive | 2149 | 0.394 | 0.235 | 0.520 | 0.391 | 0.609 | 0.483 | n/a | 0.823 | 0.815 |
| mixed -> fasdd_smoke_positive | 2149 | 0.371 | 0.226 | 0.542 | 0.357 | 0.643 | 0.403 | n/a | 0.763 | 0.815 |
| mixed -> fasdd_smoke_positive | 2149 | 0.317 | 0.178 | 0.517 | 0.321 | 0.679 | 0.401 | n/a | 0.733 | 0.799 |
| mixed -> fasdd_smoke_positive | 2149 | 0.367 | 0.226 | 0.519 | 0.362 | 0.638 | 0.450 | n/a | 0.822 | 0.831 |
| mixed -> fasdd_smoke_positive | 2149 | 0.398 | 0.229 | 0.705 | 0.332 | 0.668 | 0.186 | n/a | 0.745 | 0.818 |
| mixed -> fasdd_smoke_positive | 2149 | 0.391 | 0.213 | 0.486 | 0.400 | 0.600 | 0.567 | n/a | 0.772 | 0.788 |
| mixed -> fasdd_smoke_positive | 2149 | 0.325 | 0.163 | 0.399 | 0.339 | 0.661 | 0.685 | n/a | 0.773 | 0.765 |
| mixed -> fasdd_smoke_positive | 2149 | 0.415 | 0.252 | 0.510 | 0.414 | 0.586 | 0.532 | n/a | 0.822 | 0.814 |
| real -> fasdd_smoke_positive | 2149 | 0.272 | 0.152 | 0.438 | 0.280 | 0.720 | 0.481 | n/a | 0.659 | 0.776 |
| real -> fasdd_smoke_positive | 2149 | 0.120 | 0.061 | 0.334 | 0.121 | 0.879 | 0.323 | n/a | 0.658 | 0.764 |
| real -> fasdd_smoke_positive | 2149 | 0.183 | 0.106 | 0.491 | 0.176 | 0.824 | 0.244 | n/a | 0.727 | 0.795 |
| real -> fasdd_smoke_positive | 2149 | 0.261 | 0.154 | 0.691 | 0.242 | 0.758 | 0.145 | n/a | 0.756 | 0.794 |
| real -> fasdd_smoke_positive | 2149 | 0.225 | 0.116 | 0.645 | 0.168 | 0.832 | 0.124 | n/a | 0.671 | 0.768 |
| real -> fasdd_smoke_positive | 2149 | 0.146 | 0.073 | 0.306 | 0.162 | 0.838 | 0.492 | n/a | 0.709 | 0.739 |
| real -> fasdd_smoke_positive | 2149 | 0.130 | 0.081 | 0.281 | 0.156 | 0.844 | 0.534 | n/a | 0.751 | 0.797 |
| real -> fasdd_smoke_positive | 2149 | 0.135 | 0.066 | 0.331 | 0.166 | 0.834 | 0.450 | n/a | 0.656 | 0.735 |

Edge-touch diagnostic (recall at the same operating point, GT boxes touching the image border vs not):

| cell | recall edge-touching | recall not edge-touching |
|---|---|---|
| synth_only_seed0__fasdd_smoke_positive | 0.608 | 0.055 |
| synth_only_seed1__fasdd_smoke_positive | 0.629 | 0.059 |
| synth_only_seed2__fasdd_smoke_positive | 0.618 | 0.047 |
| real_r100_seed0__fasdd_smoke_positive | 0.355 | 0.017 |
| real_r100_seed1__fasdd_smoke_positive | 0.333 | 0.037 |
| real_r100_seed2__fasdd_smoke_positive | 0.217 | 0.031 |
| mixed_r100_seed1__fasdd_smoke_positive | 0.565 | 0.038 |
| mixed_r100_seed0__fasdd_smoke_positive | 0.495 | 0.038 |
| mixed_r100_seed2__fasdd_smoke_positive | 0.416 | 0.050 |
| mixed_r50_seed0__fasdd_smoke_positive | 0.555 | 0.037 |
| mixed_r50_seed1__fasdd_smoke_positive | 0.590 | 0.047 |
| mixed_r50_seed2__fasdd_smoke_positive | 0.536 | 0.047 |
| mixed_r25_seed0__fasdd_smoke_positive | 0.475 | 0.053 |
| mixed_r25_seed1__fasdd_smoke_positive | 0.544 | 0.047 |
| mixed_r25_seed2__fasdd_smoke_positive | 0.495 | 0.050 |
| mixed_r10_seed0__fasdd_smoke_positive | 0.582 | 0.085 |
| mixed_r10_seed1__fasdd_smoke_positive | 0.496 | 0.067 |
| mixed_r10_seed2__fasdd_smoke_positive | 0.617 | 0.062 |
| real_r50_seed0__fasdd_smoke_positive | 0.427 | 0.026 |
| real_r50_seed1__fasdd_smoke_positive | 0.162 | 0.049 |
| real_r50_seed2__fasdd_smoke_positive | 0.263 | 0.026 |
| real_r25_seed0__fasdd_smoke_positive | 0.367 | 0.027 |
| real_r25_seed1__fasdd_smoke_positive | 0.248 | 0.030 |
| real_r25_seed2__fasdd_smoke_positive | 0.236 | 0.034 |
| real_r10_seed0__fasdd_smoke_positive | 0.239 | 0.012 |
| real_r10_seed1__fasdd_smoke_positive | 0.251 | 0.021 |

Limitations: `synth_smoke_v1` edge-touch rate ~0.76 vs Boreal ~0.30 (documented, not corrected); the Boreal test set has no usable negative images; Model A is a baseline, not evidence the synthetic domain is optimal.
