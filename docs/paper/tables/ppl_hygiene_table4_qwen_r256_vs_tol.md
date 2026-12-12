## Perplexity — hygiene_table4_qwen_r256
<!-- source: results/hygiene_table4_qwen_r256/pplw.jsonl (96 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `isvd_r256_tol`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| isvd_r256_tol | 16384 | pg19-val | 16 | 3.4943 | -- | -- | -- |
| full | 16384 | pg19-val | 16 | 3.3238 | -0.1705 [-0.1966, -0.1511] | 1 | no |
| isvd_r256_f0.01_qr64 | 16384 | pg19-val | 16 | 3.3426 | -0.1517 [-0.1784, -0.1323] | 1 | no |
| isvd_r256_f0.01_tol | 16384 | pg19-val | 16 | 3.3429 | -0.1514 [-0.1781, -0.1321] | 1 | no |
| isvd_r256_noguard | 16384 | pg19-val | 16 | 14.2651 | +10.7708 [+10.4993, +11.0823] | 1 | no |
| isvd_r256_qr64 | 16384 | pg19-val | 16 | 3.4972 | +0.0029 [-0.0043, +0.0112] | 4.31e-09 | yes |
