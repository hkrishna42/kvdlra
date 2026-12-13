## Perplexity — hygiene_table4_qwen_r256
<!-- source: results/hygiene_table4_qwen_r256/pplw.jsonl (96 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `full`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 16384 | pg19-val | 16 | 3.3238 | -- | -- | -- |
| isvd_r256_f0.01_qr64 | 16384 | pg19-val | 16 | 3.3426 | +0.0188 [+0.0146, +0.0233] | 4.86e-10 | yes |
| isvd_r256_f0.01_tol | 16384 | pg19-val | 16 | 3.3429 | +0.0191 [+0.0147, +0.0237] | 8.52e-10 | yes |
| isvd_r256_noguard | 16384 | pg19-val | 16 | 14.2651 | +10.9414 [+10.6743, +11.2482] | 1 | no |
| isvd_r256_qr64 | 16384 | pg19-val | 16 | 3.4972 | +0.1734 [+0.1511, +0.2034] | 1 | no |
| isvd_r256_tol | 16384 | pg19-val | 16 | 3.4943 | +0.1705 [+0.1511, +0.1966] | 1 | no |
