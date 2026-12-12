## Perplexity — hygiene_table4_qwen_r128
<!-- source: results/hygiene_table4_qwen_r128/pplw.jsonl (96 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `full`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 16384 | pg19-val | 16 | 3.3238 | -- | -- | -- |
| isvd_r128_f0.01_qr64 | 16384 | pg19-val | 16 | 3.3617 | +0.0379 [+0.0315, +0.0448] | 0.00214 | yes |
| isvd_r128_f0.01_tol | 16384 | pg19-val | 16 | 3.3617 | +0.0380 [+0.0317, +0.0447] | 0.00178 | yes |
| isvd_r128_noguard | 16384 | pg19-val | 16 | 4.0119 | +0.6881 [+0.2993, +1.3304] | 0.976 | no |
| isvd_r128_qr64 | 16384 | pg19-val | 16 | 3.4087 | +0.0849 [+0.0674, +0.1087] | 0.997 | no |
| isvd_r128_tol | 16384 | pg19-val | 16 | 3.4075 | +0.0838 [+0.0667, +0.1074] | 0.996 | no |
