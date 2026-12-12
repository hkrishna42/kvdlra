## Perplexity — hygiene_table4_qwen_r128
<!-- source: results/hygiene_table4_qwen_r128/pplw.jsonl (96 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `isvd_r128_tol`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| isvd_r128_tol | 16384 | pg19-val | 16 | 3.4075 | -- | -- | -- |
| full | 16384 | pg19-val | 16 | 3.3238 | -0.0838 [-0.1074, -0.0667] | 0.996 | no |
| isvd_r128_f0.01_qr64 | 16384 | pg19-val | 16 | 3.3617 | -0.0459 [-0.0711, -0.0280] | 0.365 | no |
| isvd_r128_f0.01_tol | 16384 | pg19-val | 16 | 3.3617 | -0.0458 [-0.0711, -0.0281] | 0.362 | no |
| isvd_r128_noguard | 16384 | pg19-val | 16 | 4.0119 | +0.6043 [+0.2192, +1.2471] | 0.959 | no |
| isvd_r128_qr64 | 16384 | pg19-val | 16 | 3.4087 | +0.0011 [+0.0001, +0.0024] | 3.07e-21 | yes |
