## Perplexity — hygiene_table4_llama
<!-- source: results/hygiene_table4_llama/pplw.jsonl (64 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `isvd_r256_tol`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| isvd_r256_tol | 16384 | pg19-val | 16 | 3.4200 | -- | -- | -- |
| full | 16384 | pg19-val | 16 | 3.4003 | -0.0196 [-0.0239, -0.0153] | 4.83e-10 | yes |
| isvd_r256_noguard | 16384 | pg19-val | 16 | 3.4216 | +0.0016 [+0.0007, +0.0025] | 3.6e-23 | yes |
| isvd_r256_qr64 | 16384 | pg19-val | 16 | 3.4206 | +0.0006 [-0.0001, +0.0014] | 3.88e-24 | yes |
