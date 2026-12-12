## Perplexity — hygiene_table4_llama
<!-- source: results/hygiene_table4_llama/pplw.jsonl (64 per-window rows; corpus: pg19-val) -->
<!-- cell: bits/token = mean over windows of nll_sum_nats / (ntok * ln 2) -->
<!-- delta: paired per window against `full`, mean [bootstrap 95% CI, 10k resamples] -->
<!-- TOST: two one-sided t-tests at +/-0.05 bits/token on the per-window differences; p is the larger one-sided p-value, equivalent at p < 0.05 -->

| arm | ctx | corpus | windows | bits/token | delta bits [95% CI] | TOST p | equivalent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full | 16384 | pg19-val | 16 | 3.4003 | -- | -- | -- |
| isvd_r256_noguard | 16384 | pg19-val | 16 | 3.4216 | +0.0212 [+0.0169, +0.0254] | 9.45e-10 | yes |
| isvd_r256_qr64 | 16384 | pg19-val | 16 | 3.4206 | +0.0203 [+0.0158, +0.0246] | 8.8e-10 | yes |
| isvd_r256_tol | 16384 | pg19-val | 16 | 3.4200 | +0.0196 [+0.0153, +0.0239] | 4.83e-10 | yes |
