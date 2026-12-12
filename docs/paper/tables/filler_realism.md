## Filler realism — filler_realism vs filler_realism_cycle
<!-- pre-registration: prereg/filler_realism.md, 'Primary contrast' and 'Decision rule', as amended (A1.2 error rows, A1.3 control pod, A2 vt) -->
<!-- source: real = results/filler_realism/trials.jsonl, cycled = results/filler_realism_cycle/trials.jsonl; ctx 16384 -->
<!-- cell: hits/n [Wilson 95%]; `not run` = that pod has no such cell -->
<!-- drop: p_cycled - p_real, two independent samples (no pairing across fillers) [Newcombe 95%, method 10]; Fisher: exact, two-sided (scipy.stats.fisher_exact) -->
<!-- Holm (secondary; does not modify the rule): over the Fisher p of bugSseed-r64-h256, bugSseed-r64-h256-q4 x every task but vt (registered family 2 x 3 = 6, Amendment 2); here 6 members, Holm at the realised m=3; a member with no cycled cell is `not computed` -->
<!-- rule: fires when a member's drop is > 0.25 on point estimates; vt, `full` and the KIVI arms are descriptive -->
<!-- cycled side: the control pod (A1.3), not the archived paper-v1 reference rows the prereg's contrast names; an arm it did not run reads `not run` -->

| arm | task | real (filler_realism) | cycled (filler_realism_cycle) | drop [Newcombe 95%] | Fisher p | Holm p (secondary) | drop > 0.25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bugSseed-r64-h256 | niah_single | 3/12 [0.089, 0.532] | 12/12 [0.758, 1.000] | +0.750 [+0.378, +0.911] | 3.37e-04 | 3.37e-04 | fires |
| bugSseed-r64-h256 | niah_multikey | 1/12 [0.015, 0.354] | 12/12 [0.758, 1.000] | +0.917 [+0.553, +0.985] | 9.61e-06 | 1.92e-05 | fires |
| bugSseed-r64-h256 | niah_multivalue | 0/12 [0.000, 0.242] | 12/12 [0.758, 1.000] | +1.000 [+0.657, +1.000] | 7.40e-07 | 2.22e-06 | fires |
| bugSseed-r64-h256 | vt | 0/12 [0.000, 0.242] | 8/12 [0.391, 0.862] | +0.667 [+0.299, +0.862] | 1.35e-03 | descriptive | descriptive |
| bugSseed-r64-h256-q4 | niah_single | 0/12 [0.000, 0.242] | not run | -- | -- | not computed | not computed |
| bugSseed-r64-h256-q4 | niah_multikey | 0/12 [0.000, 0.242] | not run | -- | -- | not computed | not computed |
| bugSseed-r64-h256-q4 | niah_multivalue | 0/12 [0.000, 0.242] | not run | -- | -- | not computed | not computed |
| bugSseed-r64-h256-q4 | vt | 0/12 [0.000, 0.242] | not run | -- | -- | descriptive | descriptive |
| full | niah_single | 12/12 [0.758, 1.000] | 12/12 [0.758, 1.000] | +0.000 [-0.242, +0.242] | 1.00e+00 | descriptive | descriptive |
| full | niah_multikey | 12/12 [0.758, 1.000] | 12/12 [0.758, 1.000] | +0.000 [-0.242, +0.242] | 1.00e+00 | descriptive | descriptive |
| full | niah_multivalue | 11/12 [0.646, 0.985] | 12/12 [0.758, 1.000] | +0.083 [-0.169, +0.354] | 1.00e+00 | descriptive | descriptive |
| full | vt | 1/12 [0.015, 0.354] | 12/12 [0.758, 1.000] | +0.917 [+0.553, +0.985] | 9.61e-06 | descriptive | descriptive |
| quant-2bit-kivi | niah_single | 12/12 [0.758, 1.000] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi | niah_multikey | 6/12 [0.254, 0.746] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi | niah_multivalue | 6/12 [0.254, 0.746] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi | vt | 1/12 [0.015, 0.354] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi#chunk0 | niah_single | 12/12 [0.758, 1.000] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi#chunk0 | niah_multikey | 10/12 [0.552, 0.953] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi#chunk0 | niah_multivalue | 5/12 [0.193, 0.680] | not run | -- | -- | descriptive | descriptive |
| quant-2bit-kivi#chunk0 | vt | 2/12 [0.047, 0.448] | not run | -- | -- | descriptive | descriptive |
