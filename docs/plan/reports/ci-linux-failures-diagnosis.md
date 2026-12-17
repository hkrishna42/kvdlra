# CI on Linux: the three failing tests, diagnosed (2026-12-13)

CI job "lint + typecheck + tests (CPU)" has failed on `main` since 2026-09-19. Lint and mypy pass.
On the Linux runner the same three tests fail every time. On the owner's Mac all three pass
(`make test` 688 passed, 9 skipped at bfea4f9). Nothing was changed: no tolerance, no κ, no
golden, no source. This report gives the evidence, and the owner makes the decisions.

| test | verdict | owner decision needed |
|---|---|---|
| `test_orth_guard.py::test_shipped_step_stays_below_fix_tol` | **Real.** The shipped step loses orthonormality on every platform; x86 roundoff only brings the onset earlier | fix the step, or re-scope the tripwire (DECISIONS) |
| `test_golden_cache.py::test_r64_cpu_bit_identity` | **Platform numerics.** A Mac-only bit-identity golden | which platform(s) the golden binds to (DECISIONS) |
| `test_kernel_path.py::test_bf16_calibration_of_the_near_tie_margin` | **Platform numerics, and a pre-registration matter.** κ is 8 on the Mac, 16 under x86 MKL | does a Linux reading trigger A2.3's revision branch? (stopped here, per the prereg) |

None of these is a regression. Each test failed in the first CI run that contained it: the golden
at 6b10277 (run 35420239508), the orth test at de03c61 (35424872975) and κ at 48d73c9
(35672699271). The last green CI run was ee8c0ab on 2026-09-09, before any of the three existed.

## How the evidence was gathered

The diagnostic branch `diag/linux-numerics` will never be merged. It runs the CI setup and then
`diag/ci_diag.py` on three runners per push (runs 49071596634 and 49072139457):

- **Runners:** AMD EPYC 9V74 and Intel Xeon Platinum 8573C, both AVX-512, 4 vCPU, torch
  2.11.0. **Mac:** M1 Pro, Accelerate BLAS.
- **Settings tried:** each one alone and then all together: 1 thread, `ATEN_CPU_CAPABILITY=default`,
  `MKL_CBWR=COMPATIBLE`, `MKL_ENABLE_INSTRUCTIONS=AVX2`.
- **Determinism:** the numbers are deterministic for a given CPU model and setting. Two AMD jobs
  in two runs gave identical output.

**A CI-setup fact that is not the cause.** `uv.lock` is gitignored, so the first `uv run`
step in `ci.yml` re-resolves and replaces the pinned `torch==2.11.0+cpu` with
`torch==2.11.0+cu130`, plus about 2 GB of NVIDIA wheels. CI therefore tests a wheel other than
the one it pins. However, the `+cpu` and `+cu130` builds gave bit-identical results on every
probe here, so this does not cause the failures. It is listed under follow-ups.

## Test 3: orthonormality tripwire. Verdict: real

The test asserts that the bare `isvd_step` keeps `‖UᵀU − I‖_F < 1e-3` over 200 blocks of
`ratchet_stream`. Max `‖UᵀU − I‖_F` per platform:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Mac, 200 blocks | 2.4e-4 | 2.4e-4 | 2.4e-4 |
| Linux AMD, 200 blocks (default) | 50.4 (crosses 1e-3 at block 129) | 46.1 (138) | 3.6e-4 |
| Linux Intel, 200 blocks (default) | 62.7 (114) | 51.4 (131) | 8.2e-2 (184) |
| Linux, every setting above (1 thread, ATen default, CBWR, AVX2, all of them) | 50–64 | 36–54 | 3–6e-4 |
| **Mac, 3000 blocks** (each run stopped once the error passed 10) | **> 10 (crosses 1e-3 at block 2006)** | **> 10 (1654)** | **> 10 (1824)** |

- **Mechanism.** It comes from the per-step trace in `diag/ci_diag.py`.
  - `_augment` removes the block's component along U as if UᵀU = I. Once E = UᵀU − I is
    non-zero, the admitted residual directions q keep a component inside span(U), and
    `[U | q] @ u_loc` folds that component back into E.
  - On AMD seed 0, `max|Uᵀq|` grows from 1e-6 (block 25) to 7e-5 (block 100), then 7e-4
    (block 125), then 0.84 (block 150).
  - Meanwhile the SVD factors stay orthonormal: `u_loc` at ~1.6e-5 and q at ~2e-6. No driver
    fallback or left-factor repair ever fires (`FALLBACKS = NONORTHONORMAL = 0`). The leak is
    in the projection, not in LAPACK.
- **The Mac fails too.** On the Mac, E grows steadily: 2.4e-4 at block 200, 5.6e-4 at 1000,
  9.9e-4 at 2000. It then runs away to about 10, on all three seeds.
  - Injecting a random perturbation that leaves E = 1.6e-3 at block 100 also sends it to
    45 by block 129.
  - So the step has no orthonormality floor on any platform. At comparable E (blocks
    50–100), `max|Uᵀq|` is about 50× larger on x86 than on the Mac, which brings the onset
    from about block 1700 forward to about block 110–150.
- **The test docstring needs correcting.** Its "holds at roundoff … 6.9e-4 at 1400" was
  measured on the Mac and is true there only up to about block 1650.
- **What this does to the claims.** It is consistent with the settled fact "U has no
  orthogonality guard; divergence is loss of orthonormality". The production cache's guard
  (`orth_fix_tol=1e-3`) repairs it. What fails is the narrower claim, in the test and its
  docstring, that "the guard never fires" on the shipped step.
- **Options (owner).**
  - (i) Make the step keep U orthonormal. For example, re-orthonormalize the residual against
    a QR'd U, or orthonormalize `u_new` every step. Either changes the tracker's numerics, so
    it needs a golden regeneration and a DECISIONS entry.
  - (ii) Keep the step and record the finding. Re-scope the tripwire so it asserts what holds
    on every platform: the guard catches the runaway. The bare-step claim then becomes "stays
    below fix_tol for N blocks on platform P". That loosens the test, so it is only the
    owner's call.
- **Recommendation:** (ii) plus a DECISIONS entry, because the project is closing and the
  guarded path is what every pod ran. Choose (i) instead if any further run is planned that
  uses the bare step.

## Test 1: r64 golden bit-identity. Verdict: platform numerics

The golden was generated on the Mac. It records `"device": "cpu"` but not the architecture or
the BLAS. The test compares at `abs=1e-6`, which is a same-platform check by construction.

| platform / setting | hh_seeded | k_abs |
|---|---|---|
| Mac (golden) | 8 | 65778.6306 |
| Intel default | 8 | 65783.6385 |
| AMD default | 3 | 65799.7184 |
| AMD 1 thread | 12 | 65818.4023 |
| Intel AVX2-only | 15 | 65818.0051 |
| AMD or Intel, 1 thread + ATen default + MKL_CBWR=COMPATIBLE | 3 | 65805.0540 (identical on both) |

- **Not the orthonormality divergence.** The cache's orth guard never fires in this run on any
  platform: 136 diag rows, max `orth_err` 5.9–6.8e-5 on Linux against 6.0e-5 on the Mac.
- **The cause is roundoff.** Platform roundoff in the bf16/fp32 matmuls flips discrete
  surprise-tier selections. That is why `hh_seeded` comes out 3, 8, 12 or 15, and the
  reconstructed-middle checksums move by about 0.05 %.
- **No Linux setting reproduces the Mac golden.** The fully pinned setting gives the same
  checksums on AMD and Intel, so a Linux golden is possible under that pin.
- **Options (owner, each needs the DECISIONS entry the test's docstring requires).**
  - (a) Record the golden's platform (arm64/Accelerate). The test then compares only on that
    platform and skips with a reason elsewhere. The tripwire keeps its meaning on the machine
    where the cleanup ran.
  - (b) Add a second golden for Linux, generated at ee8c0ab under the pinned setting, with CI
    exporting those three variables.

## Test 2: bf16 near-tie calibration. Verdict: platform numerics, and a pre-registration matter

| platform / setting | ρ̂ | κ_raw = 4ρ̂ | κ |
|---|---|---|---|
| Mac (frozen in prereg/kernel_smoke.md A2.3) | 1.9845 | 7.94 | 8 |
| AMD default | 2.1603 | 8.64 | 16 |
| Intel default | 2.1974 | 8.79 | 16 |
| 1 thread + ATen default + CBWR (both CPUs) | 2.3167 | 9.27 | 16 |
| Intel, ATen default | 2.4265 | 9.71 | 16 |
| **AMD or Intel, MKL_CBWR=COMPATIBLE** (and AMD with ATen default) | **1.9845** | 7.94 | 8 |

- **The prereg anticipated this.** `prereg/kernel_smoke.md:869-871` calls κ = 8
  "boundary-passing" and says κ "must be re-read … if the CPU numeric stack (torch / BLAS)
  changes". The x86 MKL stack is such a change.
- **I stopped there**, per the test's message and the constraint: κ was not changed.
- **Owner decision.** Either:
  - the Linux reading triggers A2.3's revision branch, `M = 16 u · top1`. Note that
    `kernel_smoke2` was already launched and read under κ = 8; or
  - the calibration is bound to the stack it was frozen on. MKL_CBWR=COMPATIBLE reproduces
    ρ̂ = 1.9845 exactly on both runner CPUs, so CI could pin it.

  Either way, it is recorded in DECISIONS.

**No single setting turns CI green.** MKL_CBWR=COMPATIBLE fixes test 2 only. Tests 1 and 3
still fail under it.

## Follow-ups (not fixed here)

- `ci.yml`: the first `uv run` re-syncs the venv and swaps in the CUDA torch build. Use
  `.venv/bin/python`, or `uv run --no-sync`, after the explicit installs.
- **The pre-commit mypy hook (`uv run mypy`) downloaded about 80 MB of wheels without
  approval.** In a worktree with no `.venv`, it created one and fetched them from PyPI again
  during this diagnosis. It is the same incident as the note lane's. I removed the stray
  `.venv` and made later commits with
  `UV_NO_SYNC=1 UV_PROJECT_ENVIRONMENT=<main checkout>/.venv`.
