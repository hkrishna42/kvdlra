"""CI-runner diagnostic for the three Linux-only failures. Prints JSON lines; no asserts."""
# ruff: noqa: E402

import json
import os
import platform
import sys

import torch

sys.path[:0] = ["src", "."]
from tests.test_orth_guard import ratchet_stream

from kvdlra.tracker import isvd
from kvdlra.tracker.isvd import _augment, orth_error


def env():
    cap = torch.backends.cpu.get_cpu_capability()
    return {
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "cap": cap,
        "machine": platform.machine(),
        "env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "MKL_CBWR",
                "ATEN_CPU_CAPABILITY",
                "MKL_ENABLE_INSTRUCTIONS",
            )
        },
    }


def orth_trace(t=200 * 16, seed=0, verbose=True):
    m = ratchet_stream(t=t, seed=seed)
    u = b = None
    worst, first_bad, rows = 0.0, None, []
    for i, start in enumerate(range(0, m.shape[1], 16)):
        blk = m[:, start : start + 16]
        if u is None:
            u, b, _ = isvd.isvd_step(None, None, blk, 256)
            continue
        u_aug, b_fac, r_old = _augment(u, b, blk)
        q = u_aug[:, r_old:]
        raw_uloc, sigma, _ = torch.linalg.svd(b_fac, full_matrices=False)
        row = {
            "i": i,
            "r": u.shape[1],
            "m": q.shape[1],
            "orth_u_in": orth_error(u),
            "qtu": float((u.mT @ q).abs().max()) if q.numel() else 0.0,
            "orth_q": orth_error(q) if q.numel() else 0.0,
            "orth_uaug": orth_error(u_aug),
            "orth_uloc_raw": orth_error(raw_uloc),
            "cond_bfac": float(sigma[0] / sigma[-1]) if float(sigma[-1]) > 0 else float("inf"),
        }
        u, b, _ = isvd.isvd_step(u, b, blk, 256)
        row["orth_u_out"] = orth_error(u)
        worst = max(worst, row["orth_u_out"])
        if first_bad is None and row["orth_u_out"] > 1e-3:
            first_bad = i
        if verbose and (i < 3 or i % 25 == 0 or (first_bad is not None and i <= first_bad + 3)):
            rows.append(row)
    return {
        "max": worst,
        "first_bad": first_bad,
        "fallbacks": isvd.FALLBACKS,
        "nonorth": isvd.NONORTHONORMAL,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps({"env": env()}))
    if "--orth" in sys.argv:
        for seed in (0, 1, 2):
            out = orth_trace(seed=seed, verbose=(seed == 0))
            print(json.dumps({"orth_seed": seed, **{k: v for k, v in out.items() if k != "rows"}}))
            for r in out["rows"]:
                print(json.dumps(r))
    if "--golden" in sys.argv:
        from tests.test_golden_cache import _run

        print(json.dumps({"golden": _run()}))


def golden_guard() -> dict[str, object]:
    """The golden's r64 run with a diag row per absorb: did the cache's orth guard fire?"""
    from tests import test_golden_cache as g

    from kvdlra.cache import BugStreamingCache
    from kvdlra.eval.frontier import _prefill_chunked

    model = g._tiny_llama()
    cache = BugStreamingCache(
        model, coord_budget=g.T + g.RECENT_WINDOW + g.ABSORB_BLOCK, diag_every=1, **g.CONFIG
    )
    ids = torch.randint(0, 256, (1, g.T), generator=torch.Generator().manual_seed(g.STREAM_SEED))
    with torch.no_grad(), cache.attach(model):
        _prefill_chunked(model, cache, ids, g.CHUNK)
    rows = cache.drain_diag()
    return {
        "rows": len(rows),
        "max_orth_k": max(r["orth_err_k"] for r in rows),
        "max_orth_v": max(r["orth_err_v"] for r in rows),
        "fixed": sum(bool(r["fixed_k"]) or bool(r["fixed_v"]) for r in rows),
    }


if "--golden-guard" in sys.argv:
    print(json.dumps({"golden_guard": golden_guard()}))
