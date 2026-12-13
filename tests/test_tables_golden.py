"""`make tables` regenerates the paper-v1 tables: the build output must equal the
hand-transcribed golden (docs/plan/paper-v1-tables.md), byte for byte, and the seven
committed .tex deliverables must be exactly what the current build emits. Also the
`retrieval` subcommand (`make filler`), on a two-pod trials.jsonl fixture."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tables

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN = REPO_ROOT / "docs" / "plan" / "paper-v1-tables.md"
COMMITTED = REPO_ROOT / "docs" / "paper" / "tables"


def _build(out: Path) -> None:
    """Build into a throwaway dir, from any cwd (CI runs pytest from the repo root,
    `make test` from wherever the user stands)."""
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "tables.py"), "build", "--out", str(out)],
        check=True,
    )


def test_make_tables_matches_golden(tmp_path: Path) -> None:
    out = tmp_path / "tables"
    _build(out)
    got = "".join(p.read_text() for p in sorted(out.glob("table*.md")))
    assert got == GOLDEN.read_text()


def test_committed_tex_files_are_the_built_ones(tmp_path: Path) -> None:
    """The .tex deliverables are generated, never maintained: a stale committed file
    is a hand-edited paper table, which is what `make tables` exists to prevent."""
    out = tmp_path / "tables"
    _build(out)
    built = sorted(out.glob("table*.tex"))
    assert [p.name for p in built] == [f"table{n}.tex" for n in (1, 2, 3, 6, 7, 8, "_baselines")]
    for p in built:
        assert (COMMITTED / p.name).read_text() == p.read_text(), p.name


def test_tex_bolds_and_escapes() -> None:
    """The markdown is the contract; the .tex mirror must carry the same emphasis and
    survive the underscores every arm and task name contains."""
    assert tables._tex("**1.00 (12/12)**") == r"\textbf{1.00 (12/12)}"
    assert tables._tex("niah_multikey") == r"niah\_multikey"


R64, Q4 = "bugSseed-r64-h256", "bugSseed-r64-h256-q4"


def _trials(
    d: Path, cells: dict[tuple[str, str], tuple[int, int]], error: str | None = None
) -> Path:
    """A results/<pod> dir holding only trials.jsonl: k hits out of n per (arm, task)."""
    d.mkdir()
    rows = [
        {
            "arm": a,
            "task": t,
            "ctx": 16384,
            "seed": i // 6,
            "trial": i % 6,
            "hit": int(i < k),
            "error": error if i == 0 else None,
        }
        for (a, t), (k, n) in cells.items()
        for i in range(n)
    ]
    (d / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_retrieval_renders_the_filler_realism_contrast(tmp_path: Path) -> None:
    """prereg/filler_realism.md "Primary contrast" + "Decision rule", as amended: Wilson per
    cell, drop = cycled - real with a Newcombe interval, Fisher two-sided, Holm over the
    {r64, q4} x {non-vt} family at the realised m (secondary), vt and `full` descriptive."""
    real = _trials(tmp_path / "real", {
        (R64, "niah_single"): (3, 12), (R64, "niah_multikey"): (1, 12), (R64, "vt"): (0, 12),
        (Q4, "niah_single"): (0, 12), ("full", "niah_single"): (12, 12),
    })  # fmt: skip
    cyc = _trials(tmp_path / "cyc", {
        (R64, "niah_single"): (12, 12), (R64, "niah_multikey"): (12, 12), (R64, "vt"): (8, 12),
        ("full", "niah_single"): (12, 12),
    })  # fmt: skip
    out = tmp_path / "filler.md"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "tables.py"), "retrieval",
         "--pods", str(real), str(cyc), "--out", str(out)],
        check=True,
    )  # fmt: skip
    text = out.read_text()
    rows = {
        (c[1], c[2]): c[3:-1]
        for c in ([x.strip() for x in ln.split("|")] for ln in text.splitlines())
        if len(c) > 3 and c[1] in (R64, Q4, "full")
    }
    single, mk, vt = rows[(R64, "niah_single")], rows[(R64, "niah_multikey")], rows[(R64, "vt")]
    assert single[:2] == ["3/12 [0.089, 0.532]", "12/12 [0.758, 1.000]"]
    assert single[2].startswith("+0.750 [") and single[5] == "fires"
    assert float(single[3]) == pytest.approx(3.4e-4, rel=0.02)  # Fisher, raw
    assert float(single[4]) == pytest.approx(3.4e-4, rel=0.02)  # Holm rank 2 of m=2: x1
    assert float(mk[4]) == pytest.approx(2 * 9.6e-6, rel=0.02)  # Holm rank 1 of m=2: x2
    assert vt[4:] == ["descriptive", "descriptive"] and float(vt[3]) < 0.01  # Amendment 2
    assert rows[(Q4, "niah_single")][1:] == ["not run", "--", "--", "not computed", "not computed"]
    full = ["+0.000 [-0.242, +0.242]", "1.00e+00", "descriptive", "descriptive"]
    assert rows[("full", "niah_single")][2:] == full
    assert "m=2" in text and "prereg/filler_realism.md" in text


def test_retrieval_refuses_an_error_row(tmp_path: Path) -> None:
    """A1.2: a cell with error rows is outside the decision rule -- refuse loudly rather
    than render a contrast over trials the arm never answered."""
    real = _trials(tmp_path / "real", {(R64, "niah_single"): (3, 12)}, error="RuntimeError")
    cyc = _trials(tmp_path / "cyc", {(R64, "niah_single"): (12, 12)})
    with pytest.raises(SystemExit, match="error"):
        tables.retrieval_table(real, cyc, tmp_path / "x.md")
