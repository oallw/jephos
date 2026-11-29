"""Where benchmark results, journals and figures live.

`JEPHOS_BENCH_RESULTS` and `JEPHOS_BENCH_CACHE` move results and journals elsewhere (bench/run.py sets them for smoke runs, so a
tiny run never lands in bench/results or mixes with the committed runs' journals). The report always reads bench/results.
`JEPHOS_BENCH_FIGURES` sends the drawn figures elsewhere (`run.py report --check` draws them into a temporary directory to compare
with the committed ones); `COMMITTED_FIGURES` is always bench/figures.
"""

from __future__ import annotations

import os
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("JEPHOS_BENCH_RESULTS") or BENCH / "results")
CACHE = Path(os.environ.get("JEPHOS_BENCH_CACHE") or BENCH / ".cache")
COMMITTED_FIGURES = BENCH / "figures"
FIGURES = Path(os.environ.get("JEPHOS_BENCH_FIGURES") or COMMITTED_FIGURES)
