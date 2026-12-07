"""Shared model/vendor/seed options for the repeat-run benchmarks, and where their results go."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

from paths import RESULTS

from jephos import CostCappedBackend, Limits
from jephos.backend.base import Backend
from jephos.backend.direct_http import DirectHttpBackend
from jephos.backend.vendors import VENDORS

DEFAULT_MODEL = "jev-1.14.0"
DEFAULT_PRICE_PER_MTOK = 0.042


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=0, help="selects which claims are sampled")
    parser.add_argument("--vendor", default="typesafe", help="typesafe (default), subq or openrouter")
    parser.add_argument("--model", default=None, help="vendor model id; default is the TypeSafe Jev model")
    parser.add_argument("--price-per-mtok", type=float, default=DEFAULT_PRICE_PER_MTOK, help="USD per million input tokens")
    parser.add_argument("--out", type=Path, default=None, help="result file; default depends on bench, model and seed")


def model_id(args: argparse.Namespace) -> str:
    return args.model or (VENDORS[args.vendor].default_model or "")


def make_backend(args: argparse.Namespace) -> CostCappedBackend:
    inner: Backend
    if args.vendor == "typesafe" and args.model is None:
        inner = DirectHttpBackend()
    else:
        # SubQ allows 1,200 requests a minute; eight in flight on one-question requests goes over it.
        limits = Limits(max_in_flight=4) if args.vendor == "subq" else None
        inner = DirectHttpBackend(vendor=args.vendor, model=args.model, limits=limits)
    return CostCappedBackend(inner, max_usd=args.max_usd, price_per_mtok=args.price_per_mtok)


def is_primary(args: argparse.Namespace, default_size: int, size: int) -> bool:
    """The Jev seed-0 run at the default sample size is the headline result and keeps the original file and layout."""
    return args.vendor == "typesafe" and model_id(args) == DEFAULT_MODEL and args.seed == 0 and size == default_size


def out_path(args: argparse.Namespace, bench: str, primary: bool) -> Path:
    if args.out is not None:
        return args.out
    if primary:
        return RESULTS / f"{bench}.json"
    slug = re.sub(r"[^a-z0-9.]+", "-", model_id(args).lower()).strip("-")
    return RESULTS / "runs" / f"{bench}.{slug}.seed{args.seed}.json"


def run_cost(input_tokens: int, reported: float | None, price_per_mtok: float) -> float:
    """The service's reported cost when there is one, otherwise input tokens at the stated price."""
    return reported if reported is not None else input_tokens * price_per_mtok / 1e6


def items_path(result: Path) -> Path:
    """The per-item sidecar of a result file: same stem, `.items.json.gz`."""
    return result.with_name(result.stem + ".items.json.gz")


def write_items(result: Path, per_item: dict) -> Path:
    """Compact, deterministic gzip JSON (no timestamp in the header), so a rerun with the same answers is byte-identical."""
    path = items_path(result)
    path.write_bytes(gzip.compress(json.dumps(per_item, separators=(",", ":")).encode("utf-8"), mtime=0))
    return path


def read_items(result: Path) -> dict:
    return json.loads(gzip.decompress(items_path(result).read_bytes()))
