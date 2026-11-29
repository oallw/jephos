"""Abt-Buy: line up two e-commerce product catalogues (abt.com, buy.com) against each other, a cheap benchmark for Match.

The Leipzig database group's benchmark: 1,081 Abt and 1,092 Buy product records with 1,097 gold matching pairs. Most pairs are
one-to-one, but 16 Abt records have several Buy partners and 5 Buy records have several Abt partners; `sample` draws left
records only from the 1,055 strictly one-to-one pairs, so every sampled left record has exactly one partner and no partner is
shared, leaving 1,036 draws once Buy records with a non-unique rendering are set aside. Records render as the product name
alone (Abt) or the name plus the manufacturer in brackets when present (Buy); ids, prices (empty in most rows) and the long
Abt descriptions are left out to keep each record short.

    PYTHONPATH=bench/lib uv run --group bench python bench/lib/entity_match.py [--seed 0] [--left 100] [--extra 100]

The archive is downloaded at first use to bench/.cache/entity_match/ and checked against a pinned SHA-256; delete that file
to re-download. No key is needed: this module only loads, samples and blocks.

License: the source page states "These datasets are made available by the database group of Prof. Erhard Rahm under the
Creative Commons license", linking CC BY 4.0, and asks for credit to the page and to Köpcke, Thor and Rahm, "Evaluation of
entity resolution approaches on real-world match problems", PVLDB 3(1), 2010. The records themselves are product listings
scraped from abt.com and buy.com; whether the CC grant covers the listings' text is not stated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import statistics
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from paths import BENCH

# Downloads stay in the real cache even when a smoke run moves the journals: they are pinned data, not results.
DOWNLOADS = BENCH / ".cache" / "entity_match"
URL = "https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip"
SHA256 = "b9ff2937d97371b7a00b0a97033213bfbdee24e8f1a0718a41ea8364472a8ff8"
ARCHIVE = DOWNLOADS / "Abt-Buy.zip"
AMAZON_GOOGLE_URL = "https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip"
AMAZON_GOOGLE_SHA256 = "fcd72e223d51ce5b0d6b1d68034a438ba95cf2940431e209a57910b067cc4811"
AMAZON_GOOGLE_ARCHIVE = DOWNLOADS / "Amazon-GoogleProducts.zip"
DATASETS = ("abt-buy", "amazon-google")
QUESTION = "Which buy.com product listing is the same product as this abt.com listing?"
CHARS_PER_TOKEN = 3.5
PAIR_OVERHEAD_TOKENS = 40


def _archive(dataset: str = "abt-buy") -> Path:
    url, sha256, archive = (
        (URL, SHA256, ARCHIVE) if dataset == "abt-buy" else (AMAZON_GOOGLE_URL, AMAZON_GOOGLE_SHA256, AMAZON_GOOGLE_ARCHIVE)
    )
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha256:
            raise RuntimeError(f"{url} has SHA-256 {digest}, expected {sha256}; the upstream file changed")
        archive.write_bytes(data)
    return archive


def _rows(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    # Abt.csv is cp1252 (a handful of ®, °, ± and soft hyphens), Buy.csv plain ASCII; cp1252 reads both.
    raw = archive.read(name)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    text = text.replace("\xad", "")
    return [{k: " ".join(v.split()) for k, v in row.items()} for row in csv.DictReader(io.StringIO(text))]


def render_abt(row: dict[str, str]) -> str:
    return row["name"]


def render_buy(row: dict[str, str]) -> str:
    return f"{row['name']} ({row['manufacturer']})" if row["manufacturer"] else row["name"]


def _render_title(row: dict[str, str], key: str) -> str:
    return f"{row[key]} ({row['manufacturer']})" if row["manufacturer"] else row[key]


def load_pairs(dataset: str = "abt-buy") -> tuple[list[str], list[str], set[tuple[int, int]]]:
    """All Abt records (left), all Buy records (right), both in file order, and every gold pair as (left index, right index).

    The gold set is the published mapping as-is, so it includes the few one-to-many pairs.
    """
    if dataset == "amazon-google":
        with zipfile.ZipFile(_archive(dataset)) as archive:
            amazon = _rows(archive, "Amazon.csv")
            google = _rows(archive, "GoogleProducts.csv")
            mapping = _rows(archive, "Amzon_GoogleProducts_perfectMapping.csv")
        left_at = {row["id"]: i for i, row in enumerate(amazon)}
        right_at = {row["id"]: j for j, row in enumerate(google)}
        gold = {(left_at[m["idAmazon"]], right_at[m["idGoogleBase"]]) for m in mapping}
        return [_render_title(r, "title") for r in amazon], [_render_title(r, "name") for r in google], gold
    with zipfile.ZipFile(_archive()) as archive:
        abt = _rows(archive, "Abt.csv")
        buy = _rows(archive, "Buy.csv")
        mapping = _rows(archive, "abt_buy_perfectMapping.csv")
    left_at = {row["id"]: i for i, row in enumerate(abt)}
    right_at = {row["id"]: j for j, row in enumerate(buy)}
    gold = {(left_at[m["idAbt"]], right_at[m["idBuy"]]) for m in mapping}
    return [render_abt(r) for r in abt], [render_buy(r) for r in buy], gold


def strict_pairs(gold: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """The gold pairs whose left and right record both have no other partner, sorted."""
    left_degree = Counter(i for i, _ in gold)
    right_degree = Counter(j for _, j in gold)
    return sorted((i, j) for i, j in gold if left_degree[i] == 1 and right_degree[j] == 1)


def sample(
    seed: int, n_left: int, n_right_extra: int, dataset: str = "abt-buy"
) -> tuple[list[str], list[str], set[tuple[int, int]]]:
    """n_left left records drawn from the strictly one-to-one pairs, their partners plus n_right_extra distractor right records.

    Both sides are shuffled with the seed; the returned gold set holds exactly one (left, right) pair per left record, indexed
    into the returned lists. The 19 Buy records whose rendering another Buy record shares (6 names, mostly LG appliances
    without a model number) are never drawn, so no two right records read the same. Distractors may be partners of Abt
    records not drawn.
    """
    left_all, right_all, gold_all = load_pairs(dataset)
    copies = Counter(right_all)
    unique = [j for j in range(len(right_all)) if copies[right_all[j]] == 1]
    unique_set = set(unique)
    rng = random.Random(seed)
    chosen = rng.sample([(i, j) for i, j in strict_pairs(gold_all) if j in unique_set], n_left)
    partners = {j for _, j in chosen}
    distractors = rng.sample([j for j in unique if j not in partners], n_right_extra)
    left_ids = [i for i, _ in chosen]
    right_ids = sorted(partners) + distractors
    rng.shuffle(left_ids)
    rng.shuffle(right_ids)
    left_pos = {i: p for p, i in enumerate(left_ids)}
    right_pos = {j: p for p, j in enumerate(right_ids)}
    gold = {(left_pos[i], right_pos[j]) for i, j in chosen}
    assert len(gold) == n_left
    return [left_all[i] for i in left_ids], [right_all[j] for j in right_ids], gold


def nearest(left: list[str], right: list[str], k: int) -> list[list[int]]:
    """For each left record, the k right positions with the highest embedding cosine similarity, nearest first."""
    from clinc150_reshape import EMBEDDER
    from fastembed import TextEmbedding

    embedder = TextEmbedding(EMBEDDER)
    vectors_left = np.array(list(embedder.embed(left)))
    vectors_right = np.array(list(embedder.embed(right)))
    unit_left = vectors_left / np.linalg.norm(vectors_left, axis=1)[:, None]
    unit_right = vectors_right / np.linalg.norm(vectors_right, axis=1)[:, None]
    similarity = unit_left @ unit_right.T
    return [[int(j) for j in row[:k]] for row in np.argsort(-similarity, axis=1)]


def pair_tokens(left: list[str], right: list[str], pairs: list[tuple[int, int]]) -> float:
    """Estimated input tokens to judge each (left, right) pair on its own."""
    chars = sum(len(left[i]) + len(right[j]) for i, j in pairs)
    return chars / CHARS_PER_TOKEN + PAIR_OVERHEAD_TOKENS * len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--left", type=int, default=100)
    parser.add_argument("--extra", type=int, default=100)
    parser.add_argument("--price-per-mtok", type=float, default=0.042)
    args = parser.parse_args()

    left, right, gold = sample(args.seed, args.left, args.extra)
    print(f"left {len(left)}  right {len(right)}  gold pairs {len(gold)}")
    print(f"mean rendered length: left {statistics.mean(map(len, left)):.1f}  right {statistics.mean(map(len, right)):.1f} chars")
    print(f"duplicate renderings: left {len(left) - len(set(left))}  right {len(right) - len(set(right))}")

    all_pairs = [(i, j) for i in range(len(left)) for j in range(len(right))]
    tokens = pair_tokens(left, right, all_pairs)
    print(f"all pairs: {len(all_pairs)} pairs  {tokens:,.0f} tokens  ${tokens * args.price_per_mtok / 1e6:.4f}")

    ks = (1, 3, 5, 10, 20)
    order = nearest(left, right, max(ks))
    partner = dict(gold)
    for k in ks:
        hits = sum(partner[i] in row[:k] for i, row in enumerate(order))
        blocked = [(i, j) for i, row in enumerate(order) for j in row[:k]]
        tokens = pair_tokens(left, right, blocked)
        print(
            f"top-{k:<2}: recall {hits / len(left):.3f}  {len(blocked)} pairs  {tokens:,.0f} tokens"
            f"  ${tokens * args.price_per_mtok / 1e6:.4f}"
        )


if __name__ == "__main__":
    main()
