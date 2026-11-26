"""Banking77: 77 fine-grained intents of online-banking customer queries, a second many-option Choice next to CLINC150.

Only the test split (3,080 queries) is used. Intent names are kept exactly as the dataset spells them (`Refund_not_showing_up`,
`reverted_card_payment?`); the embedding shortlist humanizes them for similarity only.
"""

from __future__ import annotations

import random

from datasets import load_dataset

DATASET = "PolyAI/banking77"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
QUESTION = "Which intent does this online-banking customer query express?"


def load_test(seed: int) -> tuple[list[tuple[str, str]], list[str]]:
    """A seeded permutation of the test split as (query, gold intent), duplicates dropped, plus the 77 intent names."""
    ds = load_dataset(DATASET, revision=REVISION)
    names = ds["test"].features["label"].names
    texts, labels = ds["test"]["text"], ds["test"]["label"]
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    seen: set[str] = set()
    rows = []
    for i in order:
        if texts[i] not in seen:
            seen.add(texts[i])
            rows.append((texts[i], names[labels[i]]))
    return rows, list(names)
