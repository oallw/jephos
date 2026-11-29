"""CLINC150 `label` reshapes against the all-options brute force, as paired differences from the journaled judgments.

Every item is scored right or wrong under the brute force (Choice over all 150 intents) and under a reshape that shows it only
its k nearest intents (by embedding, or by a TF-IDF classifier). The difference in accuracy is the mean per-item difference with
a bootstrap interval over items, far tighter than comparing two accuracies. Only in-scope utterances count. The same table is
printed for the brute force re-asked with the options in shuffled order, a reference for how far two runs of one setting differ.

    uv run --group bench python bench/run.py run paired-label

Offline: asks are rebuilt as the original scripts build them and looked up by digest in bench/.cache; no backend is used. Needs
the BAAI/bge-small-en-v1.5 embedding model and the CLINC150 dataset in the local caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from clinc150_choice import QUESTION, load_splits  # noqa: E402
from clinc150_shortlist import train_classifier  # noqa: E402
from common import CACHE, choice_asks, read_journal  # noqa: E402
from label_fit import ranked_options  # noqa: E402
from paired import exact_mcnemar_p, paired_difference  # noqa: E402
from paths import RESULTS  # noqa: E402

from jephos.primitives.label import build_asks  # noqa: E402
from jephos.schema import ChoiceQ, digest  # noqa: E402

OUT = RESULTS / "paired-label.json"
# Journals holding reshape answers; a question digest identifies the question wherever it was journaled.
RESHAPE_JOURNALS = (
    "clinc150-embedshortlist*.jsonl",
    "label-estimators-clinc150-k*.jsonl",
    "clinc150-shortlist*.jsonl",
)
# name -> slice of the seed-0 test permutation, option counts, and how the nearest options are ranked
SETS = {
    "results_600": {"items": (0, 600), "ks": (5, 10, 20, 40, 80), "ranker": "embedding"},
    "reshape_2000": {"items": (400, 2400), "ks": (5, 10, 20, 40), "ranker": "embedding"},
    "classifier_5500": {"items": (0, 5500), "ks": (5, 10, 20), "ranker": "classifier"},
}


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def classifier_ranking(texts: list[str], intents: list[str]) -> dict[str, list[str]]:
    model = train_classifier(intents)
    proba = model.predict_proba(texts)
    classes = [str(c) for c in model.classes_]
    return {t: [classes[j] for j in sorted(range(len(classes)), key=lambda j: -proba[i, j])] for i, t in enumerate(texts)}


def compare(items: list[tuple[str, str]], right_a: dict[str, bool], right_b: dict[str, bool]) -> dict:
    """Paired accuracy difference (a minus b) over the in-scope items both runs answered, plus the discordant counts."""
    rows = [t for t, g in items if g != "oos" and t in right_a and t in right_b]
    a = [right_a[t] for t in rows]
    b = [right_b[t] for t in rows]
    n = len(rows)
    interval = paired_difference([float(x) for x in a], [float(y) for y in b], clusters=rows)
    p_a, p_b = sum(a) / n, sum(b) / n
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    return {
        "n_in_scope": n,
        "accuracy_a": round(p_a, 4),
        "accuracy_b": round(p_b, 4),
        "difference_a_minus_b": interval.rounded(4)[0],
        "paired_95_interval": interval.rounded(4)[1:],
        "unpaired_95_halfwidth": round(1.96 * math.sqrt(p_a * (1 - p_a) / n + p_b * (1 - p_b) / n), 4),
        "only_a_right": only_a,
        "only_b_right": only_b,
        "both_right": sum(x and y for x, y in zip(a, b, strict=True)),
        "both_wrong": sum(not x and not y for x, y in zip(a, b, strict=True)),
        "mcnemar_exact_p": round(exact_mcnemar_p(only_a, only_b), 4),
    }


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__.splitlines()[0])


def main() -> None:
    build_parser().parse_args()
    test_all, _, intents = load_splits(0)
    gold = dict(test_all)
    question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in intents})
    all_texts = [t for t, _ in test_all]
    asks, groups = choice_asks(all_texts, question)
    brute_digest = {t: digest(a.question) for a in asks for t in groups[a.key]}

    base, _ = read_journal(CACHE / "clinc150-base.jsonl")
    shuffled, _ = read_journal(CACHE / "clinc150-shuffled.jsonl")
    reshaped: dict = {}
    for pattern in RESHAPE_JOURNALS:
        for path in sorted(CACHE.glob(pattern)):
            reshaped.update(read_journal(path)[0])

    def correct(journal: dict, digests: dict[str, str]) -> dict[str, bool]:
        return {t: journal[d].choice == gold[t] for t, d in digests.items() if d in journal}

    summary: dict = {"seed": 0, "metric": "top-1 accuracy on in-scope utterances", "sets": {}}
    rows: list[tuple[str, str, dict]] = []
    classifier_ranked: dict[str, list[str]] | None = None
    for name, spec in SETS.items():
        lo, hi = spec["items"]
        items = test_all[lo:hi]
        texts = [t for t, _ in items]
        if spec["ranker"] == "embedding":
            ranked = ranked_options(texts, intents)
        else:
            classifier_ranked = classifier_ranked or classifier_ranking(texts, intents)
            ranked = classifier_ranked
        brute = correct(base, {t: brute_digest[t] for t in texts})
        keys = [text_key(t) for t in texts]
        rendered = dict(zip(keys, texts, strict=True))
        out: dict = {"items": f"test[{lo}:{hi}] of the seed-0 permutation", "ranker": spec["ranker"], "options": {}}
        for k in spec["ks"]:
            k_asks = build_asks(keys, rendered, question, {text_key(t): ranked[t][:k] for t in texts})
            k_digest = {rendered[a.key]: digest(a.question) for a in k_asks}
            result = compare(items, correct(reshaped, k_digest), brute)
            result["n_items_journaled"] = sum(d in reshaped for d in k_digest.values())
            out["options"][str(k)] = result
            rows.append((name, f"{k} nearest", result))
        summary["sets"][name] = out

    reasked = {t: d for t, d in brute_digest.items() if d in shuffled}
    result = compare(test_all, correct(shuffled, reasked), correct(base, reasked))
    summary["option_order_repeat"] = {
        "note": "the all-options question re-asked with the options in shuffled order (a: shuffled, b: original order)",
        **result,
    }
    rows.append(("option_order_repeat", "shuffled vs original", result))
    summary["not_available"] = {
        "fitted_plan_vs_80_options": "the fitted-plan run is not journaled; no question digest is answered twice in any journal"
    }

    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"{'set':<20}{'run':<22}{'n':>5}{'acc a':>7}{'acc b':>7}{'diff':>9}{'95% interval':>20}{'only a':>7}{'only b':>7}{'p':>7}"
    )
    for name, label, r in rows:
        low, high = r["paired_95_interval"]
        print(
            f"{name:<20}{label:<22}{r['n_in_scope']:>5}{r['accuracy_a']:>7.3f}{r['accuracy_b']:>7.3f}"
            f"{r['difference_a_minus_b']:>+9.4f}{f'[{low:+.4f}, {high:+.4f}]':>20}{r['only_a_right']:>7}{r['only_b_right']:>7}"
            f"{r['mcnemar_exact_p']:>7.3f}"
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
