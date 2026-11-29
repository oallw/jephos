"""CLINC150: a free classifier proposes a shortlist, Jev picks among its top-k instead of all 150.

Compares, on the same items as clinc150_choice.py: the classifier alone (TF-IDF + logistic regression trained on the train
split), and the shortlist-then-Choice shape for several k. Reports accuracy, input tokens per item, and the abstention threshold
fitted on a calibration sample.

    uv run --group bench python bench/run.py run clinc150-shortlist -- [--ks 5 10 20] [--max-usd 0.10]

Needs TYPESAFE_API_KEY. Resumable and spend-capped per k, like clinc150_choice.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

import anyio
import numpy as np
from clinc150_choice import CONFIG, DATASET, QUESTION, REVISION, TARGETS, load_splits
from common import CACHE, JEV_PRICE_PER_MTOK, resumable_run
from datasets import load_dataset
from metrics import brier, calibration_sweep, expected_calibration_error
from paths import RESULTS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from jephos.orchestration.runner import Ask
from jephos.schema import ChoiceQ

CAL_SIZES = (25, 50, 100, 200, 400)


def train_classifier(intents: list[str]) -> object:
    ds = load_dataset(DATASET, CONFIG, revision=REVISION)
    names = ds["train"].features["intent"].names
    rows = [(r["text"], names[r["intent"]]) for r in ds["train"] if names[r["intent"]] != "oos"]
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=20, max_iter=1000))
    model.fit([t for t, _ in rows], [g for _, g in rows])
    assert set(model.classes_) == set(intents)
    return model


def metrics_for(conf: list[float], ok: list[bool], gold: list[str]) -> dict:
    in_scope = [g != "oos" for g in gold]
    return {
        "top1_accuracy_in_scope": round(sum(o for o, s in zip(ok, in_scope, strict=True) if s) / sum(in_scope), 3),
        "ece": round(expected_calibration_error(conf, ok), 3),
        "brier": round(brier(conf, ok), 3),
    }


async def shortlist_run(
    texts: list[str], top: dict[str, list[str]], k: int, max_usd: float, pack_size: int, tag: str = "shortlist"
) -> tuple[dict, object]:
    asks = []
    for text in texts:
        payload = {"question": QUESTION, "item": text}
        criteria = {name: None for name in sorted(top[text][:k])}
        key = hashlib.sha256(f"{k}|{text}".encode()).hexdigest()
        asks.append(Ask(key=key, question=ChoiceQ(instructions=payload, criteria=criteria)))
    report = await resumable_run(
        asks, journal=CACHE / f"clinc150-{tag}{k}.jsonl", name=f"clinc150-{tag}{k}", pack_size=pack_size, max_usd=max_usd
    )
    by_text = {t: report.answers[a.key] for t, a in zip(texts, asks, strict=True) if a.key in report.answers}
    return by_text, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--test", type=int, default=5100)
    parser.add_argument("--cal", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.10, help="cap per k")
    parser.add_argument("--pack-size", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    test_all, _, intents = load_splits(args.seed)
    cal, test = test_all[: args.cal], test_all[args.cal : args.cal + args.test]
    items = cal + test
    texts = [t for t, _ in items]
    gold = {t: g for t, g in items}

    clf = train_classifier(intents)
    proba = clf.predict_proba(texts)
    classes = np.array(clf.classes_)
    order = np.argsort(-proba, axis=1)
    top = {t: [str(c) for c in classes[order[i]]] for i, t in enumerate(texts)}
    clf_conf = {t: float(proba[i, order[i, 0]]) for i, t in enumerate(texts)}
    class_index = {str(c): j for j, c in enumerate(classes)}
    row = {t: i for i, t in enumerate(texts)}

    def split(
        sample: list[tuple[str, str]], conf: dict[str, float], pick: dict[str, str]
    ) -> tuple[list[float], list[bool], list[str]]:
        rows = [(conf[t], pick[t] == g, g) for t, g in sample if t in pick]
        return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]

    summary: dict = {
        "dataset": f"{DATASET}/{CONFIG}@{REVISION}",
        "seed": args.seed,
        "n_cal": len(cal),
        "n_test": len(test),
        "variants": {},
    }
    rng = random.Random(args.seed + 2)

    def add(name: str, conf: dict[str, float], pick: dict[str, str], extra: dict) -> None:
        cal_c, cal_o, _ = split(cal, conf, pick)
        test_c, test_o, test_g = split(test, conf, pick)
        summary["variants"][name] = {
            "n_test_answered": len(test_c),
            **metrics_for(test_c, test_o, test_g),
            **extra,
            "by_target_precision": calibration_sweep((cal_c, cal_o), (test_c, test_o), TARGETS, CAL_SIZES, rng),
        }

    add("classifier_only", clf_conf, {t: top[t][0] for t in texts}, {"cost_per_1k_usd": 0.0})

    async def go() -> dict:
        out = {}
        for k in args.ks:
            out[k] = await shortlist_run(texts, top, k, args.max_usd, args.pack_size)
        return out

    results = anyio.run(go)
    for k, (answers, report) in results.items():
        recall = sum(gold[t] in top[t][:k] for t in texts if gold[t] != "oos") / sum(g != "oos" for g in gold.values())
        n = max(1, len(answers))
        add(
            f"shortlist_{k}",
            {t: a.confidence for t, a in answers.items()},
            {t: a.choice for t, a in answers.items()},
            {
                "shortlist_recall_in_scope": round(recall, 3),
                "cost_per_1k_usd": round(report.spent_usd / n * 1000, 4),
                "spent_usd": report.spent_usd,
                "stopped": report.stopped,
            },
        )
        add(
            f"shortlist_{k}_times_classifier",
            {t: a.confidence * float(proba[row[t], class_index[a.choice]]) for t, a in answers.items()},
            {t: a.choice for t, a in answers.items()},
            {
                "note": "confidence = Jev's confidence times the classifier's probability for Jev's pick",
                "cost_per_1k_usd": round(report.spent_usd / n * 1000, 4),
            },
        )
    base = json.loads((RESULTS / "clinc150-choice.json").read_text())
    summary["choice_over_150_reference"] = {
        "top1_accuracy_in_scope": base["top1_accuracy_in_scope"],
        "cost_per_1k_usd": round(base["base_run"]["spent_usd"] / (base["n_test_answered"] + base["n_cal_answered"]) * 1000, 4),
    }
    (RESULTS / "clinc150-shortlist.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: {m: v for m, v in d.items() if m != "by_target_precision"} for k, d in summary["variants"].items()}, indent=2
        )
    )
    print(JEV_PRICE_PER_MTOK)


if __name__ == "__main__":
    main()
