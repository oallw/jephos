"""Route stale feature-flag call sites into keep_enabled / needs_review / keep_disabled.

Choice form: the three outcomes are named options, picked directly with no
rounding — unlike feature_flag_score.py's ordered rubric, `ChoiceQ.criteria`
is already `dict[name, description]`, so `label()` infers the outcomes
from it and needs no `outcomes=` argument at all. Same
call sites, same three outcome meanings, same question — imported from
feature_flag_score.py rather than duplicated. See
examples/feature_flag_choice_naive.py for the same task without jephos.

Run:
    uv run python examples/feature_flag_choice.py

replays the committed fixture (examples/feature_flag_choice_fixture.jsonl),
no API key needed. With TYPESAFE_API_KEY set, it calls the live API
instead. Add request/response debug logging with:
    JEPHOS_LOG_LEVEL=DEBUG uv run python examples/feature_flag_choice.py

Expected output:
    16 call sites, 4 request(s), 0 cache hit(s), 0.55s, 5159+652 tokens (in+out)

    keep_disabled: 1
    needs_review: 11
    keep_enabled: 4

    11 site(s) sent to review:
      checkout/api.py:12  (confidence=0.50)
      checkout/api.py:55  (confidence=0.82)
      cart/pricing.py:9  (confidence=0.80)
      checkout/templates.py:5  (confidence=0.51)
      checkout/shipping.py:22  (confidence=0.99)
      checkout/shipping.py:77  (confidence=0.96)
      checkout/refunds.py:60  (confidence=0.62)
      admin/tools.py:200  (confidence=0.40)
      checkout/inventory.py:33  (confidence=1.00)
      tests/test_checkout.py:14  (confidence=1.00)
      checkout/webhooks.py:19  (confidence=0.95)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from examples.feature_flag_score import CALL_SITES, QUESTION
from jephos import Probe, ReplayBackend, choice, label

FIXTURE_PATH = Path(__file__).parent / "feature_flag_choice_fixture.jsonl"

# Same three outcome meanings as feature_flag_score.py's LEVELS, keyed by
# name instead of position — that's the whole difference the Choice form
# needs: label() reads the outcomes straight off these keys.
CRITERIA = {
    "keep_disabled": (
        "The call site only makes sense with the flag permanently OFF: the "
        "enabled branch is speculative, unfinished, or superseded, and the "
        "disabled branch is what should remain."
    ),
    "needs_review": (
        "Genuinely unclear from this snippet alone which branch is dead — "
        "the site depends on the flag in a way that needs a human to check "
        "call history, other call sites, or a product decision first."
    ),
    "keep_enabled": (
        "The call site only makes sense with the flag permanently ON: the "
        "disabled branch is the old, superseded path, and the enabled "
        "branch is what should remain."
    ),
}


def main() -> None:
    logging.basicConfig(level=os.environ.get("JEPHOS_LOG_LEVEL", "WARNING"))

    probe = Probe(name="feature_flag_removal_choice", version=1, question=choice(instructions=QUESTION, criteria=CRITERIA))

    api_key = os.environ.get("TYPESAFE_API_KEY")
    if api_key:
        from jephos import TypeSafeBackend

        backend = TypeSafeBackend()  # defaults to jev-latest; pin a version for real use
    else:
        backend = ReplayBackend(FIXTURE_PATH)

    # small pack_size so packing actually splits work across requests
    result = label(CALL_SITES, probe=probe, backend=backend, pack_size=4)
    run = result.run

    print(
        f"{len(CALL_SITES)} call sites, {run.requests} request(s), {run.cache_hits} cache hit(s), "
        f"{run.wall_time:.2f}s, {run.input_tokens}+{run.output_tokens} tokens (in+out)\n"
    )
    if run.failed:
        print(f"{len(run.failed)} judgment(s) failed and were excluded\n")
    for outcome in CRITERIA:
        print(f"{outcome}: {len(result.routed[outcome])}")

    review = result.routed["needs_review"]
    if review:
        # No result.scores here (LabelResult.scores is empty for a
        # Choice-based label — see LabelResult's docstring): only
        # confidence is comparable across a Choice answer's outcomes.
        print(f"\n{len(review)} site(s) sent to review:")
        for site in review:
            path = site.split("\n", 1)[0]
            print(f"  {path}  (confidence={result.confidences[site]:.2f})")


if __name__ == "__main__":
    main()
