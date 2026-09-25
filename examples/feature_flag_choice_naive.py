"""The same feature-flag triage as feature_flag_choice.py, without jephos: one request per site.

What jephos's label() gets for free that this loop does not: see
feature_flag_score_naive.py's docstring — packing, caching, and
split-on-failure apply the same way regardless of Score vs Choice.

Run (live API key required; there is no offline fixture for this script):
    TYPESAFE_API_KEY=... uv run python examples/feature_flag_choice_naive.py

Expected output:
    16 requests, 3.80s, 8267+672 tokens (in+out)

    keep_disabled: 1
    needs_review: 11
    keep_enabled: 4

    11 site(s) sent to review:
      checkout/api.py:12  (confidence=0.52)
      checkout/api.py:55  (confidence=0.82)
      cart/pricing.py:9  (confidence=0.83)
      checkout/templates.py:5  (confidence=0.63)
      checkout/shipping.py:22  (confidence=0.98)
      checkout/shipping.py:77  (confidence=0.96)
      checkout/refunds.py:60  (confidence=0.62)
      admin/tools.py:200  (confidence=0.45)
      checkout/inventory.py:33  (confidence=1.00)
      tests/test_checkout.py:14  (confidence=1.00)
      checkout/webhooks.py:19  (confidence=0.94)
"""

from __future__ import annotations

import time

from typesafe_sdk import Choice, TypeSafeClient

from examples.feature_flag_choice import CRITERIA
from examples.feature_flag_score import CALL_SITES, QUESTION


def main() -> None:
    counts = {outcome: 0 for outcome in CRITERIA}
    review = []
    input_tokens = output_tokens = 0
    start = time.monotonic()
    with TypeSafeClient(model="jev-1.13.0") as client:
        for site in CALL_SITES:
            response = client.system_one(
                state="", questions={"era": Choice(instructions={"question": QUESTION, "item": site}, criteria=CRITERIA)}
            )
            answer = response.choices["era"]
            counts[answer.choice] += 1
            if answer.choice == "needs_review":
                review.append((site, answer.confidence))
            input_tokens += response.usage.input_tokens or 0
            output_tokens += response.usage.output_tokens or 0
    elapsed = time.monotonic() - start

    print(f"{len(CALL_SITES)} requests, {elapsed:.2f}s, {input_tokens}+{output_tokens} tokens (in+out)\n")
    for outcome in CRITERIA:
        print(f"{outcome}: {counts[outcome]}")

    if review:
        print(f"\n{len(review)} site(s) sent to review:")
        for site, confidence in review:
            path = site.split("\n", 1)[0]
            print(f"  {path}  (confidence={confidence:.2f})")


if __name__ == "__main__":
    main()
