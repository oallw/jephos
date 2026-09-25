"""The same feature-flag triage as feature_flag_score.py, without jephos: one request per site.

What jephos's label() gets for free that this loop does not:
- packing: 16 requests here vs. 4 in feature_flag_score.py at pack_size=4
  (question-carried payload lets several items share one request; see
  orchestration.runner) — and noticeably fewer total input tokens in one
  real run (7867 here vs. 4759 there), not just fewer round trips: each of
  these 16 requests pays some fixed per-request overhead that a request
  carrying 4 questions pays once for all 4
- caching: a call site repeated in the input pays for a second request here
- split-on-failure: one bad request here loses that site's judgment outright,
  with nothing else attempted; label() isolates a failing item instead of
  losing a whole batch to it

Run (live API key required; there is no offline fixture for this script):
    TYPESAFE_API_KEY=... uv run python examples/feature_flag_score_naive.py

Expected output:
    16 requests, 3.83s, 7867+272 tokens (in+out)

    keep_disabled: 1
    needs_review: 9
    keep_enabled: 6

    9 site(s) sent to review:
      checkout/api.py:55  (score=1.17, confidence=0.72)
      cart/pricing.py:9  (score=1.23, confidence=0.65)
      checkout/shipping.py:22  (score=1.00, confidence=0.99)
      checkout/shipping.py:77  (score=1.15, confidence=0.78)
      checkout/refunds.py:60  (score=1.06, confidence=0.47)
      admin/tools.py:200  (score=0.54, confidence=0.23)
      checkout/inventory.py:33  (score=1.00, confidence=0.99)
      tests/test_checkout.py:14  (score=1.00, confidence=1.00)
      checkout/webhooks.py:19  (score=1.16, confidence=0.75)
"""

from __future__ import annotations

import time

from typesafe_sdk import Score, TypeSafeClient

from examples.feature_flag_score import CALL_SITES, LEVELS, OUTCOMES, QUESTION


def route(score: float, n_levels: int) -> int:
    return min(int(score + 0.5), n_levels - 1)


def main() -> None:
    counts = {outcome: 0 for outcome in OUTCOMES}
    review = []
    input_tokens = output_tokens = 0
    start = time.monotonic()
    with TypeSafeClient(model="jev-1.13.0") as client:
        for site in CALL_SITES:
            response = client.system_one(
                state="", questions={"era": Score(instructions={"question": QUESTION, "item": site}, criteria=LEVELS)}
            )
            answer = response.scores["era"]
            outcome = OUTCOMES[route(answer.score, len(LEVELS))]
            counts[outcome] += 1
            if outcome == "needs_review":
                review.append((site, answer.score, answer.confidence))
            input_tokens += response.usage.input_tokens or 0
            output_tokens += response.usage.output_tokens or 0
    elapsed = time.monotonic() - start

    print(f"{len(CALL_SITES)} requests, {elapsed:.2f}s, {input_tokens}+{output_tokens} tokens (in+out)\n")
    for outcome in OUTCOMES:
        print(f"{outcome}: {counts[outcome]}")

    if review:
        print(f"\n{len(review)} site(s) sent to review:")
        for site, site_score, confidence in review:
            path = site.split("\n", 1)[0]
            print(f"  {path}  (score={site_score:.2f}, confidence={confidence:.2f})")


if __name__ == "__main__":
    main()
