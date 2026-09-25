"""Route stale feature-flag call sites into keep_enabled / needs_review / keep_disabled.

Score form: the three outcomes are an ordered rubric, picked by rounding a
continuous score to its nearest level (see jephos.primitives.label.route).
See examples/feature_flag_choice.py for the same task and outcomes on a
Choice probe instead, and examples/feature_flag_score_naive.py for the
same task without jephos at all — what packing, dedup, and caching
actually buy over one request per item.

Run:
    uv run python examples/feature_flag_score.py

replays the committed fixture (examples/feature_flag_score_fixture.jsonl),
no API key needed. With TYPESAFE_API_KEY set, it calls the live API
instead — with pack_size=4 (see main(), below), 16 sites take 4 requests,
small enough to actually see packing split the work rather than fitting in
one. Add request/response debug logging with:
    JEPHOS_LOG_LEVEL=DEBUG uv run python examples/feature_flag_score.py

Expected output:
    16 call sites, 4 request(s), 0 cache hit(s), 0.64s, 4759+240 tokens (in+out)

    keep_disabled: 1
    needs_review: 10
    keep_enabled: 5

    10 site(s) sent to review:
      checkout/api.py:12  (score=1.49, confidence=0.26)
      checkout/api.py:55  (score=1.18, confidence=0.71)
      cart/pricing.py:9  (score=1.21, confidence=0.66)
      checkout/shipping.py:22  (score=1.00, confidence=0.99)
      checkout/shipping.py:77  (score=1.15, confidence=0.77)
      checkout/refunds.py:60  (score=1.13, confidence=0.39)
      admin/tools.py:200  (score=0.59, confidence=0.30)
      checkout/inventory.py:33  (score=1.00, confidence=0.99)
      tests/test_checkout.py:14  (score=1.00, confidence=1.00)
      checkout/webhooks.py:19  (score=1.17, confidence=0.74)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from jephos import Probe, ReplayBackend, label, score

FIXTURE_PATH = Path(__file__).parent / "feature_flag_score_fixture.jsonl"

# The flag under test: a checkout rewrite behind `new_checkout_flow`,
# rolled out months ago. Each item is one call site's own text — the whole
# instructions payload for its judgment (render() defaults to str(), which
# is already the identity for a str item; no custom render needed here).
CALL_SITES = [
    (
        "checkout/views.py:88\n"
        "if flags.new_checkout_flow: return render_new_checkout(cart)\n"
        "else: return render_legacy_checkout(cart)"
        "  # legacy path, deprecated 2023-01, TODO remove after Q2"
    ),
    (
        "checkout/views.py:140\n"
        "if flags.new_checkout_flow: apply_new_tax_engine(order)\n"
        "else: apply_legacy_tax_stub(order)"
        "  # legacy stub always returned a flat 8% rate, never matched real tax rules"
    ),
    (
        "checkout/api.py:12\n"
        "@feature('new_checkout_flow')\n"
        "def post_v2(request): ..."
        "  # v2 endpoint, called by the mobile app since the 4.2 release"
    ),
    (
        "checkout/api.py:55\n"
        "def post_v1(request):\n"
        "    if not flags.new_checkout_flow: return legacy_serializer(request)\n"
        "    ...  # v1 kept for API clients pinned to schema v1; still in the API changelog as supported"
    ),
    (
        "cart/pricing.py:9\n"
        "price = new_pricing.compute(cart) if flags.new_checkout_flow else old_pricing.compute(cart)"
        "  # old_pricing.compute still used directly by the nightly reconciliation job"
    ),
    (
        "cart/pricing.py:41\n"
        "discount = new_pricing.apply_promo(cart, code) if flags.new_checkout_flow else 0"
        "  # legacy path just skipped promos entirely; that was a known gap, not intentional"
    ),
    (
        "checkout/templates.py:5\n"
        "template = 'checkout_v2.html' if flags.new_checkout_flow else 'checkout_v1.html'"
        "  # v1 template last edited 14 months ago"
    ),
    (
        "checkout/shipping.py:22\n"
        "rate = flags.new_checkout_flow and new_rate_calc(cart) or legacy_rate_calc(cart)"
        "  # both calculators are actively maintained; new one is still A/B tested against legacy in prod"
    ),
    (
        "checkout/shipping.py:77\n"
        "if flags.new_checkout_flow:\n"
        "    log.info('new shipping path')\n"
        "    return new_rate_calc(cart)\n"
        "return legacy_rate_calc(cart)"
        "  # same A/B test as above"
    ),
    (
        "checkout/refunds.py:15\n"
        "def process_refund(order):\n"
        "    if flags.new_checkout_flow: return new_refund_flow(order)\n"
        "    return legacy_refund_flow(order)"
        "  # legacy_refund_flow references a database column dropped last release; would crash if hit"
    ),
    (
        "checkout/refunds.py:60\n"
        "# new_refund_flow was added for the checkout rewrite; legacy_refund_flow predates it and has"
        " an open incident (INC-4821) about double refunds"
    ),
    (
        "admin/tools.py:200\n"
        "if flags.new_checkout_flow: show_new_admin_panel()\n"
        "else: show_legacy_admin_panel()"
        "  # support team still uses the legacy panel daily per last week's standup"
    ),
    (
        "checkout/inventory.py:33\n"
        "hold = flags.new_checkout_flow"
        "  # bare flag read, no branch at all; looks unused or vestigial, unclear what it gates"
    ),
    (
        "checkout/beta_signup.py:5\n"
        "if flags.new_checkout_flow:\n"
        "    raise NotImplementedError('new checkout beta signup not yet wired up')\n"
        "return legacy_signup_flow(user)"
        "  # the enabled branch is dead code today; ticket CHK-991 tracks finishing it, unscheduled"
    ),
    (
        "tests/test_checkout.py:14\n"
        "@pytest.mark.parametrize('new_checkout_flow', [True, False])\n"
        "def test_checkout_both_paths(new_checkout_flow): ..."
        "  # test explicitly exercises both branches, no hint either is dead"
    ),
    (
        "checkout/webhooks.py:19\n"
        "if flags.new_checkout_flow: notify_v2(order)\n"
        "else: notify_v1(order)"
        "  # notify_v1 is called by the same code path as the legacy admin panel above"
    ),
]


# The rubric: three ordered outcomes, the middle one a deliberate "ask a
# human" band. CALL_SITES/QUESTION are shared with feature_flag_choice.py
# and feature_flag_score_naive.py, which import them rather than
# duplicating them.
LEVELS = [
    (
        "The call site only makes sense with the flag permanently OFF: the "
        "enabled branch is speculative, unfinished, or superseded, and the "
        "disabled branch is what should remain."
    ),
    (
        "Genuinely unclear from this snippet alone which branch is dead — "
        "the site depends on the flag in a way that needs a human to check "
        "call history, other call sites, or a product decision first."
    ),
    (
        "The call site only makes sense with the flag permanently ON: the "
        "disabled branch is the old, superseded path, and the enabled "
        "branch is what should remain."
    ),
]
OUTCOMES = ["keep_disabled", "needs_review", "keep_enabled"]
QUESTION = (
    "This call site guards behavior with the feature flag 'new_checkout_flow', "
    "which shipped months ago. Should the flag stay permanently on, "
    "permanently off, or is that unclear from this snippet alone?"
)


def main() -> None:
    logging.basicConfig(level=os.environ.get("JEPHOS_LOG_LEVEL", "WARNING"))

    probe = Probe(name="feature_flag_removal", version=1, question=score(instructions=QUESTION, criteria=LEVELS))

    api_key = os.environ.get("TYPESAFE_API_KEY")
    if api_key:
        from jephos import TypeSafeBackend

        backend = TypeSafeBackend()  # defaults to jev-latest; pin a version for real use
    else:
        backend = ReplayBackend(FIXTURE_PATH)

    # small pack_size so packing actually splits work across requests
    result = label(CALL_SITES, probe=probe, outcomes=OUTCOMES, backend=backend, pack_size=4)
    run = result.run

    print(
        f"{len(CALL_SITES)} call sites, {run.requests} request(s), {run.cache_hits} cache hit(s), "
        f"{run.wall_time:.2f}s, {run.input_tokens}+{run.output_tokens} tokens (in+out)\n"
    )
    if run.failed:
        print(f"{len(run.failed)} judgment(s) failed and were excluded\n")
    for outcome in OUTCOMES:
        print(f"{outcome}: {len(result.routed[outcome])}")

    review = result.routed["needs_review"]
    if review:
        print(f"\n{len(review)} site(s) sent to review:")
        for site in review:
            path = site.split("\n", 1)[0]
            print(f"  {path}  (score={result.scores[site]:.2f}, confidence={result.confidences[site]:.2f})")


if __name__ == "__main__":
    main()
