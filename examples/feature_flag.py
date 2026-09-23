"""Route stale feature-flag call sites with jephos's `label`.

The scenario (from DESIGN.md's coding use cases): grep finds every call
site for a stale flag. Both branches type-check and both pass most tests,
so nothing mechanical tells you which branch is dead. `label` routes each
site into one of three outcomes using a single Score probe — the outcomes
*are* the rubric's levels, so there is no threshold to tune:

    keep_disabled -> the flag should stay permanently off; the ON branch is dead
    needs_review  -> genuinely unclear from the snippet alone; a human decides
    keep_enabled  -> the flag should stay permanently on; the OFF branch is dead

Run:
    uv run python examples/feature_flag.py

replays the committed fixture below (examples/feature_flag_fixture.jsonl),
no API key needed. With TYPESAFE_API_KEY set, it calls the live API instead
— for this fixture's 16 sites, that's exactly one request.
"""

from __future__ import annotations

import os
from pathlib import Path

from jephos import Probe, ReplayBackend, TypeSafeBackend, label, score

FIXTURE_PATH = Path(__file__).parent / "feature_flag_fixture.jsonl"

# The flag under test: a checkout rewrite that shipped behind
# `new_checkout_flow` and has been fully rolled out for months.
CALL_SITES = [
    ("checkout/views.py:88", "if flags.new_checkout_flow: return render_new_checkout(cart)\nelse: return render_legacy_checkout(cart)  # legacy path, deprecated 2023-01, TODO remove after Q2"),
    ("checkout/views.py:140", "if flags.new_checkout_flow: apply_new_tax_engine(order)\nelse: apply_legacy_tax_stub(order)  # legacy stub always returned a flat 8% rate, never matched real tax rules"),
    ("checkout/api.py:12", "@feature('new_checkout_flow')\ndef post_v2(request): ...  # v2 endpoint, called by the mobile app since the 4.2 release"),
    ("checkout/api.py:55", "def post_v1(request):\n    if not flags.new_checkout_flow: return legacy_serializer(request)\n    ...  # v1 kept for API clients pinned to schema v1; still in the API changelog as supported"),
    ("cart/pricing.py:9", "price = new_pricing.compute(cart) if flags.new_checkout_flow else old_pricing.compute(cart)  # old_pricing.compute still used directly by the nightly reconciliation job"),
    ("cart/pricing.py:41", "discount = new_pricing.apply_promo(cart, code) if flags.new_checkout_flow else 0  # legacy path just skipped promos entirely; that was a known gap, not intentional"),
    ("checkout/templates.py:5", "template = 'checkout_v2.html' if flags.new_checkout_flow else 'checkout_v1.html'  # v1 template last edited 14 months ago"),
    ("checkout/shipping.py:22", "rate = flags.new_checkout_flow and new_rate_calc(cart) or legacy_rate_calc(cart)  # both calculators are actively maintained; new one is still being A/B tested against legacy in prod"),
    ("checkout/shipping.py:77", "if flags.new_checkout_flow:\n    log.info('new shipping path')\n    return new_rate_calc(cart)\nreturn legacy_rate_calc(cart)  # same A/B test as above"),
    ("checkout/refunds.py:15", "def process_refund(order):\n    if flags.new_checkout_flow: return new_refund_flow(order)\n    return legacy_refund_flow(order)  # legacy_refund_flow references a database column dropped last release; would crash if hit"),
    ("checkout/refunds.py:60", "# new_refund_flow was added for the checkout rewrite; legacy_refund_flow predates it and has an open incident (INC-4821) about double refunds"),
    ("admin/tools.py:200", "if flags.new_checkout_flow: show_new_admin_panel()\nelse: show_legacy_admin_panel()  # support team still uses the legacy panel daily per last week's standup"),
    ("checkout/inventory.py:33", "hold = flags.new_checkout_flow  # bare flag read, no branch at all; looks unused or vestigial, unclear what it gates"),
    ("checkout/experiments.py:8", "variant = 'new' if flags.new_checkout_flow else random.choice(['a', 'b'])  # comment above says this was a stopgap during the original rollout"),
    ("tests/test_checkout.py:14", "@pytest.mark.parametrize('new_checkout_flow', [True, False])\ndef test_checkout_both_paths(new_checkout_flow): ...  # test explicitly exercises both branches, no hint either is dead"),
    ("checkout/webhooks.py:19", "if flags.new_checkout_flow: notify_v2(order)\nelse: notify_v1(order)  # notify_v1 is called by the same code path as the legacy admin panel above"),
]

LEVELS = [
    "The call site only makes sense with the flag permanently OFF: the "
    "enabled branch is speculative, unfinished, or superseded, and the "
    "disabled branch is what should remain.",
    "Genuinely unclear from this snippet alone which branch is dead — the "
    "site depends on the flag in a way that needs a human to check call "
    "history, other call sites, or a product decision before touching it.",
    "The call site only makes sense with the flag permanently ON: the "
    "disabled branch is the old, superseded path, and the enabled branch "
    "is what should remain.",
]
OUTCOMES = ["keep_disabled", "needs_review", "keep_enabled"]


def render(site: tuple[str, str]) -> str:
    path, snippet = site
    return f"{path}\n{snippet}"


def main() -> None:
    probe = Probe(
        name="feature_flag_removal",
        version=1,
        question=score(
            "This call site guards behavior with the feature flag "
            "'new_checkout_flow', which shipped months ago. Should the "
            "flag stay permanently on, permanently off, or is that unclear "
            "from this snippet alone?",
            LEVELS,
        ),
    )

    api_key = os.environ.get("TYPESAFE_API_KEY")
    if api_key:
        from typesafe_sdk import AsyncTypeSafeClient

        client = AsyncTypeSafeClient(model="jev-1.13.0")
        backend = TypeSafeBackend(client)
    else:
        backend = ReplayBackend(FIXTURE_PATH)

    result = label(CALL_SITES, probe, outcomes=OUTCOMES, render=render, backend=backend)

    # No explicit client.aclose(): label()'s sync façade runs its own event
    # loop internally (anyio.run), and the client's connections are bound to
    # that loop — a second, separate anyio.run() to close it would try to
    # close connections on an already-closed loop. Harmless to skip in a
    # one-shot script; the process exit cleans up the socket regardless.

    print(f"{len(CALL_SITES)} call sites, {result.requests} request(s), {result.cache_hits} cache hit(s)\n")
    for outcome in OUTCOMES:
        print(f"{outcome}: {len(result.routed[outcome])}")

    review = result.routed["needs_review"]
    if review:
        print(f"\n{len(review)} site(s) sent to review:")
        for site in review:
            path, _ = site
            print(f"  {path}  (score={result.scores[site]:.2f}, confidence={result.confidences[site]:.2f})")


if __name__ == "__main__":
    main()
