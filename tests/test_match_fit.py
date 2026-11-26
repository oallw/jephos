"""Match.fit: choosing the neighbour count from an audit of sampled left anchors against the cross-blocker's full lists."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.plan import Plan, PlanMismatchError
from jephos.primitives.match import Match, match
from jephos.schema import NoulA, noul

QUESTION = noul("do these two records describe the same product?")

# 40 items per side; left sku-i and right item-i are the same product, nothing else is.
LEFT = [f"sku-{i}" for i in range(40)]
RIGHT = [f"item-{i}" for i in range(40)]


def is_match(left, right):
    return left.split("-")[1] == right.split("-")[1]


def ring_blocker(partner_rank, calls=None):
    """Left i's right neighbours are i+1, i+2, ... (mod 40), with its partner i placed at `partner_rank`."""

    def blocker(left, right, k):
        if calls is not None:
            calls.append((len(left), len(right), k))
        rows = []
        for i in range(len(left)):
            others = [(i + d) % len(right) for d in range(1, len(right))]
            others.insert(partner_rank - 1, i)
            rows.append(others[:k])
        return rows

    return blocker


class PairBackend:
    """P(match) is 1.0 for a true pair and `other` for any other pair."""

    def __init__(self, *, model="m-1", other=0.0):
        self.limits = Limits(max_in_flight=4)
        self.model = model
        self.other = other
        self.calls = 0
        self.judged = 0

    async def ask(self, state, questions):
        self.calls += 1
        self.judged += len(questions)
        answers = {
            name: NoulA(noul=1.0 if is_match(q.instructions["left"], q.instructions["right"]) else self.other)
            for name, q in questions.items()
        }
        return AskResult(answers=answers, model=self.model, request_id="r", input_tokens=len(questions), output_tokens=0)


def send_judging_matches(sent):
    def send(round_):
        sent.append((len(round_.asks), round_.fresh))
        answers = {
            ask.key: NoulA(noul=1.0 if is_match(ask.question.instructions["left"], ask.question.instructions["right"]) else 0.0)
            for ask in round_.asks
        }
        return RoundResult(answers=answers, failed=(), usage=Usage(judgments=len(round_.asks)), model="m-1")

    return send


def test_fit_picks_the_smallest_rung_that_holds_the_partners():
    matcher = Match(QUESTION, blocker=ring_blocker(partner_rank=5), blocker_id="ring-v1")

    fitted = matcher.fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12)

    plan = fitted.plan
    assert plan.primitive == "match"
    assert plan.knobs == {"neighbours": 6}
    assert fitted.neighbours == 6
    assert plan.metric == "recall_within_max_neighbours"
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    # distinct pairs over all 40 left items: k per item, against 12 per item for the reference
    assert plan.cost_ratio == 240 / 480
    assert plan.model == "m-1"
    assert plan.shortlist_id == "ring-v1"
    assert plan.sample_size == 10
    assert plan.seed == 0
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 3}, {"neighbours": 6}, {"neighbours": 12}]
    assert [c.quality_kept for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.quality_lower for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.cost_ratio for c in plan.candidates] == [120 / 480, 240 / 480, 1.0]
    assert "not recall of all pairs" in plan.candidates[0].note
    assert plan.candidates[2].note.startswith(
        "reference: share of the pairs judged a match (P(match) >= 0.5) within rank 12 on 10 anchors"
    )


def test_a_partner_at_rank_one_is_kept_by_the_smallest_rung():
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=1)).fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12)

    assert fitted.plan.knobs == {"neighbours": 3}
    assert fitted.plan.cost_ratio == 120 / 480


def test_weak_answers_on_non_partners_do_not_hold_the_fit_at_max_neighbours():
    # Every non-partner answer is P(match) = 0.05: eleven of them per anchor outweigh nothing, since only matches count.
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=1)).fit(
        LEFT, RIGHT, PairBackend(other=0.05), anchors=10, max_neighbours=12
    )

    assert fitted.plan.knobs == {"neighbours": 3}
    assert fitted.plan.quality_kept == 1.0


def test_fit_keeps_max_neighbours_when_the_partners_sit_beyond_every_smaller_rung():
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=10)).fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12)

    plan = fitted.plan
    assert plan.knobs == {"neighbours": 12}
    assert fitted.neighbours == 12
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.quality_kept for c in plan.candidates] == [0.0, 0.0, 1.0]


def test_an_audit_with_no_likely_match_keeps_max_neighbours_and_says_so():
    # The blocker never offers a partner, and every pair it offers is answered P(match) = 0.1.
    no_partners = Match(QUESTION, blocker=lambda left, right, k: [[(i + 1) % 40, (i + 2) % 40] for i in range(40)])

    plan = no_partners.fit(LEFT, RIGHT, PairBackend(other=0.1), anchors=10, max_neighbours=12).plan

    assert plan.knobs == {"neighbours": 12}
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 12}]
    assert plan.candidates[0].note.startswith("the audit found no matches")


def test_selection_uses_the_lower_bound_not_the_point_estimate():
    # 38 of 40 left items have their partner at rank 1, two have it at rank 10.
    def blocker(left, right, k):
        rows = []
        for i in range(40):
            others = [(i + d) % 40 for d in range(1, 40)]
            others.insert(9 if i in (0, 1) else 0, i)
            rows.append(others[:k])
        return rows

    plan = Match(QUESTION, blocker=blocker).fit(LEFT, RIGHT, PairBackend(), anchors=40, max_neighbours=12).plan

    assert plan.candidates[0].quality_kept == 38 / 40
    assert plan.candidates[0].quality_lower < 0.97
    assert plan.knobs == {"neighbours": 12}


def test_a_repeated_right_item_takes_its_rank_slot_but_is_asked_and_counted_once():
    # Every left item lists its partner at ranks 1 and 2, then 10 others: 11 distinct pairs per item.
    def blocker(left, right, k):
        return [([i, i] + [(i + d) % 40 for d in range(1, 11)])[:k] for i in range(40)]

    backend = PairBackend()

    plan = Match(QUESTION, blocker=blocker).fit(LEFT, RIGHT, backend, anchors=40, max_neighbours=12).plan

    assert backend.judged == 440
    assert plan.knobs == {"neighbours": 3}
    assert plan.quality_kept == 1.0
    # rank 3 holds two distinct pairs per item (the partner and one other)
    assert plan.cost_ratio == 80 / 440


def test_fit_needs_a_blocker():
    with pytest.raises(ValueError, match="fit needs a blocker"):
        Match(QUESTION).fit(LEFT, RIGHT, PairBackend())


def test_fit_calls_the_blocker_once_on_both_sets_with_max_neighbours():
    calls = []

    Match(QUESTION, blocker=ring_blocker(partner_rank=5, calls=calls)).fit(
        LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12
    )

    assert calls == [(40, 40, 12)]


def test_the_fit_round_is_fresh_and_the_run_rounds_are_not():
    sent = []
    send = send_judging_matches(sent)
    neighbours = ring_blocker(partner_rank=5)(LEFT, RIGHT, 12)

    fitted = drive_with(
        Match(QUESTION, blocker=ring_blocker(partner_rank=5)).fit_steps(LEFT, RIGHT, neighbours, anchors=40, max_neighbours=12),
        send,
    )
    drive_with(fitted.run_steps(LEFT, RIGHT, ring_blocker(partner_rank=5)(LEFT, RIGHT, 6)), send)

    assert sent == [(480, True), (1, False), (239, False)]


def test_the_same_seed_gives_the_same_plan():
    matcher = Match(QUESTION, blocker=ring_blocker(partner_rank=5))

    first = matcher.fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12, seed=3)
    second = matcher.fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12, seed=3)

    assert first.plan == second.plan
    assert first.plan.seed == 3


def test_fit_does_not_change_the_match_it_was_called_on():
    matcher = Match(QUESTION, blocker=ring_blocker(partner_rank=5))

    fitted = matcher.fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12)

    assert matcher.plan is None
    assert matcher.neighbours is None
    assert fitted.neighbours == 6


def test_a_plan_survives_save_and_load(tmp_path):
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=5), blocker_id="ring-v1").fit(
        LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12
    )
    path = tmp_path / "match.plan.json"

    fitted.plan.save(path)
    loaded = Plan.load(path)

    assert loaded == fitted.plan
    assert Match(QUESTION, blocker=ring_blocker(partner_rank=5), blocker_id="ring-v1", plan=loaded).neighbours == 6


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_response():
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=5)).fit(
        LEFT, RIGHT, PairBackend(model="m-1"), anchors=10, max_neighbours=12
    )
    backend = PairBackend(model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(LEFT, RIGHT, backend)

    assert backend.calls == 1


def test_a_plan_fitted_with_another_blocker_is_refused_after_the_first_response():
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=5), blocker_id="ring-v1").fit(
        LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12
    )
    backend = PairBackend()
    other = Match(QUESTION, blocker=ring_blocker(partner_rank=5), blocker_id="ring-v2", plan=fitted.plan)

    with pytest.raises(PlanMismatchError, match="ring-v1"):
        other.run(LEFT, RIGHT, backend)

    assert backend.calls == 1


def test_a_group_plan_is_refused_by_a_match_run():
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=5)).fit(LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12)
    group_plan = Plan(**{**fitted.plan.__dict__, "primitive": "group"})
    backend = PairBackend()

    with pytest.raises(PlanMismatchError, match="not a match plan"):
        Match(QUESTION, blocker=ring_blocker(partner_rank=5), plan=group_plan).run(LEFT, RIGHT, backend)

    assert backend.calls == 1


def test_the_fitted_neighbour_count_limits_the_pairs_a_later_run_judges():
    calls = []
    fitted = Match(QUESTION, blocker=ring_blocker(partner_rank=5, calls=calls)).fit(
        LEFT, RIGHT, PairBackend(), anchors=10, max_neighbours=12
    )
    backend = PairBackend()

    result = fitted.run(LEFT, RIGHT, backend)

    assert calls == [(40, 40, 12), (40, 40, 6)]
    assert backend.judged == 240
    assert result.run.judgments == 240
    assert result.pairs == tuple((i, i) for i in range(40))
    assert result.unjudged_pairs == 1600 - 240


def test_plan_auto_fits_on_all_items_then_runs_them():
    calls = []
    backend = PairBackend()

    result = match(LEFT, RIGHT, QUESTION, backend=backend, blocker=ring_blocker(partner_rank=5, calls=calls), plan="auto")

    assert calls == [(40, 40, 50), (40, 40, 6)]
    assert result.plan.knobs == {"neighbours": 6}
    assert result.plan.sample_size == 40
    assert [c.knobs for c in result.plan.candidates] == [
        {"neighbours": 3},
        {"neighbours": 6},
        {"neighbours": 12},
        {"neighbours": 25},
        {"neighbours": 50},
    ]
    # the audit judges all 1600 pairs (each left item's 40 right items), the run the 240 within rank 6
    assert backend.judged == 1600 + 240
    assert result.pairs == tuple((i, i) for i in range(40))


def test_a_blocker_without_neighbours_or_a_plan_is_rejected_when_run():
    with pytest.raises(ValueError, match="neighbours"):
        Match(QUESTION, blocker=ring_blocker(partner_rank=5)).run(LEFT, RIGHT, PairBackend())
