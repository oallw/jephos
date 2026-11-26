"""Group.fit: choosing the neighbour count from an audit of sampled anchors against the blocker's full neighbour lists."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.plan import Plan, PlanMismatchError
from jephos.primitives.group import Group, group
from jephos.schema import NoulA, noul

QUESTION = noul("do these two reports describe the same bug?")

# 40 items; positions 2m and 2m+1 are duplicates, nothing else is.
ITEMS = [f"report-{i}" for i in range(40)]


def is_duplicate(a, b):
    return int(a.split("-")[1]) // 2 == int(b.split("-")[1]) // 2


def ring_blocker(duplicate_rank, calls=None):
    """Position i's neighbours are i+2, i+3, ... (mod 40), with its duplicate i^1 placed at `duplicate_rank`."""

    def blocker(items, k):
        if calls is not None:
            calls.append((len(items), k))
        n = len(items)
        rows = []
        for i in range(n):
            others = [(i + d) % n for d in range(2, n)]
            others.insert(duplicate_rank - 1, i ^ 1)
            rows.append(others[:k])
        return rows

    return blocker


class PairBackend:
    """P(same) is 1.0 for a duplicate pair and `other` for any other pair."""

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
            name: NoulA(noul=1.0 if is_duplicate(q.instructions["a"], q.instructions["b"]) else self.other)
            for name, q in questions.items()
        }
        return AskResult(answers=answers, model=self.model, request_id="r", input_tokens=len(questions), output_tokens=0)


def send_judging_duplicates(sent):
    def send(round_):
        sent.append((len(round_.asks), round_.fresh))
        answers = {
            ask.key: NoulA(noul=1.0 if is_duplicate(ask.question.instructions["a"], ask.question.instructions["b"]) else 0.0)
            for ask in round_.asks
        }
        return RoundResult(answers=answers, failed=(), usage=Usage(judgments=len(round_.asks)), model="m-1")

    return send


def test_fit_picks_the_smallest_rung_that_holds_the_duplicates():
    grouper = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5), blocker_id="ring-v1")

    fitted = grouper.fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12)

    plan = fitted.plan
    assert plan.primitive == "group"
    assert plan.knobs == {"neighbours": 6}
    assert fitted.neighbours == 6
    assert plan.metric == "recall_within_max_neighbours"
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    # distinct pairs over all 40 items: 20 duplicate pairs plus 40 per offset 2..k (offsets 2..k-1 when the duplicate is beyond k)
    assert plan.cost_ratio == 220 / 460
    assert plan.model == "m-1"
    assert plan.shortlist_id == "ring-v1"
    assert plan.sample_size == 10
    assert plan.seed == 0
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 3}, {"neighbours": 6}, {"neighbours": 12}]
    assert [c.quality_kept for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.quality_lower for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.cost_ratio for c in plan.candidates] == [120 / 460, 220 / 460, 1.0]
    assert "not recall of all pairs" in plan.candidates[0].note
    assert plan.candidates[2].note.startswith(
        "reference: share of the pairs judged same (P(same) >= 0.5) within rank 12 on 10 anchors"
    )


def test_a_duplicate_at_rank_one_is_kept_by_the_smallest_rung():
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=1)).fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12)

    assert fitted.plan.knobs == {"neighbours": 3}
    assert fitted.plan.cost_ratio == 100 / 460


def test_fit_keeps_max_neighbours_when_the_duplicates_sit_beyond_every_smaller_rung():
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=10)).fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12)

    plan = fitted.plan
    assert plan.knobs == {"neighbours": 12}
    assert fitted.neighbours == 12
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.quality_kept for c in plan.candidates] == [0.0, 0.0, 1.0]


def test_an_audit_with_no_likely_duplicate_keeps_max_neighbours_and_says_so():
    # The blocker never offers a duplicate, and every pair it offers is answered P(same) = 0.1.
    no_duplicates = Group(QUESTION, blocker=lambda items, k: [[(i + 2) % 40, (i + 3) % 40] for i in range(40)])

    plan = no_duplicates.fit(ITEMS, PairBackend(other=0.1), anchors=10, max_neighbours=12).plan

    assert plan.knobs == {"neighbours": 12}
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 12}]
    assert plan.candidates[0].note.startswith("the audit found no matches")


def test_selection_uses_the_lower_bound_not_the_point_estimate():
    # 39 of 40 items have their duplicate at rank 1, one has it at rank 10.
    def blocker(items, k):
        rows = []
        for i in range(40):
            others = [(i + d) % 40 for d in range(2, 40)]
            others.insert(9 if i in (0, 1) else 0, i ^ 1)
            rows.append(others[:k])
        return rows

    plan = Group(QUESTION, blocker=blocker).fit(ITEMS, PairBackend(), anchors=40, max_neighbours=12).plan

    assert plan.candidates[0].quality_kept == 38 / 40
    assert plan.candidates[0].quality_lower < 0.97
    assert plan.knobs == {"neighbours": 12}


def test_fit_needs_a_blocker():
    with pytest.raises(ValueError, match="fit needs a blocker"):
        Group(QUESTION).fit(ITEMS, PairBackend())


def test_fit_calls_the_blocker_once_on_all_items_with_max_neighbours():
    calls = []

    Group(QUESTION, blocker=ring_blocker(duplicate_rank=5, calls=calls)).fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12)

    assert calls == [(40, 12)]


def test_a_pair_two_anchors_offer_is_asked_once():
    # Every item is an anchor and offers 12 neighbours, 480 offers in all; each of the 20 duplicate pairs is offered from both
    # of its ends, so 460 distinct pairs are asked.
    backend = PairBackend()

    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5)).fit(ITEMS, backend, anchors=40, max_neighbours=12)

    assert fitted.plan.sample_size == 40
    assert backend.judged == 460


def test_the_fit_round_is_fresh_and_the_run_rounds_are_not():
    sent = []
    send = send_judging_duplicates(sent)
    neighbours = ring_blocker(duplicate_rank=5)(ITEMS, 12)

    fitted = drive_with(
        Group(QUESTION, blocker=ring_blocker(duplicate_rank=5)).fit_steps(ITEMS, neighbours, anchors=40, max_neighbours=12),
        send,
    )
    drive_with(fitted.run_steps(ITEMS, ring_blocker(duplicate_rank=5)(ITEMS, 6)), send)

    assert sent == [(460, True), (1, False), (219, False)]


def test_the_same_seed_gives_the_same_plan():
    grouper = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5))

    first = grouper.fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12, seed=3)
    second = grouper.fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12, seed=3)

    assert first.plan == second.plan
    assert first.plan.seed == 3


def test_fit_does_not_change_the_group_it_was_called_on():
    grouper = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5))

    fitted = grouper.fit(ITEMS, PairBackend(), anchors=10, max_neighbours=12)

    assert grouper.plan is None
    assert grouper.neighbours is None
    assert fitted.neighbours == 6


def test_a_plan_survives_save_and_load(tmp_path):
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5), blocker_id="ring-v1").fit(
        ITEMS, PairBackend(), anchors=10, max_neighbours=12
    )
    path = tmp_path / "group.plan.json"

    fitted.plan.save(path)
    loaded = Plan.load(path)

    assert loaded == fitted.plan
    assert Group(QUESTION, blocker=ring_blocker(duplicate_rank=5), blocker_id="ring-v1", plan=loaded).neighbours == 6


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_response():
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5)).fit(
        ITEMS, PairBackend(model="m-1"), anchors=10, max_neighbours=12
    )
    backend = PairBackend(model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(ITEMS, backend)

    assert backend.calls == 1


def test_a_plan_fitted_with_another_blocker_is_refused_after_the_first_response():
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5), blocker_id="ring-v1").fit(
        ITEMS, PairBackend(), anchors=10, max_neighbours=12
    )
    backend = PairBackend()
    other = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5), blocker_id="ring-v2", plan=fitted.plan)

    with pytest.raises(PlanMismatchError, match="ring-v1"):
        other.run(ITEMS, backend)

    assert backend.calls == 1


def test_the_fitted_neighbour_count_limits_the_pairs_a_later_run_judges():
    calls = []
    fitted = Group(QUESTION, blocker=ring_blocker(duplicate_rank=5, calls=calls)).fit(
        ITEMS, PairBackend(), anchors=10, max_neighbours=12
    )
    backend = PairBackend()

    result = fitted.run(ITEMS, backend)

    assert calls == [(40, 12), (40, 6)]
    assert backend.judged == 220
    assert result.run.judgments == 220
    assert result.clusters == [[2 * m, 2 * m + 1] for m in range(20)]


def test_plan_auto_fits_on_all_items_then_runs_them():
    calls = []
    backend = PairBackend()

    result = group(ITEMS, QUESTION, backend=backend, blocker=ring_blocker(duplicate_rank=5, calls=calls), plan="auto")

    assert calls == [(40, 50), (40, 6)]
    assert result.plan.knobs == {"neighbours": 6}
    assert result.plan.sample_size == 40
    assert [c.knobs for c in result.plan.candidates] == [
        {"neighbours": 3},
        {"neighbours": 6},
        {"neighbours": 12},
        {"neighbours": 25},
        {"neighbours": 50},
    ]
    # the audit judges all 780 pairs (each item's 39 others), the run the 220 within rank 6
    assert backend.judged == 780 + 220
    assert result.clusters == [[2 * m, 2 * m + 1] for m in range(20)]


def test_a_blocker_without_neighbours_or_a_plan_is_rejected_when_run():
    with pytest.raises(ValueError, match="neighbours"):
        Group(QUESTION, blocker=ring_blocker(duplicate_rank=5)).run(ITEMS, PairBackend())
