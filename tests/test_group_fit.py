"""Group.fit: choosing the neighbour count by how well the clustering from fewer neighbours matches the one from all of them."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.plan import Plan, PlanMismatchError
from jephos.primitives.group import Group, group
from jephos.schema import NoulA, noul

QUESTION = noul("do these two reports describe the same bug?")

# 60 items; positions 4m..4m+3 are the same bug, nothing else is.
N = 60
ITEMS = [f"report-{i}" for i in range(N)]


def is_duplicate(a, b):
    return int(a.split("-")[1]) // 4 == int(b.split("-")[1]) // 4


def ring_blocker(first_rank, calls=None):
    """Position i's neighbours are the next positions on a ring, with its three group mates at ranks first_rank, +1, +2."""

    def blocker(items, k):
        if calls is not None:
            calls.append((len(items), k))
        rows = []
        for i in range(len(items)):
            mates = [m for m in range(i // 4 * 4, i // 4 * 4 + 4) if m != i]
            others = [(i + d) % len(items) for d in range(1, len(items)) if (i + d) % len(items) not in mates]
            rows.append((others[: first_rank - 1] + mates + others[first_rank - 1 :])[:k])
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


def test_fit_picks_the_smallest_rung_that_holds_the_clusters():
    grouper = Group(QUESTION, blocker=ring_blocker(first_rank=5), blocker_id="ring-v1")

    fitted = grouper.fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12)

    plan = fitted.plan
    assert plan.primitive == "group"
    assert plan.knobs == {"neighbours": 6}
    assert fitted.neighbours == 6
    assert plan.metric == "clustering_agreement_with_max_neighbours"
    assert plan.tolerance == 0.9
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    assert plan.cost_ratio == 0.5
    assert plan.model == "m-1"
    assert plan.shortlist_id == "ring-v1"
    assert plan.sample_size == 30
    assert plan.seed == 0
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 3}, {"neighbours": 6}, {"neighbours": 12}]
    # at rank 3 no group mate is offered yet, so every anchor stays alone while the reference has them in groups
    assert [c.quality_kept for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.quality_lower for c in plan.candidates] == [0.0, 1.0, 1.0]
    assert [c.cost_ratio for c in plan.candidates] == [180 / 630, 0.5, 1.0]
    assert "only anchors are compared" in plan.candidates[0].note
    assert plan.candidates[2].note.startswith("reference: agreement (adjusted Rand index) on 30 sampled anchors")


def test_group_mates_at_rank_one_are_kept_by_the_smallest_rung():
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=1)).fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12)

    assert fitted.plan.knobs == {"neighbours": 3}
    assert fitted.plan.cost_ratio == 1 / 7


def test_fit_keeps_max_neighbours_when_the_group_mates_sit_beyond_every_smaller_rung():
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=10)).fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12)

    plan = fitted.plan
    assert plan.knobs == {"neighbours": 12}
    assert fitted.neighbours == 12
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.quality_kept for c in plan.candidates] == [0.0, 0.0, 1.0]


def test_an_audit_with_no_likely_duplicate_keeps_max_neighbours_and_says_so():
    # The blocker never offers a group mate, and every pair it offers is answered P(same) = 0.1.
    no_duplicates = Group(QUESTION, blocker=lambda items, k: [[(i + 5) % N, (i + 6) % N] for i in range(N)])

    plan = no_duplicates.fit(ITEMS, PairBackend(other=0.1), anchors=30, max_neighbours=12).plan

    assert plan.knobs == {"neighbours": 12}
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.knobs for c in plan.candidates] == [{"neighbours": 12}]
    assert plan.candidates[0].note.startswith("the audit found no matches")


def test_selection_uses_the_lower_bound_not_the_point_estimate():
    # Two of fifteen groups have their mates at rank 10, the rest at rank 1.
    rank_one, rank_ten = ring_blocker(first_rank=1), ring_blocker(first_rank=10)

    def blocker(items, k):
        near, far = rank_one(items, k), rank_ten(items, k)
        return [far[i] if i // 4 in (13, 14) else near[i] for i in range(len(items))]

    plan = Group(QUESTION, blocker=blocker).fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12, seed=3, tolerance=0.92).plan

    assert plan.candidates[0].quality_kept == pytest.approx(0.942, abs=0.001)
    assert plan.candidates[0].quality_lower == pytest.approx(0.905, abs=0.001)
    assert plan.knobs == {"neighbours": 12}


def test_fit_audits_at_most_half_of_the_items():
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5)).fit(ITEMS, PairBackend(), anchors=3000, max_neighbours=12)

    assert fitted.plan.sample_size == 30


def test_fit_needs_a_blocker():
    with pytest.raises(ValueError, match="fit needs a blocker"):
        Group(QUESTION).fit(ITEMS, PairBackend())


def test_fit_calls_the_blocker_once_on_all_items_with_max_neighbours():
    calls = []

    Group(QUESTION, blocker=ring_blocker(first_rank=5, calls=calls)).fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12)

    assert calls == [(60, 12)]


def test_a_pair_two_anchors_offer_is_asked_once():
    # 30 anchors offer 12 neighbours each, 360 offers in all; a pair is offered twice when both its ends are anchors and each
    # lists the other, so fewer distinct pairs are asked.
    backend = PairBackend()

    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5)).fit(ITEMS, backend, anchors=30, max_neighbours=12)

    assert fitted.plan.sample_size == 30
    assert backend.judged == 339


def test_the_fit_round_is_fresh_and_the_run_rounds_are_not():
    sent = []
    send = send_judging_duplicates(sent)
    neighbours = ring_blocker(first_rank=5)(ITEMS, 12)

    fitted = drive_with(
        Group(QUESTION, blocker=ring_blocker(first_rank=5)).fit_steps(ITEMS, neighbours, anchors=30, max_neighbours=12), send
    )
    drive_with(fitted.run_steps(ITEMS, ring_blocker(first_rank=5)(ITEMS, 6)), send)

    assert sent == [(339, True), (1, False), (314, False)]


def test_the_same_seed_gives_the_same_plan():
    grouper = Group(QUESTION, blocker=ring_blocker(first_rank=5))

    first = grouper.fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12, seed=3)
    second = grouper.fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12, seed=3)

    assert first.plan == second.plan
    assert first.plan.seed == 3


def test_fit_does_not_change_the_group_it_was_called_on():
    grouper = Group(QUESTION, blocker=ring_blocker(first_rank=5))

    fitted = grouper.fit(ITEMS, PairBackend(), anchors=30, max_neighbours=12)

    assert grouper.plan is None
    assert grouper.neighbours is None
    assert fitted.neighbours == 6


def test_a_plan_survives_save_and_load(tmp_path):
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5), blocker_id="ring-v1").fit(
        ITEMS, PairBackend(), anchors=30, max_neighbours=12
    )
    path = tmp_path / "group.plan.json"

    fitted.plan.save(path)
    loaded = Plan.load(path)

    assert loaded == fitted.plan
    assert Group(QUESTION, blocker=ring_blocker(first_rank=5), blocker_id="ring-v1", plan=loaded).neighbours == 6


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_response():
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5)).fit(
        ITEMS, PairBackend(model="m-1"), anchors=30, max_neighbours=12
    )
    backend = PairBackend(model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(ITEMS, backend)

    assert backend.calls == 1


def test_a_plan_fitted_with_another_blocker_is_refused_after_the_first_response():
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5), blocker_id="ring-v1").fit(
        ITEMS, PairBackend(), anchors=30, max_neighbours=12
    )
    backend = PairBackend()
    other = Group(QUESTION, blocker=ring_blocker(first_rank=5), blocker_id="ring-v2", plan=fitted.plan)

    with pytest.raises(PlanMismatchError, match="ring-v1"):
        other.run(ITEMS, backend)

    assert backend.calls == 1


def test_the_fitted_neighbour_count_limits_the_pairs_a_later_run_judges():
    calls = []
    fitted = Group(QUESTION, blocker=ring_blocker(first_rank=5, calls=calls)).fit(
        ITEMS, PairBackend(), anchors=30, max_neighbours=12
    )
    backend = PairBackend()

    result = fitted.run(ITEMS, backend)

    assert calls == [(60, 12), (60, 6)]
    assert backend.judged == 315
    assert result.run.judgments == 315
    assert result.clusters == [[4 * m, 4 * m + 1, 4 * m + 2, 4 * m + 3] for m in range(15)]


def test_plan_auto_fits_on_all_items_then_runs_them():
    calls = []
    backend = PairBackend()

    result = group(ITEMS, QUESTION, backend=backend, blocker=ring_blocker(first_rank=5, calls=calls), plan="auto")

    assert calls == [(60, 50), (60, 6)]
    assert result.plan.knobs == {"neighbours": 6}
    assert result.plan.sample_size == 30
    assert [c.knobs for c in result.plan.candidates] == [
        {"neighbours": 3},
        {"neighbours": 6},
        {"neighbours": 12},
        {"neighbours": 25},
        {"neighbours": 50},
    ]
    # the audit judges the 30 anchors' neighbours up to rank 50, the run the 315 pairs within rank 6
    assert backend.judged == 1191 + 315
    assert result.clusters == [[4 * m, 4 * m + 1, 4 * m + 2, 4 * m + 3] for m in range(15)]


def test_a_blocker_without_neighbours_or_a_plan_is_rejected_when_run():
    with pytest.raises(ValueError, match="neighbours"):
        Group(QUESTION, blocker=ring_blocker(first_rank=5)).run(ITEMS, PairBackend())
