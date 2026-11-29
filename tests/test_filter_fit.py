"""Filter.fit: choosing how many questions share a request, from a slice, against one question per request."""

import random

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult
from jephos.plan import Plan, PlanMismatchError
from jephos.primitives.filter import Filter, filter, noise_ceiling, pack_evidence
from jephos.schema import Limits, NoulA, NoulQ

QUESTION = NoulQ(instructions="does this fix apply mechanically?")


def items(count=40, near=0):
    """`item-<i>`; the first `near` items sit just above the threshold (P(yes) 0.52), the rest are confident."""
    return [f"item-{i}" for i in range(count)], set(range(near))


def base_p(text, near):
    i = int(text.split("-")[1])
    if i in near:
        return 0.52
    return 0.95 if i % 2 == 0 else 0.05


class PackingBackend:
    """Answers from each item's own P(yes). When a request holds more than `drift_above` questions, every item near the
    threshold drops to 0.48 (or, with `invert`, every item's P(yes) becomes 1 - P(yes)). Input tokens carry a per-request
    overhead, so packing is cheaper."""

    def __init__(self, near=(), *, drift_above=None, invert=False, model="m-1"):
        self.limits = Limits(max_in_flight=4)
        self.near = set(near)
        self.drift_above = drift_above
        self.invert = invert
        self.model = model
        self.calls = 0
        self.sizes: list[int] = []

    async def ask(self, state, questions):
        self.calls += 1
        self.sizes.append(len(questions))
        drifting = self.drift_above is not None and len(questions) > self.drift_above
        answers = {}
        for name, question in questions.items():
            text = question.instructions["item"]
            p = base_p(text, self.near)
            if drifting and self.invert:
                p = 1 - p
            elif drifting and p == 0.52:
                p = 0.48
            answers[name] = NoulA(noul=p)
        return AskResult(
            answers=answers, model=self.model, request_id="r", input_tokens=50 + 10 * len(questions), output_tokens=0
        )


def test_fit_picks_the_largest_pack_size_when_packing_changes_nothing():
    sample, near = items(40, near=8)

    fitted = Filter(QUESTION).fit(sample, PackingBackend(near))

    plan = fitted.plan
    assert plan.knobs == {"pack_size": 40}
    assert fitted.pack_size == 40
    assert plan.primitive == "filter"
    assert plan.metric == "decision_credit_ratio"
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    assert plan.cost_ratio == 450 / 2400
    assert plan.model == "m-1"
    assert plan.shortlist_id is None
    assert plan.sample_size == 40
    assert plan.seed == 0
    assert [c.knobs["pack_size"] for c in plan.candidates] == [1, 5, 25, 40]
    assert plan.candidates[0].note == (
        "noise floor: pack_size=1 asked again on 20 of 40 items; flip_rate=0.0000 flip_rate_upper=0.1192 mean_abs_p_shift=0.0000"
        "; repeat identical: a pack size may change P(yes) on at most about two of these items"
    )
    assert plan.candidates[0].cost_ratio == 1200 / 2400
    assert plan.candidates[3].note == (
        "passes; flip_rate=0.0000 mean_abs_p_shift=0.0000 shift_minus_repeat=0.0000 (lower 0.0000)"
    )
    assert [c.cost_ratio for c in plan.candidates[1:]] == [800 / 2400, 500 / 2400, 450 / 2400]


def test_fit_refuses_a_pack_size_whose_answers_flip_even_when_the_credit_ratio_holds():
    sample, near = items(40, near=8)

    fitted = Filter(QUESTION).fit(sample, PackingBackend(near, drift_above=5))

    plan = fitted.plan
    assert plan.knobs == {"pack_size": 5}
    by_size = {c.knobs["pack_size"]: c for c in plan.candidates[1:]}
    assert by_size[5].note == "passes; flip_rate=0.0000 mean_abs_p_shift=0.0000 shift_minus_repeat=0.0000 (lower 0.0000)"
    assert by_size[25].quality_lower >= 0.97
    assert by_size[25].note == (
        "flip rate above the noise floor's 0.1442; flip_rate=0.2000 mean_abs_p_shift=0.0080 "
        "shift_minus_repeat=0.0080 (lower 0.0020)"
    )
    assert by_size[40].note == (
        "flip rate above the noise floor's 0.1442; flip_rate=0.2000 mean_abs_p_shift=0.0080 "
        "shift_minus_repeat=0.0080 (lower 0.0020)"
    )


def test_fit_asks_one_question_per_request_when_every_candidate_drifts():
    sample, near = items(40, near=8)

    fitted = Filter(QUESTION, pack_size=25).fit(sample, PackingBackend(near, drift_above=1, invert=True))

    plan = fitted.plan
    assert plan.knobs == {"pack_size": 1}
    assert fitted.pack_size == 1
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    assert plan.cost_ratio == 1.0
    assert plan.candidates[0].note == (
        "chosen: no pack size passed, so one per request; noise floor: pack_size=1 asked again on 20 of 40 items; "
        "flip_rate=0.0000 flip_rate_upper=0.1192 mean_abs_p_shift=0.0000"
        "; repeat identical: a pack size may change P(yes) on at most about two of these items"
    )
    by_size = {c.knobs["pack_size"]: c for c in plan.candidates[1:]}
    assert by_size[25].quality_kept == 5.44 / 34.56
    assert by_size[25].note == (
        "lower bound below the tolerance; flip_rate=1.0000 mean_abs_p_shift=0.7280 shift_minus_repeat=0.7280 (lower 0.5990)"
    )


def jittery_send(near, *, jitter_unpacked=True):
    """A `drive_with` sender: in each round, every near-threshold item lands on 0.52 or 0.48 by a coin seeded by (item,
    round), whatever the pack size; with `jitter_unpacked=False`, one-per-request rounds always answer 0.52."""
    rounds = []

    def send(round_):
        rounds.append(round_.pack_size)
        answers = {}
        for ask in round_.asks:
            text = ask.question.instructions["item"]
            p = base_p(text, near)
            if p == 0.52 and (jitter_unpacked or round_.pack_size != 1):
                p = random.Random(f"{text}/{len(rounds)}").choice([0.52, 0.48])
            answers[ask.key] = NoulA(noul=p)
        requests = -(-len(round_.asks) // round_.pack_size)
        usage = Usage(requests=requests, judgments=len(round_.asks), input_tokens=50 * requests + 10 * len(round_.asks))
        return RoundResult(answers=answers, failed=(), usage=usage, model="m-1")

    return send, rounds


def test_jitter_the_model_has_on_its_own_does_not_block_packing():
    sample, near = items(40, near=20)
    send, rounds = jittery_send(near)

    fitted = drive_with(Filter(QUESTION).fit_steps(sample), send)

    assert rounds == [1, 1, 5, 25, 40]
    plan = fitted.plan
    assert plan.knobs == {"pack_size": 40}
    assert plan.candidates[0].note == (
        "noise floor: pack_size=1 asked again on 20 of 40 items; flip_rate=0.2000 flip_rate_upper=0.3784 mean_abs_p_shift=0.0080"
    )
    assert [c.note for c in plan.candidates[1:]] == [
        "passes; flip_rate=0.3750 mean_abs_p_shift=0.0150 shift_minus_repeat=0.0060 (lower -0.0020)",
        "passes; flip_rate=0.3250 mean_abs_p_shift=0.0130 shift_minus_repeat=0.0040 (lower -0.0040)",
        "passes; flip_rate=0.2250 mean_abs_p_shift=0.0090 shift_minus_repeat=0.0020 (lower -0.0060)",
    ]


def test_the_same_jitter_in_packed_runs_alone_does_block_packing():
    sample, near = items(40, near=20)
    send, _ = jittery_send(near, jitter_unpacked=False)

    fitted = drive_with(Filter(QUESTION).fit_steps(sample), send)

    assert fitted.plan.knobs == {"pack_size": 1}
    assert fitted.plan.candidates[0].note == (
        "chosen: no pack size passed, so one per request; noise floor: pack_size=1 asked again on 20 of 40 items; "
        "flip_rate=0.0000 flip_rate_upper=0.1192 mean_abs_p_shift=0.0000"
        "; repeat identical: a pack size may change P(yes) on at most about two of these items"
    )
    assert fitted.plan.candidates[3].note == (
        "flip rate above the noise floor's 0.1442; flip_rate=0.3000 mean_abs_p_shift=0.0120 "
        "shift_minus_repeat=0.0140 (lower 0.0080)"
    )


def test_every_round_the_fit_sends_is_fresh_and_the_run_rounds_are_not():
    sample, near = items(40, near=8)
    sent = []

    def send(round_):
        sent.append((round_.pack_size, len(round_.asks), round_.fresh))
        answers = {ask.key: NoulA(noul=base_p(ask.question.instructions["item"], near)) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(input_tokens=10 * len(round_.asks)), model="m-1")

    fitted = drive_with(Filter(QUESTION).fit_steps(sample), send)
    drive_with(fitted.run_steps(sample), send)

    assert sent == [(1, 40, True), (1, 20, True), (5, 40, True), (25, 40, True), (40, 40, True), (1, 1, False), (40, 39, False)]


def test_noise_ceiling_is_a_one_sided_wilson_bound():
    assert noise_ceiling(0.0, 0) == 0.0
    assert round(noise_ceiling(0.0, 20), 4) == 0.1192
    assert round(noise_ceiling(0.0, 100), 4) == 0.0263
    assert round(noise_ceiling(0.2, 20), 4) == 0.3784


def nudged_send(near, nudged, *, jitter=False):
    """A `drive_with` sender for a model that repeats itself exactly (or, with `jitter`, whose near-threshold items land on
    0.52 or 0.48 by a coin in every round): in a packed round, each item in `nudged` moves 0.03 toward 0.5, never crossing it."""
    rounds = []

    def send(round_):
        rounds.append(round_.pack_size)
        answers = {}
        for ask in round_.asks:
            text = ask.question.instructions["item"]
            p = base_p(text, near)
            if jitter and p == 0.52:
                p = random.Random(f"{text}/{len(rounds)}").choice([0.52, 0.48])
            if round_.pack_size != 1 and int(text.split("-")[1]) in nudged:
                p = p - 0.03 if p > 0.5 else p + 0.03
            answers[ask.key] = NoulA(noul=p)
        requests = -(-len(round_.asks) // round_.pack_size)
        usage = Usage(requests=requests, judgments=len(round_.asks), input_tokens=50 * requests + 10 * len(round_.asks))
        return RoundResult(answers=answers, failed=(), usage=usage, model="m-1")

    return send


def test_a_model_that_repeats_itself_may_still_pack_when_packing_moves_two_answers_but_not_three():
    sample, near = items(40)  # items 2, 3 and 4 are in the half that seed 0 asks again

    two = drive_with(Filter(QUESTION).fit_steps(sample), nudged_send(near, {2, 3}))
    three = drive_with(Filter(QUESTION).fit_steps(sample), nudged_send(near, {2, 3, 4}))

    assert two.plan.knobs == {"pack_size": 40}
    assert two.plan.candidates[3].note == (
        "passes; flip_rate=0.0000 mean_abs_p_shift=0.0015 shift_minus_repeat=0.0030 (lower 0.0000)"
    )
    assert three.plan.knobs == {"pack_size": 1}
    assert three.plan.candidates[3].note == (
        "moves P(yes) more than the repeat run; flip_rate=0.0000 mean_abs_p_shift=0.0023 shift_minus_repeat=0.0045 (lower 0.0015)"
    )


def test_a_model_that_repeats_itself_may_not_pack_when_packing_moves_many_answers_without_flipping_any():
    sample, near = items(40)

    fitted = drive_with(Filter(QUESTION).fit_steps(sample), nudged_send(near, set(range(40))))

    assert fitted.plan.knobs == {"pack_size": 1}
    assert [c.knobs["pack_size"] for c in fitted.plan.candidates[1:]] == [5, 25, 40]
    for candidate in fitted.plan.candidates[1:]:
        assert candidate.note == (
            "moves P(yes) more than the repeat run; flip_rate=0.0000 mean_abs_p_shift=0.0300 "
            "shift_minus_repeat=0.0300 (lower 0.0300)"
        )


def test_a_noisy_model_whose_packed_answers_move_more_than_its_repeat_may_not_pack():
    sample, near = items(40, near=20)

    fitted = drive_with(Filter(QUESTION).fit_steps(sample), nudged_send(near, set(range(20, 40)), jitter=True))

    assert fitted.plan.knobs == {"pack_size": 1}
    assert fitted.plan.candidates[0].note == (
        "chosen: no pack size passed, so one per request; noise floor: pack_size=1 asked again on 20 of 40 items; "
        "flip_rate=0.2000 flip_rate_upper=0.3784 mean_abs_p_shift=0.0080"
    )
    assert fitted.plan.candidates[3].note == (
        "moves P(yes) more than the repeat run; flip_rate=0.2250 mean_abs_p_shift=0.0240 shift_minus_repeat=0.0170 (lower 0.0080)"
    )


def test_pack_evidence_compares_the_change_in_p_yes_with_the_repeat_run_item_by_item():
    reference = {"a": 0.9, "b": 0.6, "c": 0.2, "d": 0.1}
    packed = {"a": 0.8, "b": 0.4, "c": 0.2}
    repeat = {"a": 0.9, "b": 0.5}

    e = pack_evidence(
        reference, packed, ["a", "b", "c", "d"], threshold=0.5, rng=random.Random(0), repeat=repeat, repeat_units=["a", "b"]
    )

    assert e.flip_rate == 2 / 4  # b crosses the threshold; d has no answer
    assert e.quality == 2.1 / 3.2  # credit 0.9 + 0.4 + 0.8 + 0 over best 0.9 + 0.6 + 0.8 + 0.9
    assert round(e.mean_shift, 4) == round((0.1 + 0.2 + 0.0) / 3, 4)
    assert round(e.excess_shift, 4) == round(((0.1 - 0.0) + (0.2 - 0.1)) / 2, 4)
    assert round(e.excess_shift_lower, 4) == 0.1


def test_the_same_seed_gives_the_same_plan():
    sample, near = items(40, near=20)

    first = drive_with(Filter(QUESTION).fit_steps(sample, seed=7), jittery_send(near)[0])
    second = drive_with(Filter(QUESTION).fit_steps(sample, seed=7), jittery_send(near)[0])

    assert first.plan == second.plan


def test_fit_does_not_change_the_filter_it_was_called_on():
    sample, near = items(40, near=8)
    selector = Filter(QUESTION)

    fitted = selector.fit(sample, PackingBackend(near))

    assert selector.plan is None
    assert selector.pack_size == 25
    assert fitted.pack_size == 40


def test_a_plan_survives_save_and_load(tmp_path):
    sample, near = items(40, near=8)
    fitted = Filter(QUESTION).fit(sample, PackingBackend(near, drift_above=5))
    path = tmp_path / "filter.plan.json"

    fitted.plan.save(path)
    loaded = Plan.load(path)

    assert loaded == fitted.plan
    assert Filter(QUESTION, plan=loaded).pack_size == 5


def test_a_run_with_a_plan_packs_at_the_planned_size_after_checking_the_model():
    sample, near = items(40, near=8)
    fitted = Filter(QUESTION).fit(sample, PackingBackend(near, drift_above=5))
    backend = PackingBackend(near)

    result = fitted.run(sample, backend)

    assert backend.sizes == [1, 5, 5, 5, 5, 5, 5, 5, 4]
    assert result.plan == fitted.plan
    assert len(result.kept) == 8 + 16


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_request():
    sample, near = items(40, near=8)
    fitted = Filter(QUESTION).fit(sample, PackingBackend(near, model="m-1"))
    backend = PackingBackend(near, model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(sample, backend)

    assert backend.calls == 1


@pytest.mark.anyio
async def test_a_stream_with_a_plan_fitted_on_another_model_is_refused():
    sample, near = items(40, near=8)
    fitted = await Filter(QUESTION).fit_async(sample, PackingBackend(near, model="m-1"))

    with pytest.raises(PlanMismatchError, match="m-1"):
        [r async for r in fitted.stream(sample[:4], PackingBackend(near, model="m-2"))]


def test_fit_needs_two_distinct_items():
    with pytest.raises(ValueError, match="two distinct"):
        Filter(QUESTION).fit(["item-1", "item-1"], PackingBackend())


def test_plan_auto_fits_on_the_first_items_then_runs_them_all():
    sample, near = items(60, near=8)
    backend = PackingBackend(near, drift_above=5)

    result = filter(sample, QUESTION, backend=backend, plan="auto", fit_on=40)

    assert result.plan.knobs == {"pack_size": 5}
    assert result.plan.sample_size == 40
    assert len(result.p_yes) == 60
    assert len(result.kept) == 8 + 26
