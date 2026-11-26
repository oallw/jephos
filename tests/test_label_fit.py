"""Label.fit: choosing how many options each item is shown, from a slice, without labels."""

import pytest

from jephos.algorithm import BackendExecutor
from jephos.backend.base import AskResult
from jephos.plan import PlanMismatchError
from jephos.primitives.label import Label
from jephos.schema import ChoiceA, ChoiceQ, Limits

N_OPTIONS = 30
OPTIONS = {f"o{i}": None for i in range(N_OPTIONS)}
QUESTION = ChoiceQ(instructions="which?", criteria=OPTIONS)


class TruthBackend:
    """Each item's text is 'item-<i>=o<j>': o<j> is the option the model believes in. It puts 0.8 on it when shown, and
    otherwise spreads its belief thinly, picking the first option shown."""

    def __init__(self, *, model="m-1"):
        self.limits = Limits(max_in_flight=4)
        self.model = model
        self.shown: list[int] = []
        self.calls = 0

    async def ask(self, state, questions):
        self.calls += 1
        answers = {}
        for name, question in questions.items():
            truth = question.instructions["item"].split("=")[1]
            names = list(question.criteria)
            self.shown.append(len(names))
            if truth in names:
                rest = 0.2 / max(1, len(names) - 1)
                probabilities = {n: (0.8 if n == truth else rest) for n in names}
                answers[name] = ChoiceA(choice=truth, confidence=0.8, probabilities=probabilities)
            else:
                probabilities = {n: 1 / len(names) for n in names}
                answers[name] = ChoiceA(choice=names[0], confidence=1 / len(names), probabilities=probabilities)
        return AskResult(answers=answers, model=self.model, request_id="r", input_tokens=len(self.shown), output_tokens=0)


def items(count=20):
    return [f"item-{i}=o{i % N_OPTIONS}" for i in range(count)]


def shortlist_with_truth_at(rank):
    def shortlist(item, k):
        truth = item.split("=")[1]
        others = [o for o in OPTIONS if o != truth]
        return (others[:rank] + [truth] + others[rank:])[:k]

    return shortlist


def test_fit_picks_the_smallest_option_count_that_keeps_the_tolerance():
    label = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s")

    fitted = label.fit(items(), TruthBackend(), tolerance=0.97)

    assert fitted.plan.knobs == {"options_per_judgment": 5}
    assert fitted.plan.metric == "pooled_expected_accuracy_ratio"
    assert fitted.plan.quality_kept == 1.0
    assert fitted.plan.quality_lower == 1.0
    assert fitted.plan.model == "m-1"
    assert fitted.plan.shortlist_id == "s"
    assert fitted.plan.sample_size == 20


def test_fit_stops_at_the_first_count_that_holds_and_never_asks_a_larger_one():
    backend = TruthBackend()
    label = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s")

    fitted = label.fit(items(), backend, tolerance=0.97)

    assert set(backend.shown) == {30, 5}
    assert [c.knobs["options_per_judgment"] for c in fitted.plan.candidates] == [5]


def test_fit_keeps_every_option_when_no_count_reaches_the_tolerance():
    backend = TruthBackend()
    label = Label(QUESTION, shortlist=shortlist_with_truth_at(25), shortlist_id="s")

    fitted = label.fit(items(), backend, tolerance=0.97)

    assert fitted.plan.knobs == {"options_per_judgment": None}
    assert set(backend.shown) == {30, 5, 10, 20}
    # the shortlist never holds the reference's pick, so only the reference's probabilities count: 0.2/29 for the reshape's
    # pick against 0.8 for the reference's
    assert [c.knobs["options_per_judgment"] for c in fitted.plan.candidates] == [5, 10, 20]
    assert [c.quality_kept for c in fitted.plan.candidates] == [
        pytest.approx(0.00862, abs=1e-5),
        pytest.approx(0.00862, abs=1e-5),
        pytest.approx(0.00862, abs=1e-5),
    ]


class DistractedBackend:
    """Item 'item-<i>=o<j>': o<j> is right and o<j+1> is a decoy. Shown more than ten options, the model puts 0.5 on the decoy
    and 0.4 on o<j>, and picks the decoy; shown fewer, it puts 0.8 on o<j> and 0.1 on the decoy, and picks o<j>."""

    def __init__(self):
        self.limits = Limits(max_in_flight=4)

    async def ask(self, state, questions):
        answers = {}
        for name, question in questions.items():
            truth = question.instructions["item"].split("=")[1]
            decoy = f"o{(int(truth[1:]) + 1) % N_OPTIONS}"
            names = list(question.criteria)
            top, second, pick = (0.5, 0.4, decoy) if len(names) > 10 else (0.8, 0.1, truth)
            rest = (1 - top - second) / (len(names) - 2)
            probabilities = {n: rest for n in names}
            probabilities[pick] = top
            probabilities[truth if pick == decoy else decoy] = second
            answers[name] = ChoiceA(choice=pick, confidence=top, probabilities=probabilities)
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=1, output_tokens=0)


def test_a_reshape_that_beats_the_reference_is_credited_when_it_saw_the_reference_pick():
    def shortlist(item, k):
        truth = int(item.split("=")[1][1:])
        decoy = (truth + 1) % N_OPTIONS
        return ([f"o{truth}", f"o{decoy}"] + [o for o in OPTIONS if o not in (f"o{truth}", f"o{decoy}")])[:k]

    fitted = Label(QUESTION, shortlist=shortlist, shortlist_id="s").fit(items(), DistractedBackend(), tolerance=0.97)

    # pooled posterior: (0.4 + 0.8) / 2 = 0.6 for the reshape's pick, (0.5 + 0.1) / 2 = 0.3 for the reference's
    assert fitted.plan.knobs == {"options_per_judgment": 5}
    assert fitted.plan.quality_kept == pytest.approx(2.0)
    assert fitted.plan.quality_lower == pytest.approx(2.0)


class RecordingExecutor:
    def __init__(self, backend):
        self.inner = BackendExecutor(backend)
        self.rounds = []

    @property
    def limits(self):
        return self.inner.limits

    async def run(self, round):
        self.rounds.append(round)
        return await self.inner.run(round)

    def totals(self):
        return self.inner.totals()


def test_fit_rounds_are_always_asked_anew_and_run_rounds_may_resume():
    executor = RecordingExecutor(TruthBackend())
    fitted = Label(QUESTION, shortlist=shortlist_with_truth_at(25), shortlist_id="s").fit(items(), executor)
    fit_rounds = list(executor.rounds)
    executor.rounds.clear()

    fitted.run(items(4), executor)

    assert [r.fresh for r in fit_rounds] == [True, True, True, True]
    assert [r.fresh for r in executor.rounds] == [False, False]  # the plan check, then the rest


def test_fit_does_not_change_the_label_it_was_called_on():
    label = Label(QUESTION, shortlist=shortlist_with_truth_at(2))

    fitted = label.fit(items(), TruthBackend())

    assert label.plan is None
    assert fitted.plan is not None


def test_a_label_with_a_plan_shows_each_item_only_that_many_options():
    backend = TruthBackend()
    fitted = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s").fit(items(), TruthBackend())

    result = fitted.run(items(8), backend)

    assert set(backend.shown) == {5}
    assert result.outcomes == [f"o{i}" for i in range(8)]
    assert result.plan == fitted.plan


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_request():
    fitted = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s").fit(items(), TruthBackend(model="m-1"))
    backend = TruthBackend(model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(items(8), backend)

    assert backend.calls == 1


def test_a_plan_is_refused_for_a_different_shortlist_fingerprint():
    fitted = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s").fit(items(), TruthBackend())
    other = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="other", plan=fitted.plan)

    with pytest.raises(PlanMismatchError, match="shortlist 's'"):
        other.run(items(4), TruthBackend())


def test_fit_without_a_shortlist_says_there_is_nothing_to_reshape():
    with pytest.raises(ValueError, match="shortlist"):
        Label(QUESTION).fit(items(), TruthBackend())


def test_the_same_seed_gives_the_same_plan():
    label = Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s")

    first = label.fit(items(), TruthBackend(), seed=3)
    second = label.fit(items(), TruthBackend(), seed=3)

    assert first.plan.quality_lower == second.plan.quality_lower
    assert first.plan.knobs == second.plan.knobs


@pytest.mark.anyio
async def test_a_stream_with_a_plan_fitted_on_another_model_is_refused():
    fitted = await Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s").fit_async(
        items(), TruthBackend(model="m-1")
    )

    with pytest.raises(PlanMismatchError, match="m-1"):
        [r async for r in fitted.stream(items(4), TruthBackend(model="m-2"))]


@pytest.mark.anyio
async def test_a_stream_with_a_shortlist_shows_each_item_the_planned_number_of_options():
    backend = TruthBackend()
    fitted = await Label(QUESTION, shortlist=shortlist_with_truth_at(2), shortlist_id="s").fit_async(items(), TruthBackend())

    results = [r async for r in fitted.stream(items(6), backend)]

    assert sorted(r.outcome for r in results) == sorted(f"o{i}" for i in range(6))
    assert set(backend.shown) == {5}
