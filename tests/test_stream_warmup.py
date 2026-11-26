"""Warm-up streaming: hold back the first items, fit on them, yield them from the fit's reference answers, stream the rest."""

import contextlib
import gc
import logging
import warnings

import anyio
import pytest

from jephos.algorithm import BackendExecutor
from jephos.backend.base import AskResult
from jephos.plan import PlanMismatchError
from jephos.primitives.filter import Filter, FilteredItem
from jephos.primitives.label import Label, LabeledItem
from jephos.schema import ChoiceA, ChoiceQ, Limits, NoulA, NoulQ

FILTER_QUESTION = NoulQ(instructions="does this fix apply mechanically?")
N_OPTIONS = 30
OPTIONS = {f"o{i}": None for i in range(N_OPTIONS)}
LABEL_QUESTION = ChoiceQ(instructions="which?", criteria=OPTIONS)


def filter_items(count):
    return [f"item-{i}" for i in range(count)]


def p_yes(text):
    return 0.9 if int(text.split("-")[1]) % 2 == 0 else 0.1


class NoulBackend:
    """P(yes) 0.9 for even items, 0.1 for odd ones, whatever the pack size. Every request's items are kept in `asked`. The
    model id becomes `switch_to` after `switch_after` requests; a request holding `hang_on` never returns."""

    def __init__(self, *, model="m-1", switch_after=None, switch_to=None, hang_on=None):
        self.limits = Limits(max_in_flight=4)
        self.model = model
        self.switch_after = switch_after
        self.switch_to = switch_to
        self.hang_on = hang_on
        self.asked: list[list[str]] = []
        self.cancelled = 0

    async def ask(self, state, questions):
        texts = [q.instructions["item"] for q in questions.values()]
        self.asked.append(texts)
        if self.hang_on in texts:
            try:
                await anyio.sleep_forever()
            except anyio.get_cancelled_exc_class():
                self.cancelled += 1
                raise
        model = self.switch_to if self.switch_after is not None and len(self.asked) > self.switch_after else self.model
        answers = {name: NoulA(noul=p_yes(text)) for name, text in zip(questions, texts, strict=True)}
        return AskResult(answers=answers, model=model, request_id="r", input_tokens=10 * len(questions), output_tokens=0)


async def slow_source(first, pause, then):
    """`first` items at once, a pause of `pause` seconds, then `then` items."""
    for item in first:
        yield item
    await anyio.sleep(pause)
    for item in then:
        yield item


# --- Filter -----------------------------------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_warmup_items_come_first_from_the_reference_and_the_rest_follow_under_the_fitted_plan():
    backend = NoulBackend()
    stream = Filter(FILTER_QUESTION).stream(filter_items(40), backend, warmup=20)
    assert stream.plan is None

    results = [r async for r in stream]

    assert results[:20] == [
        FilteredItem("item-0", True, 0.9, 0, "reference"),
        FilteredItem("item-1", False, 0.1, 1, "reference"),
        FilteredItem("item-2", True, 0.9, 2, "reference"),
        FilteredItem("item-3", False, 0.1, 3, "reference"),
        FilteredItem("item-4", True, 0.9, 4, "reference"),
        FilteredItem("item-5", False, 0.1, 5, "reference"),
        FilteredItem("item-6", True, 0.9, 6, "reference"),
        FilteredItem("item-7", False, 0.1, 7, "reference"),
        FilteredItem("item-8", True, 0.9, 8, "reference"),
        FilteredItem("item-9", False, 0.1, 9, "reference"),
        FilteredItem("item-10", True, 0.9, 10, "reference"),
        FilteredItem("item-11", False, 0.1, 11, "reference"),
        FilteredItem("item-12", True, 0.9, 12, "reference"),
        FilteredItem("item-13", False, 0.1, 13, "reference"),
        FilteredItem("item-14", True, 0.9, 14, "reference"),
        FilteredItem("item-15", False, 0.1, 15, "reference"),
        FilteredItem("item-16", True, 0.9, 16, "reference"),
        FilteredItem("item-17", False, 0.1, 17, "reference"),
        FilteredItem("item-18", True, 0.9, 18, "reference"),
        FilteredItem("item-19", False, 0.1, 19, "reference"),
    ]
    assert sorted(results[20:], key=lambda r: r.position) == [
        FilteredItem("item-20", True, 0.9, 20, "planned"),
        FilteredItem("item-21", False, 0.1, 21, "planned"),
        FilteredItem("item-22", True, 0.9, 22, "planned"),
        FilteredItem("item-23", False, 0.1, 23, "planned"),
        FilteredItem("item-24", True, 0.9, 24, "planned"),
        FilteredItem("item-25", False, 0.1, 25, "planned"),
        FilteredItem("item-26", True, 0.9, 26, "planned"),
        FilteredItem("item-27", False, 0.1, 27, "planned"),
        FilteredItem("item-28", True, 0.9, 28, "planned"),
        FilteredItem("item-29", False, 0.1, 29, "planned"),
        FilteredItem("item-30", True, 0.9, 30, "planned"),
        FilteredItem("item-31", False, 0.1, 31, "planned"),
        FilteredItem("item-32", True, 0.9, 32, "planned"),
        FilteredItem("item-33", False, 0.1, 33, "planned"),
        FilteredItem("item-34", True, 0.9, 34, "planned"),
        FilteredItem("item-35", False, 0.1, 35, "planned"),
        FilteredItem("item-36", True, 0.9, 36, "planned"),
        FilteredItem("item-37", False, 0.1, 37, "planned"),
        FilteredItem("item-38", True, 0.9, 38, "planned"),
        FilteredItem("item-39", False, 0.1, 39, "planned"),
    ]
    assert stream.plan.knobs == {"pack_size": 20}
    assert stream.plan.sample_size == 20


@pytest.mark.anyio
async def test_the_warmup_items_are_asked_only_by_the_fit_and_the_rest_at_the_fitted_pack_size():
    backend = NoulBackend()

    _ = [r async for r in Filter(FILTER_QUESTION).stream(filter_items(40), backend, warmup=20)]

    # The fit: 20 reference requests of one, 10 repeats of one, 4 requests of 5 and 1 of 20.
    fit_requests = backend.asked[:35]
    assert sorted(len(r) for r in fit_requests) == [1] * 30 + [5] * 4 + [20]
    assert sorted({text for request in fit_requests for text in request}, key=lambda t: int(t[5:])) == [
        "item-0",
        "item-1",
        "item-2",
        "item-3",
        "item-4",
        "item-5",
        "item-6",
        "item-7",
        "item-8",
        "item-9",
        "item-10",
        "item-11",
        "item-12",
        "item-13",
        "item-14",
        "item-15",
        "item-16",
        "item-17",
        "item-18",
        "item-19",
    ]
    # After the fit, one request for the 20 later items and none for a warm-up item.
    assert backend.asked[35:] == [
        [
            "item-20",
            "item-21",
            "item-22",
            "item-23",
            "item-24",
            "item-25",
            "item-26",
            "item-27",
            "item-28",
            "item-29",
            "item-30",
            "item-31",
            "item-32",
            "item-33",
            "item-34",
            "item-35",
            "item-36",
            "item-37",
            "item-38",
            "item-39",
        ]
    ]


@pytest.mark.anyio
async def test_usage_counts_the_fit_and_the_rest_of_the_stream():
    backend = NoulBackend()
    stream = Filter(FILTER_QUESTION).stream(filter_items(40), backend, warmup=20)

    _ = [r async for r in stream]

    usage = stream.usage()
    assert usage.requests == 36
    assert usage.judgments == 90  # fit: 20 reference + 10 repeat + 20 at pack size 5 + 20 at 20; then 20 later items
    assert usage.input_tokens == 900
    assert usage.cached == 0


@pytest.mark.anyio
async def test_the_stream_can_be_used_as_an_async_context_manager():
    backend = NoulBackend()

    async with Filter(FILTER_QUESTION).stream(filter_items(25), backend, warmup=20) as stream:
        positions = [r.position async for r in stream]
        plan = stream.plan

    assert positions[:20] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert sorted(positions[20:]) == [20, 21, 22, 23, 24]
    assert plan.knobs == {"pack_size": 20}


@pytest.mark.anyio
async def test_a_slow_input_fits_on_what_arrived_before_the_timeout():
    backend = NoulBackend()
    source = slow_source(filter_items(25), 0.3, filter_items(30)[25:])

    stream = Filter(FILTER_QUESTION).stream(source, backend, warmup=100, warmup_timeout=0.05)
    results = [r async for r in stream]

    assert [(r.position, r.shape) for r in results[:25]] == [(i, "reference") for i in range(25)]
    assert sorted((r.position, r.item, r.shape) for r in results[25:]) == [
        (25, "item-25", "planned"),
        (26, "item-26", "planned"),
        (27, "item-27", "planned"),
        (28, "item-28", "planned"),
        (29, "item-29", "planned"),
    ]
    assert stream.plan.sample_size == 25


@pytest.mark.anyio
async def test_too_few_items_before_the_timeout_streams_everything_on_defaults(caplog):
    backend = NoulBackend()
    source = slow_source(filter_items(5), 0.3, filter_items(10)[5:])

    with caplog.at_level(logging.WARNING):
        stream = Filter(FILTER_QUESTION, pack_size=3).stream(source, backend, warmup=100, warmup_timeout=0.05)
        results = [r async for r in stream]

    assert stream.plan is None
    assert sorted(results, key=lambda r: r.position) == [
        FilteredItem("item-0", True, 0.9, 0, "planned"),
        FilteredItem("item-1", False, 0.1, 1, "planned"),
        FilteredItem("item-2", True, 0.9, 2, "planned"),
        FilteredItem("item-3", False, 0.1, 3, "planned"),
        FilteredItem("item-4", True, 0.9, 4, "planned"),
        FilteredItem("item-5", False, 0.1, 5, "planned"),
        FilteredItem("item-6", True, 0.9, 6, "planned"),
        FilteredItem("item-7", False, 0.1, 7, "planned"),
        FilteredItem("item-8", True, 0.9, 8, "planned"),
        FilteredItem("item-9", False, 0.1, 9, "planned"),
    ]
    assert all(len(request) <= 3 for request in backend.asked)
    assert "5 of 100 warm-up item(s) arrived, fewer than the 20 a fit needs; streaming on defaults" in caplog.text


@pytest.mark.anyio
async def test_an_input_shorter_than_the_warmup_but_long_enough_is_fitted_on_and_yielded_whole():
    backend = NoulBackend()

    stream = Filter(FILTER_QUESTION).stream(filter_items(22), backend, warmup=50)
    results = [r async for r in stream]

    assert [(r.position, r.shape) for r in results] == [(i, "reference") for i in range(22)]
    assert stream.plan.sample_size == 22
    assert len(backend.asked) == 39  # the fit alone: 22 reference, 11 repeats, 5 requests of up to 5 items, 1 of 22


@pytest.mark.anyio
async def test_an_input_too_short_to_fit_on_streams_on_defaults(caplog):
    backend = NoulBackend()

    with caplog.at_level(logging.WARNING):
        stream = Filter(FILTER_QUESTION).stream(filter_items(3), backend, warmup=50)
        results = [r async for r in stream]

    assert stream.plan is None
    assert sorted((r.position, r.shape) for r in results) == [(0, "planned"), (1, "planned"), (2, "planned")]
    assert backend.asked == [["item-0", "item-1", "item-2"]]
    assert "3 of 50 warm-up item(s) arrived" in caplog.text


@pytest.mark.anyio
async def test_the_fitted_plan_is_checked_on_the_first_response_after_the_warmup():
    backend = NoulBackend(switch_after=35, switch_to="m-2")
    stream = Filter(FILTER_QUESTION).stream(filter_items(40), backend, warmup=20)
    seen = []

    with pytest.raises(PlanMismatchError):
        async for r in stream:
            seen.append(r.shape)

    assert seen == ["reference"] * 20


@pytest.mark.anyio
async def test_closing_after_the_first_warmup_item_sends_nothing_more():
    backend = NoulBackend()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = Filter(FILTER_QUESTION).stream(filter_items(40), backend, warmup=20)
        async with contextlib.aclosing(stream):
            first = await anext(stream)
        del stream
        gc.collect()
    await anyio.sleep(0.1)

    assert first == FilteredItem("item-0", True, 0.9, 0, "reference")
    assert len(backend.asked) == 35
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


@pytest.mark.anyio
async def test_closing_while_a_later_request_is_in_flight_cancels_it():
    backend = NoulBackend(hang_on="item-20")
    stream = Filter(FILTER_QUESTION).stream(filter_items(60), backend, warmup=20)

    seen = []
    with anyio.fail_after(2):
        async with stream:
            async for r in stream:
                seen.append(r.position)
                if r.position == 40:
                    break

    # Under the fitted pack size of 20, items 20-39 share the request that never returns; items 40-59 share the next.
    assert seen[:20] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert seen[20] == 40
    assert backend.asked[35:] == [
        [
            "item-20",
            "item-21",
            "item-22",
            "item-23",
            "item-24",
            "item-25",
            "item-26",
            "item-27",
            "item-28",
            "item-29",
            "item-30",
            "item-31",
            "item-32",
            "item-33",
            "item-34",
            "item-35",
            "item-36",
            "item-37",
            "item-38",
            "item-39",
        ],
        [
            "item-40",
            "item-41",
            "item-42",
            "item-43",
            "item-44",
            "item-45",
            "item-46",
            "item-47",
            "item-48",
            "item-49",
            "item-50",
            "item-51",
            "item-52",
            "item-53",
            "item-54",
            "item-55",
            "item-56",
            "item-57",
            "item-58",
            "item-59",
        ],
    ]
    assert backend.cancelled == 1


@pytest.mark.anyio
async def test_a_failed_reference_answer_is_yielded_as_failed_after_the_answered_warmup_items():
    class OneUnanswered(NoulBackend):
        async def ask(self, state, questions):
            result = await super().ask(state, questions)
            answers = {n: a for n, a in result.answers.items() if questions[n].instructions["item"] != "item-3"}
            return AskResult(
                answers=answers, model=result.model, request_id="r", input_tokens=result.input_tokens, output_tokens=0
            )

    stream = Filter(FILTER_QUESTION).stream(filter_items(20), OneUnanswered(), warmup=20)
    results = [r async for r in stream]

    assert [r.position for r in results] == [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 3]
    assert results[-1] == FilteredItem("item-3", None, None, 3, "reference")


def test_warmup_arguments_are_refused_when_the_stream_is_made():
    backend = NoulBackend()
    with pytest.raises(ValueError, match="warmup_timeout applies only with warmup"):
        Filter(FILTER_QUESTION).stream(filter_items(3), backend, warmup_timeout=1.0)
    fitted_plan = Filter(FILTER_QUESTION).fit(filter_items(20), NoulBackend()).plan
    with pytest.raises(ValueError, match="already has a plan"):
        Filter(FILTER_QUESTION, plan=fitted_plan).stream(filter_items(3), backend, warmup=20)
    assert backend.asked == []


# --- Label ------------------------------------------------------------------------------------------------------------


class TruthBackend:
    """Each item's text is 'item-<i>=o<j>': o<j> is the option the model believes in, given 0.8 when shown. `shown` keeps
    how many options each question showed, in order."""

    def __init__(self):
        self.limits = Limits(max_in_flight=4)
        self.shown: list[int] = []

    async def ask(self, state, questions):
        answers = {}
        for name, question in questions.items():
            truth = question.instructions["item"].split("=")[1]
            names = list(question.criteria)
            self.shown.append(len(names))
            if truth in names:
                rest = 0.2 / (len(names) - 1)
                probabilities = {n: (0.8 if n == truth else rest) for n in names}
                answers[name] = ChoiceA(choice=truth, confidence=0.8, probabilities=probabilities)
            else:
                answers[name] = ChoiceA(choice=names[0], confidence=0.1, probabilities={n: 1 / len(names) for n in names})
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=len(questions), output_tokens=0)


def label_items(count):
    return [f"item-{i}=o{i % N_OPTIONS}" for i in range(count)]


def truth_third(item, k):
    truth = item.split("=")[1]
    others = [o for o in OPTIONS if o != truth]
    return (others[:2] + [truth] + others[2:])[:k]


@pytest.mark.anyio
async def test_a_label_warmup_yields_reference_picks_then_shows_later_items_the_planned_option_count():
    backend = TruthBackend()
    labeler = Label(LABEL_QUESTION, shortlist=truth_third, shortlist_id="s")

    stream = labeler.stream(label_items(30), backend, warmup=20)
    results = [r async for r in stream]

    assert results[:3] == [
        LabeledItem("item-0=o0", "o0", None, 0.8, 0, "reference"),
        LabeledItem("item-1=o1", "o1", None, 0.8, 1, "reference"),
        LabeledItem("item-2=o2", "o2", None, 0.8, 2, "reference"),
    ]
    assert [(r.position, r.shape) for r in results[:20]] == [(i, "reference") for i in range(20)]
    assert sorted((r.position, r.outcome, r.shape) for r in results[20:]) == [
        (20, "o20", "planned"),
        (21, "o21", "planned"),
        (22, "o22", "planned"),
        (23, "o23", "planned"),
        (24, "o24", "planned"),
        (25, "o25", "planned"),
        (26, "o26", "planned"),
        (27, "o27", "planned"),
        (28, "o28", "planned"),
        (29, "o29", "planned"),
    ]
    assert stream.plan.knobs == {"options_per_judgment": 5}
    # The fit: every option for the 20 warm-up items, then 5 options for them; then 5 options for the 10 later items.
    assert backend.shown == [30] * 20 + [5] * 20 + [5] * 10


def test_a_label_warmup_without_a_shortlist_is_refused_when_the_stream_is_made():
    with pytest.raises(ValueError, match="fit needs a Choice question and a shortlist"):
        Label(LABEL_QUESTION).stream(label_items(30), TruthBackend(), warmup=20)


# --- streams and a resumed journal ------------------------------------------------------------------------------------


class NeverCalled:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("a resumed stream must not ask what the journal holds")


@pytest.mark.anyio
async def test_a_stream_resumed_from_its_journal_asks_nothing_it_already_answered(tmp_path):
    journal = tmp_path / "j.jsonl"
    first = BackendExecutor(NoulBackend(), journal_path=journal)
    _ = [r async for r in Filter(FILTER_QUESTION).stream(filter_items(4), first)]
    first.close()

    resumed = BackendExecutor(NeverCalled(), journal_path=journal, resume=True)
    stream = Filter(FILTER_QUESTION).stream(filter_items(4), resumed)
    results = [r async for r in stream]
    resumed.close()

    assert sorted(results, key=lambda r: r.position) == [
        FilteredItem("item-0", True, 0.9, 0),
        FilteredItem("item-1", False, 0.1, 1),
        FilteredItem("item-2", True, 0.9, 2),
        FilteredItem("item-3", False, 0.1, 3),
    ]
    assert stream.usage().cached == 4
    assert stream.usage().judgments == 4
    assert stream.usage().requests == 0
