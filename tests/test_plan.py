import pytest

from jephos.plan import CandidateEstimate, Plan, PlanMismatchError


def make_plan(**overrides):
    fields = dict(
        primitive="label",
        knobs={"options_per_judgment": 20},
        tolerance=0.97,
        metric="expected_accuracy_ratio",
        quality_kept=0.98,
        quality_lower=0.972,
        cost_ratio=0.3,
        model="jev-1.14.0",
        question_digest="abc",
        shortlist_id="bge",
        sample_size=200,
        seed=0,
        candidates=(CandidateEstimate({"options_per_judgment": 20}, 0.98, 0.972, 0.3),),
    )
    fields.update(overrides)
    return Plan(**fields)


def test_a_plan_round_trips_through_json_and_files(tmp_path):
    plan = make_plan()
    path = tmp_path / "plan.json"

    plan.save(path)

    assert Plan.load(path) == plan
    assert Plan.from_json(plan.to_json()) == plan


def test_check_passes_for_the_same_model_question_and_shortlist():
    make_plan().check(model="jev-1.14.0", question_digest="abc", shortlist_id="bge")


def test_check_refuses_a_different_question():
    with pytest.raises(PlanMismatchError, match="different question"):
        make_plan().check(model="jev-1.14.0", question_digest="other", shortlist_id="bge")


def test_check_refuses_a_different_shortlist_fingerprint():
    with pytest.raises(PlanMismatchError, match="shortlist 'bge'"):
        make_plan().check(model="jev-1.14.0", question_digest="abc", shortlist_id="other")


def test_check_refuses_a_different_model():
    with pytest.raises(PlanMismatchError, match="jev-1.14.0"):
        make_plan().check(model="jev-1.15.0", question_digest="abc", shortlist_id="bge")


def test_two_unset_shortlist_ids_compare_equal():
    make_plan(shortlist_id=None).check(model="jev-1.14.0", question_digest="abc", shortlist_id=None)


def test_a_run_that_has_no_model_yet_is_not_refused_on_model():
    make_plan().check(model=None, question_digest="abc", shortlist_id="bge")


def test_check_refuses_a_plan_of_another_primitive():
    with pytest.raises(PlanMismatchError, match="label plan, not a filter plan"):
        make_plan().check(model="jev-1.14.0", question_digest="abc", shortlist_id="bge", primitive="filter")
