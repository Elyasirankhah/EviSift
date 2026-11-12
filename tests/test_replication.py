import json

from evisift.evaluation.public_roles import SCORED_FIELDS, _summarize
from evisift.evaluation.replication import (
    compare_corpora,
    count_array,
    f1_from_sums,
    pack_outcomes,
    paired_seed_bootstrap,
    spread,
    unpack_outcomes,
)


def _paper(filled: bool, correct: bool, gold: bool = True) -> dict:
    return {
        field: {
            "gold_present": gold,
            "gold_sentences": int(gold),
            "filled": filled,
            "field_correct": filled and correct,
            "predicted_passages": int(filled),
            "correct_passages": int(filled and correct),
            "recovered_sentences": int(filled and correct and gold),
        }
        for field in SCORED_FIELDS
    }


def test_pack_round_trip_and_f1_matches_summary():
    outcomes = [_paper(True, True), _paper(True, False), _paper(False, False), _paper(True, False, gold=False)]
    packed = pack_outcomes(outcomes)
    assert unpack_outcomes(packed) == outcomes
    summary = _summarize(outcomes)
    f1 = f1_from_sums(count_array(packed).sum(axis=(0, 1)))
    assert round(f1, 4) == summary["field_f1"]


def test_identical_runs_have_zero_difference():
    run = count_array(pack_outcomes([_paper(True, True), _paper(True, False), _paper(False, False)]))
    report = paired_seed_bootstrap([run, run], [run], samples=50, seed=0, resample_seeds=True)
    assert report["difference_f1"] == 0.0
    assert report["interval_f1"] == {"low": 0.0, "high": 0.0}


def test_better_left_side_is_positive():
    good = count_array(pack_outcomes([_paper(True, True)] * 20))
    bad = count_array(pack_outcomes([_paper(True, i % 2 == 0) for i in range(20)]))
    report = paired_seed_bootstrap([good], [bad], samples=200, seed=0, resample_seeds=False)
    assert report["difference_f1"] > 0
    assert report["interval_f1"]["low"] > 0


def test_spread_reports_sample_sd():
    block = spread([0.5, 0.7])
    assert block["mean"] == 0.6
    assert block["n"] == 2
    assert block["sd"] == round((0.02) ** 0.5, 4)


def test_compare_corpora_pairs_shared_seeds_only():
    good = count_array(pack_outcomes([_paper(True, True)] * 12))
    bad = count_array(pack_outcomes([_paper(True, index % 2 == 0) for index in range(12)]))
    report = compare_corpora(
        [{"seed": 0, "field_f1": 1.0, "counts": good}, {"seed": 1, "field_f1": 1.0, "counts": good}],
        [{"seed": 1, "field_f1": 0.5, "counts": bad}],
        samples=100,
        seed=0,
    )
    assert report["paired_seeds"] == [1]
    assert report["seeds_cs_higher"] == 1
    assert report["seed_mean"]["difference_f1"] > 0
    assert report["spread_csabstruct"]["n"] == 2
    json.dumps(report)
