import pytest

from evisift.evaluation.joint_encoder import build_chunk, encode_paper, plan_chunks


def test_plan_chunks_splits_between_units():
    assert plan_chunks([3, 3, 3], budget=8) == [(0, 2), (2, 3)]
    assert plan_chunks([3, 3, 3], budget=12) == [(0, 3)]
    assert plan_chunks([], budget=8) == []


def test_build_chunk_marks_closing_separators():
    ids, positions = build_chunk([[10, 11], [12]], cls_id=1, sep_id=2)
    assert ids == [1, 10, 11, 2, 12, 2]
    assert positions == [3, 5]
    assert [ids[index] for index in positions] == [2, 2]


def test_encode_paper_covers_every_unit_once_within_length():
    units = [[5] * 4, [6] * 4, [7] * 4, [8] * 4]
    windows = encode_paper(units, max_length=11, cls_id=1, sep_id=2)
    covered = []
    for start, ids, positions in windows:
        assert len(ids) <= 11
        covered.extend(range(start, start + len(positions)))
    assert covered == [0, 1, 2, 3]


def test_encode_paper_rejects_uncapped_unit():
    with pytest.raises(ValueError):
        encode_paper([[5] * 20], max_length=11, cls_id=1, sep_id=2)
