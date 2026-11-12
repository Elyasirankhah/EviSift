import pytest

from evisift.evaluation.coda19 import parse_coda_document

DOCUMENT = {
    "paper_id": "abc",
    "metadata": {"coda_data_split": "test"},
    "abstract": [
        {
            "sentences": [
                [
                    {"segment_text": "The purpose of this review was to assess dengue burden.", "crowd_label": "purpose"},
                    {"segment_text": "We searched PubMed for articles.", "crowd_label": "method"},
                ]
            ]
        }
    ],
}


def test_coda_segments_use_the_fixed_map():
    paper = parse_coda_document(DOCUMENT)
    assert paper is not None
    assert paper.paper_id == "coda:abc"
    assert paper.split == "test"
    assert paper.sentences[0][1] == "objective"
    assert paper.sentences[1][1] == "methods"


def test_coda_rejects_an_unmapped_label():
    broken = {
        "paper_id": "abc",
        "metadata": {"coda_data_split": "test"},
        "abstract": [{"sentences": [[{"segment_text": "A conclusion sentence here.", "crowd_label": "conclusion"}]]}],
    }
    with pytest.raises(ValueError):
        parse_coda_document(broken)
