from evisift.evaluation.public_roles import parse_csabstruct, parse_pubmed, score_public_roles

PUBMED = """###24562799
OBJECTIVE	This paper proposes a new retrieval framework for scientific questions today.
BACKGROUND	Prior work has studied ranking for many years in search systems overall.
METHODS	We train a dense retriever on a benchmark corpus of scientific questions.
RESULTS	We show that the model improves accuracy over the baseline system here.

###24562798
BACKGROUND	Ranking has remained a difficult problem for search systems for years.
"""

CS = (
    '{"sentences": ["In this paper, we propose a joint embedding for labels and images in one model.", '
    '"The proposed method uses a recurrent decoder over convolutional features.", '
    '"Results on public benchmarks show that the model improves accuracy over prior systems."], '
    '"labels": ["objective", "method", "result"]}\n'
)


def test_parsers_keep_official_sentence_labels():
    pubmed = parse_pubmed(PUBMED, "test")
    assert [paper.paper_id for paper in pubmed] == ["pubmed:24562799", "pubmed:24562798"]
    assert pubmed[0].sentences[0][1] == "objective"
    assert pubmed[1].sentences[0][1] == "background"
    cs = parse_csabstruct(CS, "test")
    assert cs[0].paper_id == "csabstruct:test:0"
    assert cs[0].sentences[1][1] == "method"


def test_wrong_role_quote_is_not_counted_correct():
    papers = parse_pubmed(PUBMED, "test")
    background = papers[0].sentences[1][0]
    objective = papers[0].sentences[0][0]
    predictions = []
    for paper in papers:
        for field in ("research_objective", "methods", "results"):
            text = None
            if paper.paper_id.endswith("24562799") and field == "research_objective":
                text = background
            elif paper.paper_id.endswith("24562799") and field == "methods":
                text = objective
            predictions.append(
                {
                    "system": "example",
                    "paper_id": paper.paper_id,
                    "field": field,
                    "status": "supported" if text else "unknown",
                    "text": text,
                    "passages": [text] if text else [],
                }
            )
    report = score_public_roles(papers, predictions, bootstrap_samples=20)
    summary = report["example"]
    assert summary["correct_fields"] == 0
    assert summary["accepted_fields"] == 2
    assert summary["field_precision"] == 0.0
    assert summary["precision_ci"]["low"] <= summary["precision_ci"]["high"]


def test_exact_role_sentences_score_as_correct():
    papers = parse_csabstruct(CS, "test")
    paper = papers[0]
    by_field = {
        "research_objective": paper.sentences[0][0],
        "methods": paper.sentences[1][0],
        "results": paper.sentences[2][0],
    }
    predictions = [
        {
            "system": "example",
            "paper_id": paper.paper_id,
            "field": field,
            "status": "supported",
            "text": text,
            "passages": [text],
        }
        for field, text in by_field.items()
    ]
    summary = score_public_roles(papers, predictions, bootstrap_samples=10)["example"]
    assert summary["field_precision"] == 1.0
    assert summary["sentence_recall"] == 1.0
    assert summary["correct_fields"] == 3
