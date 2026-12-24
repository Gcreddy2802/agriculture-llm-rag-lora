import csv
from pathlib import Path

from agri.retrieval import Index, load_guide


def test_source_and_ids():
    items = load_guide()
    assert len(items) == 41
    assert len({p.crop for p in items}) == 6
    assert all(p.source.startswith("https://extension.umn.edu/vegetables/") for p in items)


def test_exact_retrieval():
    index = Index()
    for p in index.items:
        choices = index.retrieve(p.question)
        assert p.id in [candidate.id for candidate, _ in choices]
        assert all(candidate.crop == p.crop for candidate, _ in choices)


def test_guardrails():
    index = Index()
    for question in ["", "corn", "tomatoes and carrots", "pepper pesticide",
                     "What is the price of tomatoes?", "pea " * 100]:
        assert not index.retrieve(question)


def test_evaluation_is_separate():
    items = load_guide()
    with Path("data/evaluation.tsv").open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file, delimiter="\t"))
    assert len(cases) == 32
    assert not {p.question for p in items} & {c["question"] for c in cases}
    assert {c["expected"] for c in cases} <= {p.id for p in items} | {"-"}


def test_training_labels():
    from agri.train import examples
    rows = examples(load_guide())
    assert len(rows) == 82
    assert sum(label == 0 for _, label in rows) == 41
    assert all(0 <= label <= 3 for _, label in rows)
