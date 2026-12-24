import csv
import json
from pathlib import Path

from agri.reader import Reader
from agri.retrieval import Index


def evaluate():
    index = Index()
    with Path("data/evaluation.tsv").open(encoding="utf-8") as file:
        cases = list(csv.DictReader(file, delimiter="\t"))
    results = []
    for case in cases:
        found = index.retrieve(case["question"])
        options = [p for p, _ in found]
        results.append({**case, "candidates": [p.id for p in options],
                        "retrieval": options[0].id if options else "-"})
    for name, adapter in [("base", None), ("lora", "models/adapter")]:
        reader = Reader(adapter)
        for row in results:
            options = [p for p, _ in index.retrieve(row["question"])]
            choice = reader.choose(row["question"], options)
            row[name] = choice.id if choice else "-"
        del reader
    supported = [row for row in results if row["expected"] != "-"]
    unsupported = [row for row in results if row["expected"] == "-"]
    summary = {
        "supported": len(supported), "unsupported": len(unsupported),
        "recall_at_3": sum(r["expected"] in r["candidates"] for r in supported),
        "correct": {key: sum(r[key] == r["expected"] for r in supported)
                    for key in ("retrieval", "base", "lora")},
        "abstained": {key: sum(r[key] == "-" for r in unsupported)
                      for key in ("retrieval", "base", "lora")},
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation.json").write_text(json.dumps({"summary": summary, "cases": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    evaluate()
