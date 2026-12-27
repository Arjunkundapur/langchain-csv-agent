"""Compare top-two retrieval quality against hand-labelled sample records."""

import argparse
import json
import math
from statistics import mean

from rag import RowIndex, has_evidence


NEGATIVES = ["s", "Weather tomorrow?", "Show 999 orders", "Which region had 360 orders?"]

CASES = [
    ("Show both North records", {"row-1", "row-5"}),
    ("Which region has missing revenue?", {"row-3"}),
    ("Where are orders missing?", {"row-4"}),
    ("What revenue was recorded for North with 12 orders?", {"row-1"}),
    ("Which region earned 160?", {"row-2"}),
    ("Show the record with 10 orders", {"row-5"}),
    ("Find the sales figure for West", {"row-4"}),
    ("Which two entries have missing values?", {"row-3", "row-4"}),
]


def metrics(ids, relevant, k=2):
    ranks = [i for i, source in enumerate(ids[:k], 1) if source in relevant]
    dcg = sum(1 / math.log2(i + 1) for i in ranks)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return {
        f"recall@{k}": len(ranks) / len(relevant),
        f"mrr@{k}": 1 / ranks[0] if ranks else 0,
        f"ndcg@{k}": dcg / ideal,
    }


def evaluate(index):
    cases = []
    for question, relevant in CASES:
        before, after = index.search(question)
        case = {"question": question, "expected": sorted(relevant)}
        for name, hits in (("baseline", before), ("reranked", after)):
            ids = [hit.source for hit in hits]
            case[name] = {"ranking": ids, **metrics(ids, relevant)}
        cases.append(case)
    summary = {
        stage: {metric: mean(c[stage][metric] for c in cases)
                for metric in ("recall@2", "mrr@2", "ndcg@2")}
        for stage in ("baseline", "reranked")
    }
    regressions = [case["question"] for case in cases
                   if any(case["reranked"][metric] < case["baseline"][metric]
                          for metric in summary["baseline"])]
    false_matches = [question for question in NEGATIVES
                     if has_evidence(question, index.search(question)[1][:2])]
    return {"summary": summary, "cases": cases, "regressions": regressions,
            "abstention": {"total": len(NEGATIVES), "false_matches": false_matches}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-model", help="Use a local Ollama encoder instead of offline TF-IDF")
    args = parser.parse_args()
    encoder = None
    if args.embedding_model:
        from langchain_ollama import OllamaEmbeddings
        encoder = OllamaEmbeddings(model=args.embedding_model, client_kwargs={"timeout": 60})
    report = evaluate(RowIndex(encoder))
    report["encoder"] = args.embedding_model or "tf-idf"
    print(json.dumps(report, indent=2))
    if not encoder and (report["abstention"]["false_matches"] or report["regressions"] or
                        any(value < 0.9 for value in report["summary"]["reranked"].values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
