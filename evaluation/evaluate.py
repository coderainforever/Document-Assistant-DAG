"""
Evaluation script: measures retrieval and answer quality.
Run after ingesting documents.
Usage: python evaluation/evaluate.py
"""

import json
import time
import requests
from pathlib import Path

API_URL = "http://localhost:8000"
TEST_FILE = Path("evaluation/test_qa_pairs.json")


def evaluate():
    with open(TEST_FILE) as f:
        test_cases = json.load(f)

    print(f"Running evaluation on {len(test_cases)} test cases...\n")

    results = []
    for i, case in enumerate(test_cases, 1):
        question = case["question"]
        expected = case["expected_answer"]

        resp = requests.post(f"{API_URL}/query", json={"question": question})
        data = resp.json()
        answer = data["answer"]
        sources = data["sources"]

        # Simple keyword overlap score (replace with RAGAS for production)
        expected_words = set(expected.lower().split())
        answer_words = set(answer.lower().split())
        overlap = len(expected_words & answer_words) / max(len(expected_words), 1)

        result = {
            "question": question,
            "expected": expected,
            "answer": answer,
            "overlap_score": round(overlap, 3),
            "num_sources": len(sources),
            "latency_s": data["total_time_s"],
            "top_source": sources[0]["source"] if sources else None,
        }
        results.append(result)

        print(f"[{i}/{len(test_cases)}] Q: {question[:60]}...")
        print(f"  Overlap: {overlap:.2%} | Latency: {data['total_time_s']}s | Sources: {len(sources)}")

    # Summary
    avg_overlap = sum(r["overlap_score"] for r in results) / len(results)
    avg_latency = sum(r["latency_s"] for r in results) / len(results)

    print(f"\n{'='*50}")
    print(f"Results Summary")
    print(f"{'='*50}")
    print(f"Test cases:       {len(results)}")
    print(f"Avg overlap:      {avg_overlap:.2%}")
    print(f"Avg latency:      {avg_latency:.2f}s")

    # Save results
    out_path = Path("evaluation/results.json")
    with open(out_path, "w") as f:
        json.dump({"summary": {"avg_overlap": avg_overlap, "avg_latency": avg_latency}, "cases": results}, f, indent=2)
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    evaluate()
