"""Unified SASRec / rating heuristic / LLM runner and locked evaluation."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import fingerprint, load_config, project_path, read_jsonl, write_json
from src.eval import evaluate
from src.rerank_llm import rerank_users


def run_experiment(exp_name, config=None, mock=False):
    config = config or load_config()
    experiment = config["experiments"][exp_name]
    rows = read_jsonl(project_path(config["paths"]["candidates"]))
    prepared = json.loads(project_path(config["paths"]["prepared"]).read_text(encoding="utf-8"))
    mode = "mock" if mock or prepared["synthetic"] else "real"
    # Same exported users, histories, target IDs and candidates in every method.
    cohort = fingerprint(rows)
    directory = project_path(config["paths"]["outputs"]) / mode / exp_name
    results, cost_info = [], {"total_cost_usd": 0.0, "budget_exhausted": False,
                             "cost_is_estimate": False}
    if experiment["kind"] == "llm":
        results, cost_info = asyncio.run(rerank_users(rows, experiment, config, directory, mode == "mock"))
        rankings = {result["user_id"]: result["ranked_ids"] for result in results}
    else:
        rankings = {}
        for row in rows:
            candidates = row["candidates"]
            if experiment["kind"] == "heuristic":
                candidates = candidates[:experiment["candidate_count"]]
                weight = config["sasrec"]["heuristic_rating_weight"]
                # Fixed linear score: normalized SASRec rank + normalized rating.
                size = len(candidates)
                ordered = sorted(enumerate(candidates), key=lambda pair:
                                 -((size - pair[0]) / size
                                   + weight * (pair[1].get("average_rating") or 0.0) / 5.0))
                candidates = [item for _, item in ordered]
            rankings[str(row["user_id"])] = [item["parent_asin"] for item in candidates][:10]
    metrics = evaluate(rows, rankings)
    parsed = [result for result in results if result["raw_response"] is not None]
    logs = read_jsonl(directory / "logs.jsonl")
    # One ledger entry per API attempt, including unresolved crash reservations.
    ledger = {row.get("call_id", f"legacy-{index}"): row for index, row in enumerate(logs)}
    accounted = list(ledger.values())
    total_tokens = cost_info.get("total_tokens", sum(row.get("prompt_tokens", 0) + row.get("completion_tokens", 0) for row in accounted))
    tokens_per_query = total_tokens / len(rows) if rows else 0.0
    tokens_per_1000_queries = tokens_per_query * 1000
    summary = {
        "experiment": exp_name, "kind": experiment["kind"], "mode": mode,
        "cohort_id": cohort, "synthetic": prepared["synthetic"], **metrics, **cost_info,
        "total_tokens": total_tokens,
        "tokens_per_query": tokens_per_query,
        "tokens_per_1000_queries": tokens_per_1000_queries,
        "cost_per_1000_queries_usd": cost_info["total_cost_usd"] * 1000 / len(rows) if rows else 0.0,
        "parse_fallback_rate": sum(result["had_fallback"] for result in parsed) / len(parsed) if parsed else 0.0,
        "overall_fallback_rate": sum(result["had_fallback"] for result in results) / len(results) if results else 0.0,
        "budget_skipped_users": sum(result["status"] == "budget_skipped" for result in results),
        "api_failed_users": sum(result.get("error") is not None and result["status"] == "completed"
                                for result in results),
        "llm_covered_users": sum(result["raw_response"] is not None for result in results),
        "prompt_tokens": sum(row["prompt_tokens"] for row in accounted),
        "completion_tokens": sum(row["completion_tokens"] for row in accounted),
        "api_attempts": sum(row["status"] != "budget_skipped" for row in accounted),
        "mean_latency_ms": sum(result["latency_ms"] for result in results) / len(results) if results else 0.0,
        "config": config, "rankings": rankings,
    }
    write_json(directory / "summary.json", summary)
    budget_metric = config.get("llm", {}).get("budget_metric", "usd")
    metric_display = f"{tokens_per_query:.0f} tok/q" if budget_metric == "tokens" else f"{summary['cost_per_1000_queries_usd']:.4f}"
    print(f"| {exp_name} ({mode}) | {metrics['users']} | {metrics['ndcg_at_10']:.6f} "
          f"| {metrics['recall_at_10']:.6f} | {metric_display} "
          f"| {summary['parse_fallback_rate']:.2%} | {summary['budget_skipped_users']} |")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    run_experiment(args.exp, load_config(args.config), args.mock)


if __name__ == "__main__":
    main()
