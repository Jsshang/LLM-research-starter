"""Plot actual costs/quality; mock and real results are never mixed."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_config, project_path


def plot_pareto(config=None, mode="real"):
    config = config or load_config()
    root = project_path(config["paths"]["outputs"])
    sources = sorted((root / mode).glob("**/summary.json"), key=lambda path: path.stat().st_mtime)
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in sources]
    baselines = [summary for summary in summaries if summary["kind"] == "sasrec"]
    if not baselines:
        raise FileNotFoundError(f"No SASRec baseline in {root / mode}; run --exp sasrec first")
    baseline = baselines[-1]
    # Different exported users/candidates cannot be scientifically compared.
    points = [summary for summary in summaries if summary["cohort_id"] == baseline["cohort_id"]]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=config["plot"]["figsize"])
    ax.axhline(baseline["ndcg_at_10"], linestyle="--", color="gray", label="SASRec baseline")
    use_tokens = config.get("plot", {}).get("metric") == "tokens" or config.get("llm", {}).get("budget_metric") == "tokens"
    x_key = "tokens_per_query" if use_tokens else "cost_per_1000_queries_usd"

    for point in points:
        label = point["experiment"]
        if point["budget_skipped_users"]:
            label += " (budget hybrid)"
        x_val = point.get(x_key, point.get("cost_per_1000_queries_usd", 0.0))
        ax.scatter(x_val, point["ndcg_at_10"], s=45)
        ax.annotate(label, (x_val, point["ndcg_at_10"]),
                    xytext=(5, 6), textcoords="offset points", fontsize=8)
    # Non-dominated frontier; at equal cost only the highest-quality point survives.
    ordered = sorted(points, key=lambda point: (point.get(x_key, 0.0), -point["ndcg_at_10"]))
    frontier, best = [], -1.0
    for point in ordered:
        if point["ndcg_at_10"] > best:
            frontier.append(point)
            best = point["ndcg_at_10"]
    ax.plot([point.get(x_key, 0.0) for point in frontier],
            [point["ndcg_at_10"] for point in frontier], linestyle=":", color="tab:blue", label="Pareto frontier")
    if use_tokens:
        ax.set_xlabel("Tokens per query (simulated)" if mode == "mock" else "Tokens per query")
    else:
        ax.set_xlabel("USD per 1,000 queries (simulated)" if mode == "mock" else "USD per 1,000 queries")
    ax.set_ylabel("NDCG@10")
    ax.set_title("SASRec + LLM cost-quality trade-off" + (" — MOCK / simulated costs" if mode == "mock" else ""))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output = root / config["plot"]["filename"]
    fig.savefig(output, dpi=config["plot"]["dpi"])
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "mock"], default="real")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(plot_pareto(load_config(args.config), args.mode))


if __name__ == "__main__":
    main()
