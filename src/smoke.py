"""One-process, isolated synthetic end-to-end smoke check; no network or API."""
from __future__ import annotations

import copy
import shutil
import time

# Start before importing torch/pandas/matplotlib so their import cost is counted.
START = time.perf_counter()

from src.common import load_config, project_path, write_json
from src.data_prep import prepare
from src.train_sasrec import train_and_export
from src.run_experiment import run_experiment
from src.plot_pareto import plot_pareto


def main():
    config = copy.deepcopy(load_config())
    original_root = project_path(config["paths"]["outputs"])
    root = original_root / "smoke"
    config["paths"].update({"outputs": str(root), "prepared": str(root / "prepared.json"),
                            "candidates": str(root / "sasrec_top50.jsonl")})
    for key in config["sasrec"]:
        if key in config["smoke"]:
            config["sasrec"][key] = config["smoke"][key]
    print("[1/5] Synthetic data and chronological split", flush=True)
    prepared = prepare(config, synthetic=True)
    assert prepared["users"], "Synthetic fixture must survive 5-core"
    print("[2/5] Train SASRec and export full-catalog Top-50", flush=True)
    records = train_and_export(config, prepared)
    assert records and all(len(row["candidates"]) == 50 for row in records)
    print("[3/5] Baselines and Mock LLM re-ranking", flush=True)
    summaries = [run_experiment(name, config, mock=True) for name in config["smoke"]["experiments"]]
    print("[4/5] Check unified evaluation and budget", flush=True)
    assert all(summary["users"] == len(records) for summary in summaries)
    assert all(0 <= summary["ndcg_at_10"] <= 1 for summary in summaries)
    assert all(summary["total_cost_usd"] <= config["llm"]["max_budget_usd"] for summary in summaries)
    print("[5/5] Plot Pareto frontier", flush=True)
    output = plot_pareto(config, mode="mock")
    # Requested main plot; real model/data files remain isolated from smoke.
    shutil.copy2(output, original_root / config["plot"]["filename"])
    elapsed = time.perf_counter() - START
    report = {"seconds": elapsed, "users": len(records), "plot": str(output), "mock": True}
    write_json(root / "smoke_report.json", report)
    assert elapsed < config["smoke"]["max_seconds"], f"Smoke took {elapsed:.2f}s; expected <10s"
    print(f"SMOKE PASSED: {len(records)} users, {elapsed:.2f}s; plot: {output}", flush=True)


if __name__ == "__main__":
    main()
