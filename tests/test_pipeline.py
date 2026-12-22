"""Self-contained scientific-protocol and safety regression tests; no network."""
from __future__ import annotations

import asyncio
import copy
import json
import math

import pandas as pd
import pytest
import torch

from src.common import load_config, read_jsonl, write_jsonl
from src.data_prep import iterative_k_core, leave_one_out, prepare
from src.eval import evaluate, ndcg_at_10, recall_at_10
from src.rerank_llm import Budget, build_messages, parse_and_fallback_ranking, rerank_users, token_cost
from src.train_sasrec import SASRec, full_catalog_rank


def local_config(tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"] = {"outputs": str(tmp_path), "prepared": str(tmp_path / "prepared.json"),
                       "candidates": str(tmp_path / "candidates.jsonl")}
    config["llm"].update({"retry_base_seconds": 0.0, "concurrency": 2})
    return config


def local_query(user_id="u1"):
    return {"user_id": user_id, "target_id": "i3", "history_ids": ["seen"],
            "history": [{"parent_asin": "seen", "title": "soap"}],
            "candidates": [{"parent_asin": f"i{index}", "title": f"item {index}",
                            "average_rating": 3.0, "review": "public training review"}
                           for index in range(12)]}


def test_local_chronological_leave_one_out_no_overlap():
    frame = pd.DataFrame([{"user_id": "u", "parent_asin": f"i{index}", "timestamp": index}
                          for index in [4, 2, 0, 3, 1]])
    user = leave_one_out(frame)[0]
    assert [row["timestamp"] for row in user["train"]] == [0, 1, 2]
    assert max(row["timestamp"] for row in user["train"]) < user["val"]["timestamp"] < user["test"]["timestamp"]
    assert {row["parent_asin"] for row in user["train"]}.isdisjoint(
        {user["val"]["parent_asin"], user["test"]["parent_asin"]})


def test_local_iterative_core_requires_multiple_passes():
    edges = [("a", "x"), ("a", "y"), ("b", "y"), ("b", "z"), ("c", "z")]
    frame = pd.DataFrame(edges, columns=["user_id", "parent_asin"])
    assert iterative_k_core(frame, 2).empty
    assert len(iterative_k_core(frame, 0)) == len(frame)


@pytest.mark.parametrize("rank, expected", [(1, 1.0), (2, 1 / math.log2(3)),
                                           (3, 0.5), (10, 1 / math.log2(11)), (11, 0.0)])
def test_local_ndcg_matches_hand_calculation(rank, expected):
    ranking = [f"i{index}" for index in range(1, 12)]
    assert ndcg_at_10(ranking, f"i{rank}") == pytest.approx(expected, abs=1e-12)
    assert recall_at_10(ranking, f"i{rank}") == float(rank <= 10)


def test_local_metrics_keep_all_users_and_slice_boundaries():
    users = [{"user_id": str(length), "history_ids": ["x"] * length, "target_id": "yes"}
             for length in (1, 5, 6, 15, 16)]
    metrics = evaluate(users, {"1": ["yes"], "16": ["yes"]})
    assert metrics["users"] == 5
    assert metrics["ndcg_at_10"] == pytest.approx(2 / 5)
    assert metrics["slices"]["1-5"] == {"users": 2, "ndcg_at_10": 0.5}
    assert metrics["slices"]["6-15"]["users"] == 2
    assert metrics["slices"]["16+"]["ndcg_at_10"] == 1.0
    assert evaluate([], {})["ndcg_at_10"] == 0.0


@pytest.mark.parametrize("raw", [None, "", "{", "[]", "null", "{}", '{"ranked_ids":null}',
                                  '{"ranked_ids":"bad"}', '{"ranked_ids":1}',
                                  '{"ranked_ids":true}', '{"ranked_ids":{}}', '{"ranked_ids":[]}',
                                  '{"ranked_ids":["ghost", "i2", "i2", {}]}'])
def test_local_malformed_and_hallucinated_json_repairs(raw):
    allowed = [f"i{index}" for index in range(12)]
    ranking, fallback = parse_and_fallback_ranking(raw, allowed)
    assert fallback
    assert len(ranking) == 10 and len(set(ranking)) == 10
    assert set(ranking).issubset(allowed)
    if raw and "ghost" in raw:
        assert ranking == ["i2", "i0", "i1", "i3", "i4", "i5", "i6", "i7", "i8", "i9"]
    else:
        assert ranking == allowed[:10]


def test_local_ranking_exact_fit_empty_and_short_catalog():
    ids = [f"i{index}" for index in range(10)]
    assert parse_and_fallback_ranking(json.dumps({"ranked_ids": ids}), ids) == (ids, False)
    assert parse_and_fallback_ranking('{"ranked_ids": []}', []) == ([], False)
    assert parse_and_fallback_ranking('{"ranked_ids": []}', ids, k=0) == ([], False)
    assert parse_and_fallback_ranking('{"ranked_ids": ["b"]}', ["a", "b"]) == (["b", "a"], True)


def test_local_budget_reservation_is_collection_wide():
    async def exercise():
        budget = Budget(2.0)
        assert await asyncio.gather(budget.reserve(1.5), budget.reserve(1.5)) == [True, False]
        await budget.settle(1.5, 1.0)
        assert await budget.reserve(1.0)  # exact-fit legal, not prematurely rejected
        await budget.settle(1.0, 1.0)
        assert budget.spent == 2.0
        assert not await budget.reserve(0.01)
        assert await Budget(0.0).reserve(0.0)
        assert not await Budget(0.0).reserve(0.01)
    asyncio.run(exercise())


def test_local_zero_budget_skips_requests_not_evaluation(tmp_path):
    config = local_config(tmp_path)
    config["llm"]["max_budget_usd"] = 0.0
    called = []
    async def request(messages):
        called.append(messages)
        return '{"ranked_ids": ["i3"]}', 20, 10
    rows = [local_query("u1"), local_query("u2")]
    results, info = asyncio.run(rerank_users(rows, config["experiments"]["mini20_0shot"], config,
                                           tmp_path / "run", request=request))
    assert not called and info["total_cost_usd"] == 0.0 and info["budget_exhausted"]
    assert all(result["had_fallback"] and result["status"] == "budget_skipped" for result in results)
    assert evaluate(rows, {row["user_id"]: row["ranked_ids"] for row in results})["users"] == 2


def test_local_resumed_calls_do_not_spend_twice(tmp_path):
    config = local_config(tmp_path)
    experiment = config["experiments"]["mini20_0shot"]
    rows = [local_query("u1"), local_query("u2")]
    first, first_info = asyncio.run(rerank_users(rows, experiment, config, tmp_path / "run", mock=True))
    line_count = len(read_jsonl(tmp_path / "run" / "logs.jsonl"))
    second, second_info = asyncio.run(rerank_users(rows, experiment, config, tmp_path / "run", mock=True))
    assert first == second and first_info == second_info
    assert len(read_jsonl(tmp_path / "run" / "logs.jsonl")) == line_count
    assert first_info["total_cost_usd"] == pytest.approx(
        2 * token_cost(config["llm"]["mock_prompt_tokens"], config["llm"]["mock_completion_tokens"], experiment))
    assert not first_info["cost_is_estimate"]


def test_local_inflight_crash_reservation_survives_resume(tmp_path):
    config = local_config(tmp_path)
    config["llm"]["max_budget_usd"] = 0.1
    directory = tmp_path / "run"
    write_jsonl(directory / "logs.jsonl", [{"user_id": "old", "status": "inflight", "run_id": "old-run",
                                           "call_id": "old-call", "cost_usd": 0.1,
                                           "cost_is_estimate": True}])
    results, info = asyncio.run(rerank_users([local_query()], config["experiments"]["mini20_0shot"],
                                           config, directory, mock=True))
    assert results[0]["status"] == "budget_skipped"
    assert info["total_cost_usd"] == 0.1 and info["cost_is_estimate"]


def test_local_prompt_omits_labels_and_optional_review_metadata(tmp_path):
    config = local_config(tmp_path)
    row = local_query()
    row["target_id"] = "DO_NOT_LEAK_TARGET"
    for item in row["candidates"]:
        item["public_average_rating"] = "DO_NOT_LEAK_AGGREGATE"
        item["review"] = None
        item["title"] = None
    experiment = copy.deepcopy(config["experiments"]["mini20_0shot"])
    for shots in (None, 0, 2):
        experiment.update({"shots": shots, "include_review": True})
        messages, ids = build_messages(row, experiment, config)
        serialized = json.dumps(messages)
        assert "DO_NOT_LEAK" not in serialized
        assert len(ids) == 12
        assert len(messages) == 2 + 2 * (shots or 0)


def test_local_synthetic_core_split_and_training_only_features(tmp_path):
    config = local_config(tmp_path)
    prepared = prepare(config, synthetic=True)
    assert len(prepared["users"]) == config["data"]["synthetic"]["users"]
    training_ratings = {}
    for user in prepared["users"]:
        assert user["train"][-1]["timestamp"] < user["val"]["timestamp"] < user["test"]["timestamp"]
        for row in user["train"]:
            training_ratings.setdefault(row["parent_asin"], []).append(row["rating"])
    for item, ratings in training_ratings.items():
        assert prepared["items"][item]["average_rating"] == pytest.approx(sum(ratings) / len(ratings))
    assert prepared["eval_user_ids"] == prepare(config, synthetic=True)["eval_user_ids"]


def test_local_sasrec_causal_attention_and_seen_item_mask(tmp_path):
    torch.manual_seed(42)
    config = local_config(tmp_path)["sasrec"]
    config.update({"dropout": 0.0, "num_blocks": 1})
    model = SASRec(4, config).eval()
    a = torch.tensor([[1, 2, 3]])
    b = torch.tensor([[1, 2, 4]])
    with torch.no_grad():
        assert torch.allclose(model(a)[:, :2], model(b)[:, :2], atol=1e-6)
    catalog = ["a", "b", "c", "d"]
    mapping = {item: index + 1 for index, item in enumerate(catalog)}
    assert set(full_catalog_rank(model, ["a", "b"], catalog, mapping, "cpu", 50)) == {"c", "d"}
    assert full_catalog_rank(model, catalog, catalog, mapping, "cpu", 50) == []
    assert full_catalog_rank(model, [], catalog, mapping, "cpu", 0) == []
    assert set(full_catalog_rank(model, [], catalog, mapping, "cpu", 50)) == set(catalog)


def test_local_real_request_chain_reserves_before_concurrent_dispatch(tmp_path):
    config = local_config(tmp_path)
    experiment = config["experiments"]["mini20_0shot"]
    rows = [local_query("u1"), local_query("u2")]
    messages, _ = build_messages(rows[0], experiment, config)
    input_bound = sum(len(message["content"].encode("utf-8")) for message in messages)
    input_bound += config["llm"]["prompt_overhead_tokens"]
    config["llm"]["max_budget_usd"] = token_cost(input_bound, config["llm"]["max_completion_tokens"], experiment)
    calls = []
    async def request(messages):
        calls.append(messages)
        await asyncio.sleep(0.001)
        return '{"ranked_ids": ["i3"]}', 20, 10
    results, info = asyncio.run(rerank_users(rows, experiment, config, tmp_path / "run", request=request))
    assert len(calls) == 1
    assert sum(result["status"] == "budget_skipped" for result in results) == 1
    assert info["total_cost_usd"] == token_cost(20, 10, experiment)
    assert info["total_cost_usd"] <= config["llm"]["max_budget_usd"]
    assert evaluate(rows, {result["user_id"]: result["ranked_ids"] for result in results})["users"] == 2
    # Stored inflight and completed records reuse the SAME call ID; settlement
    # replaces that reservation after re-lookup instead of being counted twice.
    logs = read_jsonl(tmp_path / "run" / "logs.jsonl")
    call_rows = [log for log in logs if log.get("call_id")]
    assert len(call_rows) == 2 and call_rows[0]["call_id"] == call_rows[1]["call_id"]
    resumed, resumed_info = asyncio.run(rerank_users(rows, experiment, config,
                                                   tmp_path / "run", request=request))
    assert len(calls) == 1  # completed first user is not re-billed; second cannot fit
    assert resumed_info["total_cost_usd"] == info["total_cost_usd"]
    assert resumed[0]["ranked_ids"] == results[0]["ranked_ids"]


def test_local_token_budget_reservation_and_skipping(tmp_path):
    config = local_config(tmp_path)
    experiment = config["experiments"]["mini20_0shot"]
    rows = [local_query("u1"), local_query("u2")]
    messages, _ = build_messages(rows[0], experiment, config)
    input_bound = sum(len(message["content"].encode("utf-8")) for message in messages)
    input_bound += config["llm"]["prompt_overhead_tokens"]
    # Allow exactly one reservation to pass
    config["llm"]["max_budget_tokens"] = input_bound + config["llm"]["max_completion_tokens"]
    config["llm"]["max_budget_usd"] = 1000.0
    calls = []
    async def request(messages):
        calls.append(messages)
        return '{"ranked_ids": ["i3"]}', 20, 10
    results, info = asyncio.run(rerank_users(rows, experiment, config, tmp_path / "run", request=request))
    assert len(calls) == 1
    assert results[0]["status"] == "completed"
    assert results[1]["status"] == "budget_skipped"
    assert results[1]["error"] == "max_budget_tokens reached before dispatch"
    assert info["total_tokens"] == 30
    assert info["budget_exhausted"]


def test_local_index_ranking_and_history_compression(tmp_path):
    config = local_config(tmp_path)
    experiment = copy.deepcopy(config["experiments"]["mini20_0shot"])
    experiment.update({"use_index_ranking": True, "max_history_items": 2})
    row = local_query("u1")
    row["history"] = [{"parent_asin": f"h{i}", "title": f"hist {i}"} for i in range(10)]
    messages, ids = build_messages(row, experiment, config)
    payload = json.loads(messages[-1]["content"])
    assert len(payload["history"]) == 2
    assert payload["candidates"][0]["index"] == 1
    raw_response = '{"ranked_indices": [3, 1, 2, 4, 5, 6, 7, 8, 9, 10]}'
    ranking, fallback = parse_and_fallback_ranking(raw_response, ids)
    assert ranking[:3] == [ids[2], ids[0], ids[1]]
    assert not fallback
