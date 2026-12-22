"""Public Amazon review preparation and deterministic synthetic smoke fixture."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.common import load_config, project_path, write_json


def iterative_k_core(reviews, k=5):
    """Repeatedly remove users/items below k, measured on unique interactions."""
    frame = reviews.copy()
    while not frame.empty:
        before = len(frame)
        user_counts = frame.groupby("user_id")["parent_asin"].nunique()
        frame = frame[frame.user_id.isin(user_counts[user_counts >= k].index)]
        item_counts = frame.groupby("parent_asin")["user_id"].nunique()
        frame = frame[frame.parent_asin.isin(item_counts[item_counts >= k].index)]
        if len(frame) == before:
            break
    return frame.reset_index(drop=True)


def leave_one_out(reviews):
    """One row per user, strict train < val < test; ties handled before k-core."""
    users = []
    for user_id, group in reviews.groupby("user_id", sort=True):
        group = group.sort_values(["timestamp", "parent_asin"], kind="stable")
        group = group.drop_duplicates("timestamp", keep="first")
        if len(group) < 3:
            continue
        rows = group.to_dict("records")
        users.append({"user_id": str(user_id), "train": rows[:-2],
                      "val": rows[-2], "test": rows[-1]})
    return users


def synthetic_data(config):
    knobs = config["data"]["synthetic"]
    n_users, n_items, length = (knobs["users"], knobs["items"], knobs["interactions_per_user"])
    rng = np.random.default_rng(config["seed"])
    reviews = []
    # Balanced cyclic windows: every item has >= k users in the default fixture.
    for user in range(n_users):
        start = (user * n_items // n_users) % n_items
        for position in range(length):
            item = (start + position) % n_items
            reviews.append({"user_id": f"u{user:04d}", "parent_asin": f"I{item:04d}",
                            "timestamp": 1000 + position * 100 + user,
                            "rating": int(rng.integers(1, 6)),
                            "text": f"Synthetic review for item {item}."})
    meta = [{"parent_asin": f"I{item:04d}", "title": f"Synthetic beauty item {item}",
             "average_rating": 4.0} for item in range(n_items)]
    return pd.DataFrame(reviews), meta


def load_public_data(config):
    """Read files INSIDE the named HF dataset, without executing dataset scripts."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    data = config["data"]
    # Files belong to raw_review_All_Beauty and raw_meta_All_Beauty respectively.
    kwargs = {"repo_id": data["dataset_id"], "repo_type": "dataset",
              "revision": data["revision"], "cache_dir": str(project_path(".cache/hf"))}
    review_path = hf_hub_download(filename=data["review_file"], **kwargs)
    meta_path = hf_hub_download(filename=data["meta_file"], **kwargs)
    reviews = load_dataset("json", data_files=review_path, split="train")
    meta = load_dataset("parquet", data_files=meta_path, split="train")
    columns = ["user_id", "parent_asin", "timestamp", "rating", "text"]
    return pd.DataFrame([{key: row.get(key) for key in columns} for row in reviews]), list(meta)


def prepare(config, synthetic=False):
    reviews, metadata = synthetic_data(config) if synthetic else load_public_data(config)
    reviews = reviews.dropna(subset=["user_id", "parent_asin", "timestamp"]).copy()
    reviews["user_id"] = reviews.user_id.astype(str)
    reviews["parent_asin"] = reviews.parent_asin.astype(str)
    reviews["timestamp"] = pd.to_numeric(reviews.timestamp)
    reviews = reviews.sort_values(["user_id", "timestamp", "parent_asin"], kind="stable")
    # One earliest review per user-item. One event per user timestamp avoids
    # ambiguous val/test time ties. This is applied BEFORE iterative filtering.
    reviews = reviews.drop_duplicates(["user_id", "parent_asin"], keep="first")
    reviews = reviews.drop_duplicates(["user_id", "timestamp"], keep="first")
    reviews = iterative_k_core(reviews, config["data"]["k_core"])
    users = leave_one_out(reviews)
    train_rows = [row for user in users for row in user["train"]]
    training = pd.DataFrame(train_rows, columns=reviews.columns)
    catalog = sorted(reviews.parent_asin.unique().tolist())
    meta_by_id = {str(row["parent_asin"]): row for row in metadata if row.get("parent_asin")}
    items = {}
    limit = config["data"]["review_max_chars"]
    for asin in catalog:
        source = meta_by_id.get(asin, {})
        group = training[training.parent_asin == asin].sort_values("timestamp", kind="stable")
        ratings = pd.to_numeric(group.rating, errors="coerce").dropna()
        snippets = [text for text in group.text.tolist() if isinstance(text, str) and text.strip()]
        items[asin] = {
            "parent_asin": asin, "title": source.get("title") or asin,
            "average_rating": float(ratings.mean()) if len(ratings) else config["data"]["neutral_rating"],
            "review": snippets[-1][:limit] if snippets else "",
            # Provenance only: this aggregate includes future/held-out reviews.
            # It MUST NOT be passed to a ranker or used as the heuristic feature.
            "public_average_rating": source.get("average_rating"),
            "feature_source": "train_only",
        }
    user_ids = sorted(user["user_id"] for user in users)
    subset = config["data"].get("eval_subset_users")
    if subset is not None:
        rng = np.random.default_rng(config["seed"])
        user_ids = sorted(rng.choice(user_ids, min(int(subset), len(user_ids)), replace=False).tolist())
    result = {"seed": config["seed"], "synthetic": synthetic, "users": users,
              "eval_user_ids": user_ids, "items": items, "dataset": config["data"],
              "protocol": "per-user chronological leave-one-out; train-only features"}
    write_json(project_path(config["paths"]["prepared"]), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    result = prepare(load_config(args.config), args.synthetic)
    print(json.dumps({"users": len(result["users"]), "items": len(result["items"]),
                      "eval_users": len(result["eval_user_ids"]), "synthetic": result["synthetic"]}))


if __name__ == "__main__":
    main()
