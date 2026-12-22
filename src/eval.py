# ============================================================================
# LOCKED EVALUATION CONTRACT — 严禁修改评估口径 / DO NOT MODIFY THIS MODULE.
# All methods: full-catalog SASRec candidates, one held-out target, same users,
# K=10, no sampled negatives, no dropping missed targets or budget-skipped users.
# ============================================================================
"""Single-source metrics shared by every experiment."""
from __future__ import annotations

import math

K = 10


def ndcg_at_10(ranked_ids, target_id):
    """One relevant item: IDCG=1; rank one contributes exactly 1."""
    for index, item in enumerate(list(ranked_ids)[:K]):
        if item == target_id:
            return 1.0 / math.log2(index + 2)
    return 0.0


def recall_at_10(ranked_ids, target_id):
    return float(target_id in list(ranked_ids)[:K])


def history_slice(length):
    if length <= 5:
        return "1-5"
    if length <= 15:
        return "6-15"
    return "16+"


def evaluate(users, rankings):
    """Quantifies over ALL supplied users, including cold/missing-target queries."""
    buckets = {name: [] for name in ("1-5", "6-15", "16+")}
    ndcgs, recalls = [], []
    for user in users:
        ranking = rankings.get(str(user["user_id"]), [])
        score = ndcg_at_10(ranking, user["target_id"])
        ndcgs.append(score)
        recalls.append(recall_at_10(ranking, user["target_id"]))
        buckets[history_slice(len(user.get("history_ids") or []))].append(score)
    mean = lambda values: sum(values) / len(values) if values else 0.0
    return {
        "users": len(users),
        "ndcg_at_10": mean(ndcgs),
        "recall_at_10": mean(recalls),
        "slices": {name: {"users": len(values), "ndcg_at_10": mean(values)}
                   for name, values in buckets.items()},
    }
