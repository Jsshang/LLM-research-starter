"""Lightweight causal SASRec in pure PyTorch; full-catalog evaluation."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from src.common import load_config, project_path, seed_everything, write_json, write_jsonl
from src.eval import evaluate


class SASRec(nn.Module):
    def __init__(self, num_items, config):
        super().__init__()
        self.max_len = config["max_seq_len"]
        dim = config["hidden_dim"]
        self.item_embedding = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_len, dim)
        self.dropout = nn.Dropout(config["dropout"])
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=config["num_heads"], dim_feedforward=dim * 4,
                dropout=config["dropout"], batch_first=True, norm_first=True,
            ) for _ in range(config["num_blocks"])
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, sequence):
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        valid = sequence.ne(0)
        padding = ~valid
        # A completely empty sequence should produce zero, not all-masked NaNs.
        padding = padding.clone()
        padding[:, 0] = False
        hidden = self.dropout(self.item_embedding(sequence) + self.position_embedding(positions))
        causal = torch.triu(torch.ones(sequence.shape[1], sequence.shape[1],
                                      dtype=torch.bool, device=sequence.device), diagonal=1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=causal, src_key_padding_mask=padding)
        return self.norm(hidden) * valid.unsqueeze(-1)

    def score(self, sequence):
        hidden = self(sequence)
        last = sequence.ne(0).sum(1).sub(1).clamp_min(0)
        state = hidden[torch.arange(sequence.shape[0], device=sequence.device), last]
        return state @ self.item_embedding.weight[1:].T


def encode_sequence(ids, mapping, max_len):
    encoded = [mapping[item] for item in ids[-max_len:]]
    return encoded + [0] * (max_len - len(encoded))


def full_catalog_rank(model, history_ids, catalog, mapping, device, k):
    """Mask the query's prior interactions ONLY; never peek at its target."""
    if not catalog:
        return []
    sequence = torch.tensor([encode_sequence(history_ids, mapping, model.max_len)], device=device)
    with torch.no_grad():
        scores = model.score(sequence)[0].cpu().numpy()
    seen = set(history_ids)
    # Stable score ties break by the already sorted public item identifier.
    order = np.argsort(-scores, kind="stable")
    return [catalog[index] for index in order if catalog[index] not in seen][:k]


def training_arrays(users, mapping, config, seed):
    rng = np.random.default_rng(seed)
    max_len = config["max_seq_len"]
    inputs, positives, negatives = [], [], []
    all_ids = np.arange(1, len(mapping) + 1)
    for user in users:
        ids = [mapping[row["parent_asin"]] for row in user["train"]]
        allowed = np.array([item for item in all_ids if item not in set(ids)])
        if len(ids) < 2 or not len(allowed):
            continue
        x, positive = ids[:-1][-max_len:], ids[1:][-max_len:]
        negative = rng.choice(allowed, len(x)).tolist()
        inputs.append(x + [0] * (max_len - len(x)))
        positives.append(positive + [0] * (max_len - len(x)))
        negatives.append(negative + [0] * (max_len - len(x)))
    return [torch.tensor(values, dtype=torch.long).reshape(-1, max_len)
            for values in (inputs, positives, negatives)]


def query_rows(users, split):
    queries = []
    for user in users:
        history = [row["parent_asin"] for row in user["train"]]
        if split == "test":
            history.append(user["val"]["parent_asin"])
        queries.append({"user_id": user["user_id"], "history_ids": history,
                        "target_id": user[split]["parent_asin"]})
    return queries


def train_and_export(config, prepared=None):
    seed_everything(config["seed"], config["sasrec"]["num_threads"])
    if prepared is None:
        prepared = json.loads(project_path(config["paths"]["prepared"]).read_text())
    knobs = config["sasrec"]
    device = torch.device(knobs["device"])
    catalog = sorted(prepared["items"])
    mapping = {item: index + 1 for index, item in enumerate(catalog)}
    model = SASRec(len(catalog), knobs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=knobs["learning_rate"],
                                 weight_decay=knobs["weight_decay"])
    inputs, positives, negatives = training_arrays(prepared["users"], mapping, knobs, config["seed"])
    evaluation_users = [user for user in prepared["users"]
                        if user["user_id"] in set(prepared["eval_user_ids"])]
    validation = query_rows(evaluation_users, "val")
    best_state, best_ndcg = copy.deepcopy(model.state_dict()), -1.0
    curve = []
    generator = torch.Generator().manual_seed(config["seed"])
    loss_function = nn.BCEWithLogitsLoss()
    for epoch in range(knobs["epochs"]):
        model.train()
        losses = []
        for batch in torch.randperm(len(inputs), generator=generator).split(knobs["batch_size"]):
            x, pos, neg = (array[batch].to(device) for array in (inputs, positives, negatives))
            hidden = model(x)
            positive_scores = (hidden * model.item_embedding(pos)).sum(-1)
            negative_scores = (hidden * model.item_embedding(neg)).sum(-1)
            valid = pos.ne(0)
            loss = loss_function(positive_scores[valid], torch.ones_like(positive_scores[valid]))
            loss = loss + loss_function(negative_scores[valid], torch.zeros_like(negative_scores[valid]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        rankings = {row["user_id"]: full_catalog_rank(model, row["history_ids"], catalog,
                                                     mapping, device, knobs["top_k"])
                    for row in validation}
        metrics = evaluate(validation, rankings)
        curve.append({"epoch": epoch + 1, "loss": sum(losses) / len(losses) if losses else 0.0,
                      "val": metrics})
        if metrics["ndcg_at_10"] > best_ndcg:
            best_ndcg = metrics["ndcg_at_10"]
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    test = query_rows(evaluation_users, "test")
    records = []
    # Prompts never receive val/test review text, ratings, or the target label.
    for query in test:
        ranking = full_catalog_rank(model, query["history_ids"], catalog, mapping, device, knobs["top_k"])
        records.append({**query, "candidates": [prepared["items"][item] for item in ranking],
                        "history": [{key: prepared["items"][item][key]
                                     for key in ("parent_asin", "title")}
                                    for item in query["history_ids"][-knobs["max_seq_len"]:]]})
    output = project_path(config["paths"]["candidates"])
    write_jsonl(output, records)
    write_json(project_path(config["paths"]["outputs"]) / "sasrec_training.json",
               {"config": config, "curve": curve, "selected_val_ndcg": best_ndcg,
                "protocol": prepared["protocol"], "synthetic": prepared["synthetic"]})
    torch.save({"state_dict": best_state, "mapping": mapping, "config": knobs},
               output.parent / "sasrec.pt")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    records = train_and_export(load_config(args.config))
    print(f"Exported {len(records)} users to sasrec_top50.jsonl")


if __name__ == "__main__":
    main()
