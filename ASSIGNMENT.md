# MetaU Research Internship Project: LLM Re-Ranking on Sequential Recommendation Candidates

**Mentor:** Allen Zhang  
**Target Platform:** Single-node Managed Mac Laptop (Local `.venv`, zero Devserver/GPU cluster access required)  
**Primary Dataset:** Public Hugging Face `McAuley-Lab/Amazon-Reviews-2023` (`All_Beauty`, revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e`)  

---

## 1. Project Overview & Research Objective

Sequential recommendation models (like SASRec) excel at capturing chronological transition dynamics across large item catalogs, but rely heavily on dense user interaction histories. Large Language Models (LLMs) possess rich world knowledge and semantic reasoning, but incur substantial computational, latency, and token overheads.

Your goal in this internship is to answer an essential practical and scientific question:
> **"On top of credible sequential retrieval candidates (SASRec), does the quality gain of LLM re-ranking justify the token expenditure and latency? Where does LLM re-ranking actually pay off, and where does it fail?"**

This project is structured around reproducible engineering, rigorous scientific isolation (anti-leakage), deep error diagnosis, and Pareto efficiency analysis.

---

## 2. Environment & Constraints

1. **Self-Contained Local Execution:**  
   You do not need and should not access remote GPU clusters or Devservers. All baseline training, data preparation, and local small-model re-ranking must run smoothly on your local Mac laptop within `.venv`.
2. **Deterministic & Reproducible:**  
   All random seeds are strictly pinned to `42`.
3. **Budget Guardrails:**  
   Every LLM experiment is bounded by a strict token budget (`max_budget_tokens: 500,000`). If a strategy exhausts the budget, unserved users must gracefully fall back to the SASRec baseline order—never shrink the evaluation cohort.
4. **Safety & Zero Leakage:**  
   Never upload confidential internal data. The public Amazon review dataset is the sole source of interaction data.

---

## 3. Project Milestones & Deliverables

### Milestone 1: Environment Setup, Leakage-Free Pipeline & Sequential Baseline
- **Task 1.1 — Quickstart Verification:**  
  Set up the local environment and verify all tests pass:
  ```bash
  make setup PIP_CERT=/etc/ssl/cert.pem
  make test
  make smoke
  ```
  Verify that all 32 unit tests pass and that the isolated smoke test completes in <10 seconds.
- **Task 1.2 — Public Data Ingestion & 5-Core Filtering:**  
  Run `python src/data_prep.py` to fetch the pinned Hugging Face dataset. Perform iterative 5-core filtering until convergence.
- **Task 1.3 — Chronological Leave-One-Out Split:**  
  Implement strict temporal splitting: for each user, the final item is test, the second-to-last is validation, and prior items are training.
  - *Strict Rule:* Features (`average_rating`, reviews) must be aggregated **only** from training interactions. Validation and test items must never leak into item representation.
- **Task 1.4 — Train SASRec & Analyze Candidate Coverage:**  
  Train the causal SASRec model (`python src/train_sasrec.py`), selecting the checkpoint that maximizes validation NDCG@10. Score the full catalog for all evaluation users, masking seen items, and export Top-50 candidates to `outputs/sasrec_top50.jsonl`.
  - **Deliverable:** Calculate and document the **Target Coverage Ceiling** for Top-20 and Top-50. *(Question: What is the theoretical maximum Recall@10 any downstream re-ranker can achieve?)*
  evaluated users: 253
  Top-20 target coverage: 16/253 = 6.32%
  Top-50 target coverage: 40/253 = 15.81%
  
- **Task 1.5 — Baselines Evaluation:**  
  Run `python src/run_experiment.py --exp sasrec` and `--exp heuristic`. Record baseline NDCG@10, Recall@10, and history-length slice metrics (`1–5`, `6–15`, `16+`).
LLM-research-starter % python src/run_experiment.py --exp sasrec
| sasrec (real) | 253 | 0.009104 | 0.027668 | 0 tok/q | 0.00% | 0 |
LLM-research-starter % python src/run_experiment.py --exp heuristic
| heuristic (real) | 253 | 0.008133 | 0.023715 | 0 tok/q | 0.00% | 0 |
python src/run_experiment.py --exp qwen25_15b_0shot
| qwen25_15b_0shot (real) | 253 | 0.010206 | 0.027668 | 2157 tok/q | 92.49% | 0 |
python src/run_experiment.py --exp llama32_1b_0shot
| llama32_1b_0shot (real) | 253 | 0.013161 | 0.035573 | 2046 tok/q | 98.81% | 0 |
python src/run_experiment.py --exp llama32_1b_index_0shot
| llama32_1b_index_0shot (real) | 253 | 0.009104 | 0.027668 | 1886 tok/q | 3.16% | 0 |
python src/run_experiment.py --exp llama32_1b_compact_0shot
| llama32_1b_compact_0shot (real) | 253 | 0.009104 | 0.027668 | 1645 tok/q | 0.00% | 0 |
python src/run_experiment.py --exp mini20_0shot
| mini20_0shot (real) | 253 | 0.009067 | 0.019763 | 2715 tok/q | 17.39% | 0 |
python src/run_experiment.py --exp mini50_0shot
| mini50_0shot (real) | 253 | 0.013171 | 0.027668 | 3840 tok/q | 31.23% | 0 |
python src/run_experiment.py --exp mini50_review_0shot
| mini50_review_0shot (real) | 253 | 0.006234 | 0.015810 | 6442 tok/q | 49.41% | 0 |
python src/run_experiment.py --exp mini50_2shot
| mini50_2shot (real) | 253 | 0.011547 | 0.031621 | 4149 tok/q | 82.21% | 0 |
python src/run_experiment.py --exp mini50_review_2shot
| mini50_review_2shot (real) | 253 | 0.009528 | 0.023715 | 6693 tok/q | 73.12% | 0 |
python src/run_experiment.py --exp full50_review_2shot
| full50_review_2shot (real) | 253 | 0.011053 | 0.027668 | 6468 tok/q | 29.80% | 0 |
---

### Milestone 2: Zero-Shot Small LLM Re-Ranking & Reality Check
- **Task 2.1 — First Local Model Evaluation:**  
  Run an off-the-shelf lightweight instruction-tuned model (e.g., `Llama-3.2-1B-Instruct` or `Qwen2.5-1.5B-Instruct`) locally in 0-shot mode on the Top-20 candidates.
- **Task 2.2 — Log Audit & Failure Mode Diagnosis:**  
  Inspect `outputs/real/<exp_name>/logs.jsonl`. Analyze:
  - Did the model improve over SASRec, or did it degrade ranking quality?
  - What was the parse fallback rate? Did the model hallucinate item IDs outside the candidate list?
  - Did the model suffer from infinite generation loops or unclosed JSON brackets under long contexts (~2,000 tokens)?
- **Task 2.3 — Cross-Architecture Comparison:**  
  Compare two distinct small architectures of comparable parameter size (e.g., Llama-3.2-1B vs. Qwen2.5-1.5B).
  - *Research Insight:* Does parameter count alone determine re-ranking success, or does strict constraint alignment dictate performance?

---

### Milestone 3: Prompt Engineering, Format Remediation & Context Compression
- **Task 3.1 — Candidate Index-Based Prompting:**  
  Reformulate the re-ranking prompt: instead of forcing small language models to memorize and output 10-character non-semantic ASIN strings (e.g., `B08MRRNL18`), label candidates `[1]..[20]` and instruct the model to return integer indices `{"ranked_indices": [1, 5, 2, ...]}`.
  - Evaluate how this impacts the parse fallback rate and ranking degradation.
- **Task 3.2 — Context Truncation & Efficiency Optimization:**  
  Experiment with `max_history_items: 5` to compress the input prompt from ~2,000 tokens down to ~1,500 tokens.
  - Evaluate latency reduction and whether focused attention improves recommendation quality on sparse vs. dense users.
- **Task 3.3 — Slice-Level Breakdown:**  
  Segment the results into user history lengths:
  - Short history (1–5 interactions)
  - Medium history (6–15 interactions)
  - Long history (16+ interactions)
  - *Key Analysis:* Where does semantic matching provide the highest ROI?

---

### Milestone 4: Frontier Model Skyline & Pareto Frontier Analysis
- **Task 4.1 — Connect to Frontier Model API:**  
  Configure and run an evaluation against a commercial/frontier model (e.g., `gpt-4o-mini` via OpenAI API) as your performance skyline reference.
- **Task 4.2 — Cost-Quality Pareto Frontier:**  
  Execute `python src/plot_pareto.py --mode real` to generate `outputs/cost_quality_pareto.png`. Plot NDCG@10 against Token Expenditure / USD per 1,000 queries.
- **Task 4.3 — Final Technical Report (`REPORT.md`):**  
  Compile your findings into a rigorous technical report addressing:
  1. Final evaluation matrix comparing SASRec, heuristics, small models, and frontier models;
  2. The candidate retrieval coverage ceiling;
  3. Regime analysis: cold-start vs. dense user performance;
  4. Practical deployment recommendations (e.g., cascade/selective serving).

---

## 4. Evaluation Rubric for Intern Assessment

| Assessment Dimension | Unsatisfactory | Meets Expectations | Exceptional |
| :--- | :--- | :--- | :--- |
| **Engineering Rigor & Hygiene** | Modifies `eval.py` to artificially inflate numbers; missing tests; pipeline fails to run on Mac without manual patching. | Clean setup via `Makefile`; all unit tests pass; adheres strictly to the locked evaluation harness. | Adds defensive unit tests; handles edge-case JSON repairs robustly; maintains clean atomicity in ledgers. |
| **Scientific Integrity (Anti-Leakage)** | Uses public aggregate ratings or future reviews in prompts; drops parse-failed users from denominator. | Strict chronological leave-one-out; zero future feature leakage; evaluates all 253 users with conservative fallbacks. | Identifies candidate coverage ceiling (6.32%); rigorously computes slice attribution; highlights negative results honestly. |
| **Debugging & Root Cause Analysis** | Dismisses small model failure as "LLMs don't work for RecSys" without inspecting raw logs. | Analyzes `logs.jsonl`; identifies string ID hallucination vs. syntax failure modes. | Formulates and validates index-based prompting hypothesis; decouples model alignment from parameter scaling. |
| **System & Business Awareness** | Recommends calling frontier LLMs on 100% of production traffic regardless of cost. | Evaluates token cost and latency alongside NDCG; identifies Pareto dominated vs. non-dominated points. | Proposes a selective cascade serving framework (LLM re-ranking targeted specifically at cold-start users). |

---

## 5. Starter Commands Cheat Sheet

```bash
# 1. Environment and smoke testing
make setup PIP_CERT=/etc/ssl/cert.pem
make test
make smoke

# 2. Data prep and SASRec training
python src/data_prep.py
python src/train_sasrec.py

# 3. Running experiments
python src/run_experiment.py --exp sasrec
python src/run_experiment.py --exp heuristic
python src/run_experiment.py --exp qwen25_15b_compact_0shot

# 4. Generate Pareto curve
python src/plot_pareto.py --mode real
```
