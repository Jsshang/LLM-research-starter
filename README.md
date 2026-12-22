# SASRec 上的 LLM 重排：成本—质量权衡

面向科研新手的公开数据实验仓库。目标不是保证 LLM 胜出，而是回答：在可信的 SASRec 候选上，LLM 的质量收益是否值得额外费用？

**唯一真实数据源：** Hugging Face [`McAuley-Lab/Amazon-Reviews-2023`](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)，默认 `All_Beauty`。仅使用公开数据，不接入其他私有数据源。合成数据仅用于测试，不是研究结果。所有实验参数在 `experiments.yaml`，随机种子固定为 **42**。

## 1. 环境安装

推荐 Python 3.10–3.12，首次安装需要联网。环境只建在项目目录：

```bash
cd /path/to/LLM-research  # 换机器时改为实际仓库路径
make setup
source .venv/bin/activate
python -c "import torch; print(torch.__version__)"
```

`make setup` 安装锁定版本的依赖，并运行 pytest。当前这台 Mac 的 Python 默认 CA 路径不正确；若遇到证书校验失败，使用已有系统证书（不关闭 TLS 校验）：

```bash
make setup PIP_CERT=/etc/ssl/cert.pem
```

依赖已经安装时，不必重复 setup。后面的 `make` 命令会自行使用 `.venv/bin/python`，即使没有激活环境也能运行。直接运行 `python src/...` 前必须激活 `.venv`。

## 2. 三步冒烟：无下载、无 API Key、零实际费用

```bash
# 第一步：检查算法和协议的单元测试
make test

# 第二步：跑合成数据 -> 切分 -> 训练 -> Top-50 -> Mock -> 评测 -> 绘图
make smoke

# 第三步：查看结果；macOS 上打开曲线图
cat outputs/smoke/smoke_report.json
open outputs/smoke/cost_quality_pareto.png
```

预期看到 `SMOKE PASSED` 和五个阶段提示。脚本把导入、数据处理、训练、重排、评测及绘图计入计时，并检查总耗时小于 10 秒；具体机器上的实测耗时写入 `smoke_report.json`。若超时，保留输出并沟通，不删除计时断言来伪造通过。

冒烟的模型、候选和日志写到 `outputs/smoke/`，不会覆盖真实实验的模型或候选。图同时复制到要求的 `outputs/cost_quality_pareto.png`；其标题明确标注 MOCK，真实实验绘图会重新生成主图。

Mock 只验证工程链路，使用可重复的启发式响应和模拟 token 用量。**Mock 曲线不代表真实 LLM 的效果或实际账单。** 重复运行相同实验会从日志续跑，不重复调用完成的用户。

## 3. 真实实验：先基线，再小规模 API

### A. 数据与 SASRec（不调用 LLM）

```bash
source .venv/bin/activate
python src/data_prep.py
python src/train_sasrec.py
python src/run_experiment.py --exp sasrec
python src/run_experiment.py --exp heuristic
```

真实数据下载可能较大，完整训练也不受 10 秒限制。先检查数据过滤后是否足够：`data_prep.py` 会打印用户数、物品数和评测用户数。`eval_subset_users: 2000` 是固定种子抽样上限，不保证 5-core 后存在 2000 个用户；设为 `null` 使用全部用户，设为 `0` 使用空评测集。

下载固定 HF revision 中的公开 review JSONL 与 metadata Parquet，分别对应 `raw_review_All_Beauty` 和 `raw_meta_All_Beauty`。使用 `datasets` 的通用 JSON/Parquet reader，不执行远程 dataset 脚本。第一次完整下载和 API 模型可用性需要在运行时检查；本仓库的合成测试不验证远程服务。

### B. 先 Mock 调通真实候选

```bash
python src/run_experiment.py --exp mini20_0shot --mock
```

这一条使用真实候选，但不发 API 请求。真实调用与 Mock 的日志分别位于 `outputs/real/` 和 `outputs/mock/`。

### C. 付费 API（由你明确决定何时运行）

先在 `experiments.yaml` 把 `eval_subset_users` 调为小批用户，重新做数据准备、训练和两个基线，估算实际 token 消耗。之后按预算决定是否扩大到 2000 用户；不同用户集合不要混在同一份对照表。

核对模型 snapshot 是否仍可用及当前报价，把价格同步到 YAML。密钥只放环境变量，绝不写入文件、日志或提交：

```bash
export OPENAI_API_KEY='替换为自己的公开API密钥'
python src/run_experiment.py --exp mini20_0shot
# 以下组合在预算允许时再逐项运行，不要直接把所有组合全跑一遍。
python src/run_experiment.py --exp mini50_0shot
python src/run_experiment.py --exp mini50_review_0shot
python src/run_experiment.py --exp mini50_2shot
python src/run_experiment.py --exp mini50_review_2shot
python src/plot_pareto.py
```

`--exp full50_review_2shot` 可作为较贵的参考配置，未必能在 5 美元内覆盖全部用户，不是首次试跑必须执行的步骤。

## 4. 锁死的实验协议

- 先保留每个 user–item 的最早交互；同一用户相同时间戳只保留稳定排序后的第一条，避免模糊的先后关系。随后迭代执行 5-core，直到用户和物品均满足条件。
- 每个用户按时间戳严格排序：最后一条 test，倒数第二条 val，其余 train。这是 **per-user leave-one-out**，不是全局时间窗口在线回测。
- SASRec 只用 train 的序列和 next-item 标签训练；按验证集 NDCG 选模型，不用测试指标调参。
- 验证查询只看 train 历史；测试查询看 train + val 的物品身份。全量物品打分，分别屏蔽这些已见物品，没有随机采样负例评测。训练负采样不查询 val/test 标签。
- 物品标题来自公开元数据。`public_average_rating` 仅保留来源信息，它可能包含未来或留出评论，**不能用于重排**。实际 ranker 的 `average_rating` 和评论片段仅来自 train。val/test 评论正文和评分不进入提示词。
- 每个方法必须评测同一批用户，包括目标未进入候选的用户。候选覆盖不足时，LLM 不能凭空找回商品。
- `src/eval.py` 固定 NDCG@10、Recall@10 和历史长度切片 `1-5`、`6-15`、`16+`。**严禁修改 `eval.py` 来获得更好结果。**
- 某实验预算不足时，未调用用户保留 SASRec 顺序，不从分母删除。此时结果是“LLM + 预算兜底”的混合策略，需报告覆盖率，不冒充全量 LLM 结果。

## 5. 成本与断点续跑

每个实验目录都有 `logs.jsonl` 和 `summary.json`。日志包含用户、输入/输出 token、延迟、费用、兜底标记、排名、原始响应、调用次数与提示词。YAML 快照保存在汇总文件中。

- 并发任务共享预算；发请求前按输入 UTF-8 字节上界、消息开销和最大输出 token 预留费用。UTF-8 上界是费用保险丝的保守估计，不是精确 tokenizer。
- 预留记录在发请求之前持久化，结算记录替代同一调用的预留金额。进程中断后，未知账单的调用仍按最坏情况占用预算。
- 计入重试和已有日志的费用，不能靠重新启动绕过 `max_budget_usd: 5.0`。这个上限属于一个实验目录，不是整个项目的累计预算。
- 网络异常可能已经计费，按预留金额保守计入并标记 `cost_is_estimate`。供应商账单是最终依据；不要直接把两条预留/结算日志的 `cost_usd` 相加，使用 summary 的结算账本。
- 相同配置和候选跳过完成用户；预算跳过用户在增加上限后可以续跑。更换实验条件时建议另取 YAML 实验名保留旧结果，不要同时开两个进程写同一个实验目录。
- JSON 缺失、重复、非法 ID 或残缺响应会按原 SASRec 顺序补到 Top-10（候选不足十个则保留所有有效候选）。分别统计解析兜底、API 失败和预算跳过，不混为一个原因。

## 6. 结果记录与技术报告

下面是填空模板；不要用 Mock 数据填写真实结论。

| 实验 | 用户数 | NDCG@10 | Recall@10 | 美元/千查询 | 解析兜底率 | 预算跳过 |
|---|---:|---:|---:|---:|---:|---:|
| SASRec | 待填 | 待填 | 待填 | 0 | — | 0 |
| 启发式 | 待填 | 待填 | 待填 | 0 | — | 0 |
| 便宜 LLM | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |

每次运行打印一行可粘贴到这个表格中的汇总。完整切片在 `summary.json` 的 `slices` 中。

报告建议依次回答：
1. 数据过滤后还剩多少用户、物品和交互？训练、验证、测试是否严格分开？
2. SASRec 基线是否可信？Top-20/Top-50 的目标覆盖率是多少？
3. 相比免费启发式，LLM 的增益是否值得真实费用？
4. 固定候选集合时，评论文本、few-shot 和历史信息的额外 token 是否有用？
5. 哪些历史长度切片受益或受损？预算兜底与解析错误对结论有什么影响？
6. 局限：单类目、固定 seed、API 非完全确定性、报价变化、全局时间回测未覆盖。

API 请求提供 seed=42 和 temperature=0，但远程服务仍不保证逐字确定性；保留 snapshot、原始响应和实际用量才能复核。

## 7. 协作规则

- **遇到同一个报错超过 15 分钟，立刻沟通**：发命令、完整 traceback、配置、已尝试的操作；不要长时间盲目修改。
- **严禁修改 `eval.py`**。发现疑似评测问题，先沟通，不能独自更换口径。
- 不以删除失败用户、丢弃失败调用或忽略重试费用“优化”结果。
- 不把 API key 写到仓库或贴到聊天里；数据只用指定公开来源。
- 未做真实调用、未跑过测试的内容必须标记未验证；负结果也是有效研究成果。
