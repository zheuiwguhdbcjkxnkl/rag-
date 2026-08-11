# 今日工作报告：v3 检索优化版本

**日期：** 2026-08-06  
**项目目录：** `D:/UserData/Documents/zg6/4项目/3 全流程RAG/RAG_end/v1_baseline`  
**当前版本：** v3 retrieval optimized  
**明日任务主题：** 基于 v3 结果继续做参数消融、badcase 复盘和下一版优化设计

---

## 一、今日目标

今天的主要目标是完成第 3 版 RAG 优化，即 **检索优化版本**。

这版的前提约束是：

1. 不重新分块；
2. 不替换用户已配置的 embedding 模型；
3. 不替换生成模型；
4. 继续沿用 v2 semantic merge chunks；
5. 只优化检索链路；
6. 每一阶段都要单独对比，避免多个变量混在一起无法归因。

最终目标是判断：

> 在 v2 分块已经提升的基础上，继续优化检索链路，是否能进一步提升完整 RAGAS 效果。

---

## 二、v3 最终采用的检索方案

今日确定并实现的 v3 正式候选链路为：

```text
用户问题
  ↓
BGE 语义检索
  +
BM25 关键词检索
  ↓
RRF 融合排序
  ↓
bge-reranker-v2-m3 精排
  ↓
MMR 去冗余
  ↓
sibling context expansion 上下文扩展
  ↓
DeepSeek 生成答案
  ↓
RAGAS 评估
```

简写为：

```text
BGE + BM25 + RRF + bge-reranker-v2-m3 + MMR + sibling context expansion
```

这是当前 v3 的正式推荐方案。

---

## 三、重要配置

v3 配置文件：

```text
configs/v3_retrieval_optimized_config.yaml
```

核心配置如下：

```yaml
paths:
  processed_chunks: "data/processed/chunks_v2_semantic_merge"
  chroma_db: "data/chroma_db_v2_semantic_merge"
  test_dataset: "data/test_dataset.jsonl"
  outputs: "outputs_v3_retrieval_optimized"
  reports: "reports/v3_retrieval_optimized"

embedding:
  model_name: "D:/UserData/Documents/zg5/5 模型/bge-large-zh-v1.5"
  device: "cpu"
  batch_size: 32

vectorstore:
  collection_name: "financial_rag_v2_semantic_merge"

retrieval:
  baseline_top_k: 3
  final_top_k: 3
  semantic_candidate_k: 20
  bm25_candidate_k: 20
  rrf_candidate_k: 20
  rrf_k: 60
  mmr_lambda: 0.70

reranker:
  enabled: true
  model_name: "D:/UserData/Documents/zg5/5 模型/bge-reranker-v2-m3"
  device: "cpu"
  batch_size: 4
  input_top_k: 10

context_expansion:
  sibling_window: 1
  max_context_chars: 2200

generation:
  model: "deepseek-chat"
  temperature: 0.1
  max_tokens: 2000
```

说明：

- embedding 继续使用本地 `BGE-large-zh-v1.5`；
- reranker 使用用户提供的本地模型 `bge-reranker-v2-m3`；
- generation 继续使用 DeepSeek `deepseek-chat`；
- vectorstore 继续使用 v2 的 Chroma；
- v3 不生成新的 chunk，也不重建新的 Chroma。

---

## 四、今日新增和修改的主要文件

### 1. v3 配置文件

```text
configs/v3_retrieval_optimized_config.yaml
```

作用：

- 保存 v3 检索优化配置；
- 增加 reranker 配置；
- 增加 context expansion 配置；
- 增加 generation 与 evaluation 配置；
- 作为 v3 所有脚本的统一入口配置。

---

### 2. 新增检索模块

```text
src/retrieval/__init__.py
src/retrieval/bm25_retriever.py
src/retrieval/rank_fusion.py
src/retrieval/hybrid_retriever.py
src/retrieval/reranker.py
src/retrieval/mmr.py
src/retrieval/context_expander.py
```

各文件作用：

| 文件 | 作用 |
|---|---|
| `bm25_retriever.py` | 基于 jieba 分词实现 BM25 关键词检索 |
| `rank_fusion.py` | 实现 RRF 融合排序 |
| `hybrid_retriever.py` | 组合 BGE 语义检索和 BM25 关键词检索 |
| `reranker.py` | 加载本地 bge-reranker-v2-m3 做精排 |
| `mmr.py` | 实现 MMR 去冗余 |
| `context_expander.py` | 基于 parent/sibling 关系扩展上下文 |

---

### 3. 新增评估脚本

```text
scripts/09_evaluate_v3_retrieval_stages.py
scripts/10_evaluate_v3_ragas.py
scripts/11_compare_v2_v3_ragas.py
scripts/12_analyze_v3_failure_reasons.py
```

各脚本作用：

| 脚本 | 作用 |
|---|---|
| `09_evaluate_v3_retrieval_stages.py` | 分阶段 retrieval-only 对比 |
| `10_evaluate_v3_ragas.py` | 使用 Stage 6 跑完整 DeepSeek + RAGAS |
| `11_compare_v2_v3_ragas.py` | 生成 v2 与 v3 完整 RAGAS 对比报告 |
| `12_analyze_v3_failure_reasons.py` | 分析 v3 badcase 和失败原因 |

其中 `10_evaluate_v3_ragas.py` 增加了断点保存和重试逻辑：

- 每生成一道题就写入 `v3_stage6_rag_results.jsonl`；
- DeepSeek API 网络抖动时会自动重试；
- 避免长时间评估失败后丢失所有进度。

---

### 4. 今日新增报告

```text
reports/v3_retrieval_optimized/v3_stage_comparison_report.md
reports/v3_retrieval_optimized/ragas_evaluation_report.md
reports/v3_retrieval_optimized/v3_failure_reason_analysis.md
reports/comparison/v2_vs_v3_retrieval_optimized_report.md
V3_RETRIEVAL_OPTIMIZATION_REPORT.md
```

说明：

| 报告 | 说明 |
|---|---|
| `v3_stage_comparison_report.md` | v3 retrieval-only 分阶段对比报告 |
| `ragas_evaluation_report.md` | v3 完整 RAGAS 评估报告 |
| `v3_failure_reason_analysis.md` | v3 badcase 原因分析报告 |
| `v2_vs_v3_retrieval_optimized_report.md` | v2 与 v3 完整效果对比报告 |
| `V3_RETRIEVAL_OPTIMIZATION_REPORT.md` | v3 版本讲解报告，适合汇报和复盘 |

---

## 五、今日遇到的问题和解决方案

### 1. reranker 加载崩溃

用户提供的本地 reranker 模型路径：

```text
D:/UserData/Documents/zg5/5 模型/bge-reranker-v2-m3
```

最初使用 `sentence_transformers.CrossEncoder` 或 `AutoTokenizer.from_pretrained()` 时触发：

```text
Segmentation fault
Exit code 139
```

排查发现：

- 模型本体 `AutoModelForSequenceClassification.from_pretrained()` 可以加载；
- `AutoTokenizer.from_pretrained()` 会崩溃；
- 直接加载 `tokenizer.json` 可以正常工作。

最终解决方式：

```python
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

self.tokenizer = Tokenizer.from_file(str(Path(model_name) / "tokenizer.json"))
self.model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    local_files_only=True,
)
```

对应文件：

```text
src/retrieval/reranker.py
```

---

### 2. reranker CPU 评估过慢

本地 CPU 上跑 reranker 较慢，尤其是 50 个问题 × 20 候选时耗时较长。

解决方式：

- `input_top_k` 从 20 降到 10；
- `batch_size` 调整为 4；
- 在分阶段脚本中增加 `reranker_cache`，Stage 4 的精排结果复用于 Stage 5 和 Stage 6。

当前配置：

```yaml
reranker:
  batch_size: 4
  input_top_k: 10
```

---

### 3. DeepSeek API 连接中断

第一次完整 v3 RAGAS 评估时，RAG 生成阶段因为网络连接问题中断：

```text
openai.APIConnectionError: Connection error.
```

解决方式：

- 修改 `scripts/10_evaluate_v3_ragas.py`；
- 增加逐题 checkpoint；
- 增加失败重试；
- 失败题写入错误结果后继续，避免全流程中断。

最终完整评估成功。

---

### 4. RAGAS 有部分 `null` 分数

RAGAS 评估中部分样本的某些指标返回 `null`。

在原因分析脚本中一开始如果把 `null` 当成 0，会误判退化。

修正方式：

- 逐样本变化统计只统计 v2/v3 都有有效分数的样本；
- badcase 归因时，只有真实数字分数低于阈值才归因为低分；
- `null` 不再被当作 0。

对应脚本：

```text
scripts/12_analyze_v3_failure_reasons.py
```

---

## 六、retrieval-only 阶段对比结果

v3 分阶段 retrieval-only 结果如下：

| 阶段 | 文档命中率 | 多文档覆盖均值 | 关键词命中均值 | 关键词命中中位数 |
|---|---:|---:|---:|---:|
| stage_0_v2_baseline | 100.00% | 89.70% | 30.33% | 16.67% |
| stage_1_semantic_candidate | 100.00% | 90.10% | 31.67% | 20.83% |
| stage_2_bm25 | 90.00% | 80.50% | 41.33% | 45.83% |
| stage_3_hybrid_rrf | 100.00% | 90.90% | 39.83% | 33.33% |
| stage_4_hybrid_reranker | 100.00% | 90.53% | 38.50% | 25.00% |
| stage_5_reranker_mmr | 100.00% | 93.93% | 33.17% | 20.83% |
| stage_6_context_expansion | 100.00% | 93.93% | 41.50% | 37.50% |

### retrieval-only 结论

1. BM25 单独做主检索不适合，因为文档命中下降到 `90.00%`。
2. BM25 适合作为语义检索的补充，因为它提升关键词、数字、指标命中。
3. Hybrid RRF 是 v3 的核心增益点。
4. 单独 reranker 没有直接超过 RRF，说明 reranker 不是独立万能增强。
5. MMR 提升多文档覆盖，但会降低短文本关键词命中。
6. Stage 6 通过 sibling context expansion 把 MMR 的覆盖优势转化成上下文完整性收益。
7. Stage 6 是 retrieval-only 最优阶段，因此进入完整 RAGAS。

---

## 七、完整 v3 RAGAS 结果

v3 使用 Stage 6 跑完整 DeepSeek + RAGAS。

结果如下：

| 指标 | v3 得分 |
|---|---:|
| 平均分 | 0.7268 |
| context_recall | 0.5644 |
| faithfulness | 0.8465 |
| answer_relevancy | 0.7464 |
| context_precision | 0.7500 |
| Badcase 数量 | 19 |
| Badcase 比例 | 38.00% |

v3 达成情况：

- 平均分超过目标 `0.65`；
- faithfulness 超过目标 `0.75`；
- context_recall 尚未达到目标 `0.70`；
- badcase 数量明显下降。

---

## 八、v2 与 v3 对比结果

| 指标 | v2 | v3 | 变化 |
|---|---:|---:|---:|
| 平均分 | 0.6286 | 0.7268 | +0.0982 |
| Badcase 数 | 30 | 19 | -11 |
| context_recall | 0.3929 | 0.5644 | +0.1715 |
| context_precision | 0.5565 | 0.7500 | +0.1935 |
| answer_relevancy | 0.6699 | 0.7464 | +0.0765 |
| faithfulness | 0.8951 | 0.8465 | -0.0486 |

### v2/v3 对比结论

v3 明显优于 v2：

- 平均分提升 `+0.0982`；
- badcase 减少 `11` 个；
- context_recall 明显提升；
- context_precision 明显提升；
- answer_relevancy 提升；
- faithfulness 小幅下降，但仍高于目标线。

说明检索优化收益已经传导到完整 RAGAS 评估。

---

## 九、v3 badcase 分析结果

v3 badcase 原因分析报告：

```text
reports/v3_retrieval_optimized/v3_failure_reason_analysis.md
```

### 1. Badcase 迁移情况

| 类别 | 数量 |
|---|---:|
| v2 中存在、v3 已解决 | 14 |
| v2 和 v3 都存在 | 16 |
| v3 新增 badcase | 3 |

### 2. v3 错误类型

| 错误类型 | 数量 | 说明 |
|---|---:|---|
| retrieval_recall_low | 18 | 标准答案关键事实没有完整覆盖，是当前主因 |
| retrieval_precision_low | 7 | 上下文仍有噪声或排序不理想 |
| hallucination_or_unfaithful | 4 | 生成答案与上下文支撑不完全一致 |
| answer_not_relevant | 3 | 答案没有充分回应问题意图 |

### 3. 主要归因

| 归因 | 样本数 | 处理建议 |
|---|---:|---|
| 召回仍不完整 | 18 | 做 query rewrite 或分问题检索 |
| 上下文噪声偏高 | 7 | 收紧 sibling window 或上下文长度 |
| 生成忠实度不足 | 4 | 加强生成 prompt 约束 |
| 答案相关性不足 | 3 | 对分析型问题增加回答结构约束 |
| 多文档覆盖不足 | 3 | 增加 document-level quota |
| retrieval-only 关键词退化 | 1 | 回看 Stage 6 对应样本 |

---

## 十、当前架构结论

今日最终判断：

> v3 可以作为当前项目的正式检索优化版本。

推荐保留链路：

```text
BGE semantic retrieval
+ BM25 keyword retrieval
+ RRF fusion
+ bge-reranker-v2-m3 rerank
+ MMR diversification
+ sibling context expansion
```

原因：

1. retrieval-only 分阶段对比中，Stage 6 综合效果最好；
2. 完整 RAGAS 中，v3 平均分显著高于 v2；
3. badcase 数量明显下降；
4. context_recall 和 context_precision 同时提升；
5. faithfulness 虽然下降，但仍高于目标线；
6. 当前问题已经从“检索框架是否有效”转为“如何进一步控制复杂问题召回和上下文噪声”。

---

## 十一、明天建议继续做什么

明天建议不要直接大改架构，而是围绕 v3 做 **轻量参数消融 + badcase 精查**。

### 任务 1：做 Stage 6 参数消融

建议优先测试以下组合：

| 参数 | 当前值 | 建议测试值 | 目的 |
|---|---:|---:|---|
| `sibling_window` | 1 | 0 / 1 | 判断上下文扩展是否导致 faithfulness 下降 |
| `max_context_chars` | 2200 | 1600 / 2200 | 找 recall 与噪声之间的平衡 |
| `mmr_lambda` | 0.70 | 0.65 / 0.75 | 平衡相关性和多样性 |

建议先做 retrieval-only，再选择最优组合跑完整 RAGAS。

不要一开始就全部组合跑完整 RAGAS，成本太高。

---

### 任务 2：重点复盘 v3 仍失败的 badcase

重点样本：

```text
test_006
test_009
test_012
test_017
test_025
test_031
test_032
test_033
test_035
test_036
test_037
test_040
test_042
test_045
test_047
test_048
test_049
test_050
```

尤其重点：

```text
test_033
test_048
test_050
```

原因：

- `test_033` 在 retrieval-only 阶段出现关键词退化；
- `test_048` faithfulness 下降明显；
- `test_050` 是五份材料综合分析题，代表多文档综合能力上限。

---

### 任务 3：考虑 document-level quota

当前最终 top-3 对跨文档问题仍偏紧。

明天可考虑设计：

```text
每个 document_name 最多保留 N 条
跨文档问题优先保证多个文档进入最终上下文
```

目标：

- 避免 top-3 被同一个文档占满；
- 改善跨公司、跨报告、多文档对比题；
- 提升 `context_recall`。

---

### 任务 4：考虑 query rewrite / sub-question retrieval

当前 v3 的主要 badcase 仍是 `retrieval_recall_low`。

对于复杂金融问题，可以考虑下一版加入：

```text
原问题 → 拆成多个子问题 → 分别检索 → 合并候选 → RRF/MMR/上下文扩展
```

适用问题：

- 多公司对比；
- 多指标对比；
- 多文档综合；
- “为什么”“如何传导”“分别说明”等分析型问题。

这可能作为 v4 的核心方向。

---

### 任务 5：生成 prompt 约束优化

v3 的 faithfulness 小幅下降，可能与上下文扩展后模型更容易综合相邻信息有关。

明天可以考虑在生成 prompt 中增加：

```text
如果上下文中没有某个指标，请明确说明未检索到，不要用相邻指标替代。
对于多指标问题，请逐项回答；缺失项单独标注。
对于多公司对比问题，请按公司分别回答，不要混合概括。
```

但建议这个作为后续任务，不要和参数消融混在一起，否则不容易归因。

---

## 十二、明天推荐执行顺序

建议明天按这个顺序继续：

1. 先读今日报告和 v3 讲解报告；
2. 查看 `v3_failure_reason_analysis.md`；
3. 人工复核 `test_033`、`test_048`、`test_050`；
4. 做 Stage 6 轻量参数消融；
5. 选择 1 个最优参数组合跑完整 RAGAS；
6. 如果提升有限，再设计 document-level quota；
7. 最后再考虑 query rewrite，作为 v4 方向。

---

## 十三、明天可直接使用的命令

### 1. 重新跑 v3 retrieval-only 分阶段评估

```bash
python scripts/09_evaluate_v3_retrieval_stages.py
```

### 2. 跑 v3 完整 RAGAS

```bash
python scripts/10_evaluate_v3_ragas.py
```

### 3. 生成 v2/v3 对比报告

```bash
python scripts/11_compare_v2_v3_ragas.py
```

### 4. 生成 v3 原因分析报告

```bash
python scripts/12_analyze_v3_failure_reasons.py
```

---

## 十四、今日最终交付物清单

| 类型 | 路径 |
|---|---|
| v3 配置 | `configs/v3_retrieval_optimized_config.yaml` |
| v3 检索模块 | `src/retrieval/` |
| 分阶段评估脚本 | `scripts/09_evaluate_v3_retrieval_stages.py` |
| 完整 RAGAS 脚本 | `scripts/10_evaluate_v3_ragas.py` |
| v2/v3 对比脚本 | `scripts/11_compare_v2_v3_ragas.py` |
| 原因分析脚本 | `scripts/12_analyze_v3_failure_reasons.py` |
| 分阶段对比报告 | `reports/v3_retrieval_optimized/v3_stage_comparison_report.md` |
| v3 RAGAS 报告 | `reports/v3_retrieval_optimized/ragas_evaluation_report.md` |
| v3 原因分析报告 | `reports/v3_retrieval_optimized/v3_failure_reason_analysis.md` |
| v2/v3 对比报告 | `reports/comparison/v2_vs_v3_retrieval_optimized_report.md` |
| v3 讲解报告 | `V3_RETRIEVAL_OPTIMIZATION_REPORT.md` |
| 今日交接报告 | `PROJECT_TODAY_SUMMARY_2026-08-06.md` |

---

## 十五、明日一句话目标

明天的重点不是重新做 v3，而是在 v3 已经有效的基础上，继续回答这个问题：

> 如何在保持 v3 召回提升的同时，进一步降低上下文噪声，提高 context_recall，并控制 faithfulness 不下降？

建议从 **Stage 6 参数消融 + 重点 badcase 人工复核** 开始。
