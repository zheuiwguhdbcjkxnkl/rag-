# v2 Semantic Merge RAGAS 评估报告

- 版本：v2 semantic merge
- 正式阈值：`0.85`
- 测试集：`data/test_dataset.jsonl`，50 题
- 向量库：`data/chroma_db_v2_semantic_merge/`，480 个向量
- 生成模型：配置中的 `deepseek-chat`

## 一、指标结果

| 指标 | 得分 |
|---|---:|
| average_score | 0.6286 |
| context_recall | 0.3929 |
| faithfulness | 0.8951 |
| answer_relevancy | 0.6699 |
| context_precision | 0.5565 |

## 二、Badcase 统计

- Badcase 数量：30 / 50
- Badcase 比例：60.00%

### 错误类型统计

| 错误类型 | 数量 |
|---|---:|
| retrieval_precision_low | 14 |
| retrieval_recall_low | 24 |
| answer_not_relevant | 7 |
| no_answer | 1 |
| hallucination_or_unfaithful | 1 |

## 三、检索层预检查

- v2 文档命中率：98.00%
- v2 关键词命中均值：31.50%
- retrieval-only 明显改善：7 个样本；明显退化：8 个样本；基本持平：35 个样本。

## 四、结论

v2 在 RAGAS 总分、answer_relevancy、context_precision 和 faithfulness 上均高于 v1，context_recall 小幅提升。
但 badcase 数量从 v1 的 28 增至 v2 的 30，说明分块融合提高了平均质量，但仍存在部分样本低于 badcase 阈值。
