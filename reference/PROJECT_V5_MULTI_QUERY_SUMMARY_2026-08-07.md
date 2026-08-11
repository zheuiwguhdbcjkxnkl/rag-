# V5 多表示 Query 优化总结

**日期**：2026-08-07

## 一、目标

针对 v4 把完整问题压缩为关键词串的问题，v5 同时生成：

- `standalone_query`：完整、自然、保留关系语义的问句；
- `keyword_query`：只用于 BM25 的关键词表达。

结构化改写加入实体、时间、引号术语及“为什么、如何、分别、比较、传导、影响”等关系校验。

## 二、改写质量

- 总样本：50；
- 改写成功：50；
- 语义校验通过：50；
- standalone 实际变化：3；
- keyword 实际变化：50；
- 失败回退：0。

多数测试问题原本已经是完整问句，因此 standalone 保持原句是正确行为，不应为了产生变化而强行改词。

## 三、评估结果

| 版本 | 平均分 | context_recall | faithfulness | answer_relevancy | context_precision | Badcase |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 0.6998 | 0.5800 | 0.8488 | 0.7406 | 0.6300 | 25 |
| v4 关键词化 | 0.7261 | 0.6633 | 0.8330 | 0.7079 | 0.7000 | 22 |
| v5-A 完整问句 | 0.7237 | 0.5850 | 0.8488 | 0.7493 | 0.7117 | 26 |
| v5-B 多路融合 | 0.6958 | 0.5867 | 0.8124 | 0.7225 | 0.6617 | 24 |

四个版本的四项 RAGAS 均为 50/50 有效样本。

## 四、结论

v4 仍是本轮总体最佳：平均分最高、Badcase 最少，且相对 v3 有 43/50 题检索上下文变化，证明关键词化的检索收益真实存在。

v5-A 恢复了完整语义，重点退化样本 `test_005`、`test_010`、`test_021`、`test_045`、`test_046` 均较 v4 改善。但 47/50 条 standalone 与原问题相同，仅 6/50 题检索上下文变化，因此 v5-A 相对 v3 的分数变化还包含重新生成及 RAGAS 波动，不能全部归因于改写。

v5-B 未达到预期。多路候选统一 RRF 后被截断到 reranker top-10，增加了候选竞争；词面重合较高的片段可能挤掉真正包含关系证据的片段，导致 faithfulness、precision 和总体分数下降。因此不采用 v5-B，也不继续盲调融合权重。

## 五、下一步建议

下一版本不再对所有问题强制关键词化或强制多路融合，而采用轻量 Query 路由：

- 直接事实、数字、指标查询：使用 keyword Query；
- 因果、分别、比较、传导、证据、跨文档问题：使用 original 或 standalone Query；
- 不清晰、口语化或未来多轮追问：先生成 standalone Query，再使用对应检索策略。

该方向能保留 v4 的召回收益，同时规避关系型问题的语义丢失。

## 六、核心产物

- 配置：`configs/v5_multi_query_config.yaml`
- 结构化改写器：`src/rag/structured_query_rewriter.py`
- 多表示检索器：`src/rag/v5_retriever.py`
- 改写集生成：`scripts/16_generate_v5_queries.py`
- 完整评估：`scripts/17_evaluate_v5_multi_query.py`
- 统一对比：`scripts/18_compare_v3_v4_v5.py`
- 对比报告：`reports/v5_multi_query/v3_v4_v5_query_comparison_report.md`
