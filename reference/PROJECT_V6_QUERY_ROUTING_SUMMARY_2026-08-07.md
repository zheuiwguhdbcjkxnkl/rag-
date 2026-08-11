# V6 Query 路由优化总结

**日期**：2026-08-07

## 一、版本隔离

v6 使用全新目录，不覆盖 v3、v4、v5：

- 配置：`configs/v6_query_routing_config.yaml`
- 输出：`outputs_v6_query_routing/`
- 报告：`reports/v6_query_routing/`
- 路由器：`src/rag/query_router.py`
- 评估脚本：`scripts/19_evaluate_v6_query_routing.py`
- 对比脚本：`scripts/20_compare_v3_v4_v5_v6.py`

评估结束后对 v3、v4、v5 的核心产物执行 SHA256 校验，全部保持不变。

## 二、路由策略

v6 复用 v5 固定结构化 Query，不重复调用改写模型，只评估路由收益：

- `keyword`：直接事实、数字和指标问题；
- `standalone`：因果、比较、分别、传导、证据和跨文档问题；
- `original`：未命中明确规则时保留原问题。

最终路由分布：

- keyword：5 题；
- original：15 题；
- standalone：30 题。

## 三、评估结果

| 版本 | 平均分 | context_recall | faithfulness | answer_relevancy | context_precision | Badcase |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 0.6998 | 0.5800 | 0.8488 | 0.7406 | 0.6300 | 25 |
| v4 | 0.7261 | 0.6633 | 0.8330 | 0.7079 | 0.7000 | 22 |
| v5-A | 0.7237 | 0.5850 | 0.8488 | 0.7493 | 0.7117 | 26 |
| v5-B | 0.6958 | 0.5867 | 0.8124 | 0.7225 | 0.6617 | 24 |
| v6 | 0.7124 | 0.5950 | 0.8326 | 0.7151 | 0.7067 | 25 |

v6 四项 RAGAS 指标均为 50/50 有效样本。

## 四、重点样本

路由策略明显修复了部分 v4 关键词化退化：

- `test_005`：v4 0.0000，v6 0.4778；
- `test_010`：v4 0.3958，v6 0.6746；
- `test_021`：v4 0.2500，v6 0.9571；
- `test_045`：v4 0.3750，v6 0.8893；
- `test_046`：v4 0.4085，v6 0.5540。

这证明因果、分别、比较和跨文档问题保留完整语义是正确方向。

## 五、架构结论

v6 高于 v3，但低于 v4 和 v5-A，因此不替换当前总体最佳实验版本 v4。v6 作为独立路由实验完整保留。

当前规则只根据表面 marker 选择 Query，能够解释但不能稳定预测哪种 Query 会获得更好的检索上下文。下一步不建议继续增加人工关键词规则，而应做 retrieval-only 的离线选择：对 original、standalone 和 keyword 分别检索，使用候选覆盖、reranker 分数差距、文档覆盖和重复率等可观测信号选择单一路径，再进入生成。

## 六、核心产物

- 完整评估：`outputs_v6_query_routing/v6_query_routing_evaluation_report.json`
- 路由结果：`outputs_v6_query_routing/v6_routed_queries.jsonl`
- RAG 结果：`outputs_v6_query_routing/v6_query_routing_rag_results.jsonl`
- 统一对比：`reports/v6_query_routing/v3_v4_v5_v6_query_comparison_report.md`
