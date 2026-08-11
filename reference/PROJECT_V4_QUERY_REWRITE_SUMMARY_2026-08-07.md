# 金融 RAG 系统 V4 Query 改写优化总结

**日期**：2026-08-07  
**测试集**：`data/test_dataset.jsonl`，共 50 题

## 一、优化范围

v4 只增加 DeepSeek 单轮 Query 改写，不加入多轮问答、历史记录、问题路由、document-level quota 或 sub-question retrieval。

链路为：

`原始问题 -> Query 改写 -> v3 Stage 6 检索 -> 使用原始问题生成答案 -> RAGAS`

改写 Query 只用于检索；原始问题继续用于生成和 RAGAS。v3 的分块、向量库、Embedding、BM25、RRF、reranker、MMR、上下文扩展及生成参数保持不变。

## 二、评估结果

| 指标 | v3 | v4 | 变化 |
|---|---:|---:|---:|
| context_recall | 0.5800 | 0.6633 | +0.0833 |
| faithfulness | 0.8488 | 0.8330 | -0.0158 |
| answer_relevancy | 0.7406 | 0.7079 | -0.0327 |
| context_precision | 0.6300 | 0.7000 | +0.0700 |
| 平均分 | 0.6998 | 0.7261 | +0.0262 |
| Badcase | 25 | 22 | -3 |

四项 RAGAS 指标均为 `50/50` 有效样本。

## 三、改写统计

- 改写成功：50 题；
- Query 发生变化：49 题；
- 失败回退：0 题；
- 检索上下文发生变化：43 题；
- 改写总 token：7852。

## 四、结论

Query 改写提升了召回、上下文精度和总体平均分，并减少 3 个 Badcase，实验总体有效。`test_024`、`test_032`、`test_008`、`test_033` 等样本改善明显。

但 `faithfulness` 和 `answer_relevancy` 有所下降，且 `test_021`、`test_045`、`test_010` 出现明显退化。这说明对本身已经清晰的问题强制改写，可能改变 BM25、reranker 和 MMR 排序，丢失原本正确的上下文。

因此，当前 v4 作为有效实验版本保留，但暂不无条件替换 v3 正式版。下一步建议实现“原始 Query 与改写 Query 双路检索融合”或“按需触发改写”，消除明显退化后再决定是否正式升级。

## 五、核心产物

- 配置：`configs/v4_query_rewrite_config.yaml`
- 改写器：`src/rag/query_rewriter.py`
- 共享检索器：`src/rag/v3_retriever.py`
- v4 评估脚本：`scripts/14_evaluate_v4_query_rewrite.py`
- 对比脚本：`scripts/15_compare_v3_v4_query_rewrite.py`
- 完整结果：`outputs_v4_query_rewrite/v4_query_rewrite_evaluation_report.json`
- 对比报告：`reports/v4_query_rewrite/v3_vs_v4_query_rewrite_report.md`
