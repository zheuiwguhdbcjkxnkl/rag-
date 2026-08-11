# v2 vs v3 RAGAS 效果对比报告

- v2：semantic merge chunks + BGE top-3
- v3：沿用 v2 chunks，使用 Stage 6 检索优化链路
- v3检索链路：`BGE + BM25 + RRF + bge-reranker-v2-m3 + MMR + sibling context expansion`
- 目的：判断 retrieval-only 最优方案是否能传导到完整生成评估

## 一、总览对比

| 版本 | 平均分 | Badcase数 | Badcase比例 |
|---|---:|---:|---:|
| v2 semantic merge | 0.5828 | 34 | 68.00% |
| v3 retrieval optimized | 0.6998 | 25 | 50.00% |

## 二、指标变化

| 指标 | v2 | v3 | 变化 |
|---|---:|---:|---:|
| answer_relevancy | 0.5577 | 0.7406 | +0.1829 |
| context_precision | 0.4883 | 0.6300 | +0.1417 |
| context_recall | 0.4300 | 0.5800 | +0.1500 |
| faithfulness | 0.8551 | 0.8488 | -0.0064 |

## 三、架构判断

- 平均分变化：+0.1170
- Badcase数量变化：-9
- 结论：v3 检索优化可以作为正式升级方向，后续重点做参数收敛和退化样本复盘。

## 四、后续建议

- 如果 `context_recall` 提升但 `context_precision` 下降，优先调小 `sibling_window` 或 `max_context_chars`。
- 如果 `faithfulness` 下降，优先检查扩展上下文是否把相邻但非答案片段带入生成。
- 如果 `answer_relevancy` 下降，优先优化生成 prompt，而不是继续扩大召回候选。
- 固定跟踪 retrieval-only 已知退化样本 `test_033`、`test_014`。
