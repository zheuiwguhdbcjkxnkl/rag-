# v3 Retrieval 分阶段对比报告

- 目标：逐阶段评估检索优化收益，避免多个变量混在一起无法归因
- 分块：沿用 v2 semantic merge chunks，不重新分块
- 模型：沿用 BGE-large-zh-v1.5；reranker 仅在配置启用且有模型路径时使用
- 评估：retrieval-only，不调用 DeepSeek，不运行 RAGAS

## 一、阶段定义

| 阶段 | 策略 |
|---|---|
| stage_0_v2_baseline | v2 原始 BGE top-3 |
| stage_1_semantic_candidate | BGE 扩大候选后截取 top-3 |
| stage_2_bm25 | BM25 关键词检索 top-3 |
| stage_3_hybrid_rrf | BGE + BM25 + RRF 融合排序 |
| stage_4_hybrid_reranker | RRF 候选进入 CrossEncoder reranker 精排 |
| stage_5_reranker_mmr | 在reranker或RRF候选上执行MMR去冗余 |
| stage_6_context_expansion | 在最终候选上扩展 sibling 上下文 |

## 二、总体指标

| 阶段 | 文档命中率 | 多文档覆盖均值 | 关键词命中均值 | 关键词命中中位数 |
|---|---:|---:|---:|---:|
| stage_0_v2_baseline | 100.00% | 89.70% | 30.33% | 16.67% |
| stage_1_semantic_candidate | 100.00% | 90.10% | 31.67% | 20.83% |
| stage_2_bm25 | 90.00% | 80.50% | 41.33% | 45.83% |
| stage_3_hybrid_rrf | 100.00% | 90.90% | 39.83% | 33.33% |
| stage_4_hybrid_reranker | 100.00% | 90.53% | 38.50% | 25.00% |
| stage_5_reranker_mmr | 100.00% | 93.93% | 33.17% | 20.83% |
| stage_6_context_expansion | 100.00% | 93.93% | 41.50% | 37.50% |

## 三、相对 v2 baseline 变化

| 阶段 | 文档命中率变化 | 多文档覆盖变化 | 关键词命中均值变化 |
|---|---:|---:|---:|
| stage_0_v2_baseline | +0.00% | +0.00% | +0.00% |
| stage_1_semantic_candidate | +0.00% | +0.40% | +1.33% |
| stage_2_bm25 | -10.00% | -9.20% | +11.00% |
| stage_3_hybrid_rrf | +0.00% | +1.20% | +9.50% |
| stage_4_hybrid_reranker | +0.00% | +0.83% | +8.17% |
| stage_5_reranker_mmr | +0.00% | +4.23% | +2.83% |
| stage_6_context_expansion | +0.00% | +4.23% | +11.17% |

## 四、架构判断

- 关键词命中均值最佳阶段：`stage_6_context_expansion`。
- 多文档覆盖均值最佳阶段：`stage_5_reranker_mmr`。
- 如果 stage_3 明显优于 stage_0，说明 Hybrid + RRF 值得进入生成评估。
- 如果 stage_4 未启用 reranker，说明当前未配置本地 reranker 模型，不应把该阶段视为失败。
- 如果 stage_5 指标提升，说明 MMR 去冗余对最终 top-k 有帮助。
- 如果 stage_6 指标提升，说明后续完整 RAGAS 应使用扩展上下文，而不是只传 child chunk。
