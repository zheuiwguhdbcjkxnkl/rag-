# v3 Retrieval Optimized 报告目录

本目录用于保存第3版检索优化实验报告。v3 不重新分块，不替换 v2 使用的 BGE、Chroma、DeepSeek 和 RAGAS 配置；重点只比较检索链路的分阶段优化效果。

## 阶段说明

| 阶段 | 策略 | 目的 |
|---|---|---|
| stage_0_v2_baseline | v2 BGE top-3 | 作为对比基线 |
| stage_1_semantic_candidate | BGE 扩大候选后截取 top-3 | 验证扩大语义候选池是否有收益 |
| stage_2_bm25 | BM25 关键词 top-3 | 验证指标、数值、公司名等精确词召回能力 |
| stage_3_hybrid_rrf | BGE + BM25 + RRF | 验证语义检索与关键词检索融合排序 |
| stage_4_hybrid_reranker | RRF 候选 + CrossEncoder reranker | 验证精排收益；未配置本地 reranker 时回退到 stage_3 |
| stage_5_reranker_mmr | reranker/RRF 候选 + MMR | 验证去冗余和多样性选择 |
| stage_6_context_expansion | 最终候选 + sibling 上下文扩展 | 验证给生成阶段的上下文组织收益 |

## 产物说明

- `v3_stage_comparison_report.md`：所有阶段的总对比报告。
- `stage_xxx/retrieval_report.md`：单阶段相对 v2 baseline 的检索对比报告。
- 明细 JSONL 保存在 `outputs_v3_retrieval_optimized/` 下，与报告目录分离。
