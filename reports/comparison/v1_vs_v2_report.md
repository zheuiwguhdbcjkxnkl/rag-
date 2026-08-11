# v1 Baseline vs v2 Semantic Merge 对比报告

- v1：原始 parent-child child chunks，598 个向量
- v2：同一 parent 内相邻 child 语义融合，阈值 `0.85`，480 个向量
- 控制变量：测试集、Embedding、Chroma、top_k、DeepSeek、RAGAS 指标保持一致

## 一、分块对比

| 项目 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| parent chunks | 198 | 198 | 0 |
| child chunks | 598 | 480 | -118 |
| child 减少比例 | 0.00% | 19.73% | +19.73% |
| child token 中位数 | 约 300 | 460.0 | 增大 |
| child token 最大值 | 约 300+ | 570 | 受 600 限制 |

## 二、Retrieval-Only 对比

| 指标 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| 文档命中率 | 94.00% | 98.00% | +4.00% |
| 关键词命中均值 | 31.17% | 31.50% | +0.33% |
| 关键词命中中位数 | 16.67% | 20.83% | +4.17% |

## 三、RAGAS 指标对比

| 指标 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| average_score | 0.4856 | 0.6286 | +0.1430 |
| context_recall | 0.3655 | 0.3929 | +0.0273 |
| faithfulness | 0.8705 | 0.8951 | +0.0246 |
| answer_relevancy | 0.3597 | 0.6699 | +0.3101 |
| context_precision | 0.3467 | 0.5565 | +0.2099 |

## 四、Badcase 对比

| 项目 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| Badcase 数量 | 28 | 30 | +2 |
| Badcase 比例 | 56.00% | 60.00% | +4.00% |

### 错误类型变化

| 错误类型 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| answer_not_relevant | 19 | 7 | -12 |
| hallucination_or_unfaithful | 1 | 1 | +0 |
| no_answer | 0 | 1 | +1 |
| retrieval_precision_low | 18 | 14 | -4 |
| retrieval_recall_low | 26 | 24 | -2 |

## 五、结论

v2 semantic merge 的主要收益体现在 `answer_relevancy` 和 `context_precision`，说明语义融合后上下文更利于生成相关答案，且 RAGAS 判断的上下文精度明显提高。
不过 badcase 数量从 28 增至 30，说明部分样本仍低于 0.5 阈值。这个结果不是单纯全面变好，而是平均指标改善、个别样本仍需跟踪。

## 六、建议

1. 保留 v2 semantic merge 作为有效优化方向。
2. 下一步不要继续调低阈值，而应优先分析 v2 新增 badcase 和 retrieval-only 退化样本。
3. v3 可考虑 child 检索后 parent 扩展、hybrid search 或 rerank，而不是继续单纯扩大 chunk。
