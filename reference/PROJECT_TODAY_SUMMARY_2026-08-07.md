# 项目今日工作总结：v3 参数消融与评估口径修复

**日期：** 2026-08-07  
**项目目录：** `D:/UserData/Documents/zg6/4项目/3 全流程RAG/RAG_end/v1_baseline`  
**当前正式方案：** 保留 v3 Stage 6，参数维持 `sibling_window=1`、`max_context_chars=2200`、`mmr_lambda=0.70`

## 一、今日完成事项

1. 修复 badcase 分析脚本的样本 ID 错位：测试集真实 ID 从 `test_000` 开始，旧脚本使用 `index + 1`，导致报告标签整体偏移并产生不存在的 `test_050`。
2. 校正失败分析中的 retrieval-only 关联和多文档覆盖归因，并增加 v2/v3/test dataset 问题顺序校验。
3. 人工复核 `test_033`、`test_047`、`test_049`，形成独立报告。
4. 完成 12 组 Stage 6 retrieval-only 参数消融，所有结果写入独立 `ablations` 目录，正式检索产物哈希未变化。
5. 为完整 RAGAS 增加参数覆盖、独立 `run_name`、checkpoint 问题校验和参数元数据，避免候选结果混用。
6. 发现并修复 RAGAS 0.4.3 与 DeepSeek 的多 completion 不兼容：使用 `LangchainLLMWrapper(..., bypass_n=True)`，将 `n=3` 拆为多个 `n=1` 请求。
7. 在修复后统一口径下重新评估 v2、正式 v3 和候选组合，所有四项指标均获得 `50/50` 有效样本。

## 二、RAGAS 评估口径修复

旧评估过程中，RAGAS 部分任务会向 DeepSeek 请求 `n=3`，而 DeepSeek API 只支持 `n=1`，产生：

```text
Invalid n value (currently only n = 1 is supported)
```

旧报告因此包含较多 `null`，总体均值和 badcase 数量会受到有效样本缺失影响。修复后：

- v2、v3、候选均使用同一 `bypass_n=True` 口径；
- 每个指标均有 50 个有效样本；
- 旧报告已备份为 `*.pre_bypass_n.*`，保留审计轨迹。

## 三、修复后同口径结果

| 版本 | 平均分 | context_recall | faithfulness | answer_relevancy | context_precision | Badcase |
|---|---:|---:|---:|---:|---:|---:|
| v2 semantic merge | 0.5828 | 0.4300 | 0.8551 | 0.5577 | 0.4883 | 34 |
| v3 正式参数 | 0.6998 | 0.5800 | 0.8488 | 0.7406 | 0.6300 | 25 |
| 消融候选 `sw1_chars1600_mmr065` | 0.6897 | 0.5517 | 0.8510 | 0.6928 | 0.6633 | 28 |

### v3 相对 v2

- 平均分：`+0.1170`；
- context_recall：`+0.1500`；
- context_precision：`+0.1417`；
- answer_relevancy：`+0.1829`；
- faithfulness：`-0.0064`；
- badcase：减少 `9` 个。

结论：评估口径修复后，v3 优于 v2 的结论仍成立，而且四项指标均基于完整 50 个有效样本。

## 四、Stage 6 参数消融结果

消融参数：

- `sibling_window ∈ {0,1}`；
- `max_context_chars ∈ {1600,2200}`；
- `mmr_lambda ∈ {0.65,0.70,0.75}`。

retrieval-only 最优为：

```text
sibling_window=1
max_context_chars=2200
mmr_lambda=0.65
```

考虑 faithfulness 和上下文噪声，完整 RAGAS 只验证了较短候选：

```text
sibling_window=1
max_context_chars=1600
mmr_lambda=0.65
```

该候选相对正式 v3：

- context_precision：`+0.0333`；
- faithfulness：`+0.0023`；
- context_recall：`-0.0283`；
- answer_relevancy：`-0.0478`；
- 平均分：`-0.0101`；
- badcase：`+3`。

结论：不更新正式参数，继续保留 `2200 / 0.70`。

## 五、重点 Badcase 结论

### test_033

单文档强约束问题在 Stage 0/1/3/4 已召回核心国电电力片段，但 MMR 引入润本股份免责声明并挤掉关键片段。`mmr_lambda=0.65/0.70/0.75` 均未修复，说明需要文档内 MMR 或保留 reranker top-k，而不是继续微调 lambda。

### test_047

五文档可持续增长指标题。`final_top_k=3` 无法覆盖五份材料；reranker/MMR 还会造成文档坍缩，并召回免责声明、评级定义等 boilerplate。

### test_049

五文档综合评价框架题。候选 `mmr_lambda=0.65` 将文档覆盖提高到 60%，完整 RAGAS 中 context_recall 从 `0` 提升到 `0.6667`，但总体候选仍低于正式 v3，说明局部改善不足以替代结构性检索升级。

## 六、下一步推荐顺序

1. 实现 boilerplate 过滤或强降权：免责声明、评级定义、封面、目录、作者、版权信息。
2. 增加问题类型识别：区分单文档问题与跨文档问题。
3. 单文档问题使用目标文档内 MMR，避免无关文档被当作多样性。
4. 跨文档问题增加 document-level quota，并令 `final_top_k` 不低于目标文档数。
5. 对多文档综合题实现按目标文档拆分的 sub-question retrieval。
6. 生成前构造“文档—事实—回答维度”证据矩阵，缺失项明确标注。

## 七、主要交付物

| 类型 | 路径 |
|---|---|
| 校正后 v3 失败分析 | `reports/v3_retrieval_optimized/v3_failure_reason_analysis.md` |
| 重点 badcase 复核 | `reports/v3_retrieval_optimized/v3_priority_badcase_review.md` |
| Stage 6 消融报告 | `reports/v3_retrieval_optimized/ablations/stage6_ablation_report.md` |
| 候选完整 RAGAS 报告 | `reports/v3_retrieval_optimized/v3_ablation_sw1_chars1600_mmr065_ragas_evaluation_report.md` |
| 正式/候选对比 | `reports/v3_retrieval_optimized/v3_ablation_sw1_chars1600_mmr065_comparison_report.md` |
| v2/v3 同口径对比 | `reports/comparison/v2_vs_v3_retrieval_optimized_report.md` |
| 今日总结 | `reference/PROJECT_TODAY_SUMMARY_2026-08-07.md` |

## 八、一句话结论

v3 正式参数继续保留；轻量参数微调已到收益边界，下一步应转向 boilerplate 过滤、问题路由、document-level quota 和 sub-question retrieval。
