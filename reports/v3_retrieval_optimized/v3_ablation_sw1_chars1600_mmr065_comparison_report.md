# v3 正式参数与消融候选完整 RAGAS 对比

- 正式基线：`v3_stage6`
- 候选：`v3_ablation_sw1_chars1600_mmr065`

## 一、总体指标

| 指标 | 正式 v3 | 候选 | 变化 |
|---|---:|---:|---:|
| context_recall | 0.5800 | 0.5517 | -0.0283 |
| faithfulness | 0.8488 | 0.8510 | +0.0023 |
| answer_relevancy | 0.7406 | 0.6928 | -0.0478 |
| context_precision | 0.6300 | 0.6633 | +0.0333 |
| 平均分 | 0.6998 | 0.6897 | -0.0101 |

## 二、Badcase

- 正式 v3：`25` 个。
- 候选：`28` 个。
- 变化：`+3` 个。

## 三、重点样本

| 样本 | 指标 | 正式 v3 | 候选 | 变化 |
|---|---|---:|---:|---:|
| test_033 | context_recall | 0.0000 | 0.0000 | +0.0000 |
| test_033 | faithfulness | 0.5556 | 0.7500 | +0.1944 |
| test_033 | answer_relevancy | 0.7234 | 0.6312 | -0.0922 |
| test_033 | context_precision | 0.8333 | 0.8333 | +0.0000 |
| test_047 | context_recall | 0.0000 | 0.0000 | +0.0000 |
| test_047 | faithfulness | 0.5385 | 0.9130 | +0.3746 |
| test_047 | answer_relevancy | 0.6829 | 0.6093 | -0.0736 |
| test_047 | context_precision | 0.0000 | 0.0000 | +0.0000 |
| test_049 | context_recall | 0.0000 | 0.6667 | +0.6667 |
| test_049 | faithfulness | 0.4615 | 0.6111 | +0.1496 |
| test_049 | answer_relevancy | 0.7468 | 0.8394 | +0.0926 |
| test_049 | context_precision | 0.0000 | 0.0000 | +0.0000 |

## 四、判断

- 候选未超过正式 v3，保留现有正式参数；参数微调收益不足，下一步转向结构性检索优化。
