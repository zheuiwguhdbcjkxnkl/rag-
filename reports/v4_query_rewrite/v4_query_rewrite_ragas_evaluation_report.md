# v4 Query 改写 RAGAS 评估报告

- 唯一新增变量：DeepSeek 单轮 Query 改写。
- 改写 Query 仅用于检索；原问题用于答案生成和 RAGAS。
- 后续链路完全沿用 v3 正式参数。

## 一、评估结果

- 测试集大小：50 题
- 平均分：0.7261
- Badcase 数量：22

| 指标 | 得分 | 有效样本 |
|---|---:|---:|
| context_recall | 0.6633 | 50/50 |
| faithfulness | 0.8330 | 50/50 |
| answer_relevancy | 0.7079 | 50/50 |
| context_precision | 0.7000 | 50/50 |

## 二、Query 改写运行统计

- 改写成功：50 题
- Query 发生变化：49 题
- 回退原问题：0 题
- 改写总 token：7852

## 三、验收判断

- 四项 RAGAS 指标均覆盖全部测试样本。
- 所有 Query 均完成改写，没有使用失败回退。
