# v6 Query 路由 RAGAS 评估报告

- 直接事实/数字/指标问题使用 `keyword_query`。
- 因果、比较、分别、传导、证据和跨文档问题使用 `standalone_query`。
- 原始问题用于答案生成和 RAGAS。

- 平均分：0.7124
- Badcase：25
- 路由分布：{'keyword': 5, 'original': 15, 'standalone': 30}

| 指标 | 得分 | 有效样本 |
|---|---:|---:|
| context_recall | 0.5950 | 50/50 |
| faithfulness | 0.8326 | 50/50 |
| answer_relevancy | 0.7151 | 50/50 |
| context_precision | 0.7067 | 50/50 |

## 路由说明

- 路由器使用可解释规则，不额外调用 LLM。
- 结果中保存命中的 marker、路由理由和最终 selected_query。
