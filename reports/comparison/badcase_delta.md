# v1/v2 Badcase 对比分析

- v1 badcase：28
- v2 badcase：30
- 共同 badcase：23
- v2 新增 badcase：7
- v2 解决的 v1 badcase：5

## 一、Badcase 集合变化

- 共同 badcase index：`[5, 11, 18, 20, 24, 25, 26, 28, 30, 31, 32, 36, 38, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49]`
- v2 新增 badcase index：`[2, 6, 7, 8, 10, 16, 17]`
- v2 解决的 v1 badcase index：`[14, 21, 33, 34, 35]`

## 二、解释

v2 平均指标提高，但 badcase 数略增，说明 RAGAS 阈值下的样本级稳定性还没有同步改善。
这类情况在 chunk 变大后比较常见：上下文更完整，平均相关性提升，但某些细粒度指标题可能被更宽的语义块稀释。
