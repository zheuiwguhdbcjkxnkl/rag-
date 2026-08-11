# v2 Semantic Merge 分块报告

- **版本**：v2 semantic merge
- **正式阈值**：`0.85`
- **生成日期**：2026-08-06
- **输入数据**：`data/processed/multimodal/multimodal.jsonl`
- **输出目录**：`data/processed/chunks_v2_semantic_merge/`
- **配置文件**：`configs/v2_semantic_merge_config.yaml`

---

## 一、架构决策

v2 不直接覆盖 v1 baseline，而是在 v1 parent-child 分块思路上增加同一 parent 内相邻 child chunks 的语义融合。

最终采用的策略是：

```text
v1 parent-child 分块
        ↓
同一 parent 内相邻 child pair 计算 BGE 语义相似度
        ↓
当 similarity >= 0.85 且融合后不超过 600 jieba tokens 时融合
        ↓
输出 v2 child chunks
```

本轮不允许跨 parent 融合，原因是需要保留 v1 的 parent-child 层级结构，避免同时改变 parent 边界和 child 策略，影响 v1/v2 对比归因。

---

## 二、为什么没有沿用 0.70

初始设想阈值为 `0.70`，但阈值消融后发现：

| 阈值 | Child 数 | 融合次数 | 减少比例 | 已融合最低相似度 |
|---:|---:|---:|---:|---:|
| 0.65 | 400 | 198 | 33.11% | 0.6565 |
| 0.70 | 404 | 194 | 32.44% | 0.7163 |
| 0.75 | 414 | 184 | 30.77% | 0.7507 |
| 0.80 | 436 | 162 | 27.09% | 0.8019 |
| 0.85 | 480 | 118 | 19.73% | 0.8507 |

`0.70` 会把 child 数从 598 降到 404，减少约三分之一，属于比较激进的融合。考虑到后续测试集中包含指标检索和细粒度事实查询，如果过度融合，可能降低 context precision。因此正式 v2 先采用更保守的 `0.85`。

---

## 三、正式 v2 分块结果

| 文档 | v1 child 数 | v2 child 数 | 融合次数 | 候选 pair 数 | child 字符中位数 | child 最大字符数 | child token 中位数 | child 最大 token 数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 中金公司2025年中期报告 | 429 | 352 | 77 | 286 | 696.0 | 1302 | 460.0 | 570 |
| 同仁堂研报 | 72 | 55 | 17 | 49 | 748 | 1289 | 460 | 570 |
| 国电电力 | 30 | 24 | 6 | 20 | 711.5 | 1463 | 460.0 | 570 |
| 润本股份 | 22 | 16 | 6 | 15 | 696.5 | 925 | 460.0 | 570 |
| 芯片发展 | 45 | 33 | 12 | 30 | 871 | 1290 | 460 | 570 |
| **合计** | **598** | **480** | **118** | **400** | **709.0** | **1463** | **460.0** | **570** |

整体变化：

- v1 child chunks：`598`
- v2 child chunks：`480`
- 减少数量：`118`
- 减少比例：`19.73%`
- parent chunks：仍为 `198`

---

## 四、相似度统计

正式 v2 阈值为 `0.85`，实际被融合 pair 的相似度统计如下：

| 指标 | 数值 |
|---|---:|
| 最低相似度 | 0.8507 |
| 中位相似度 | 0.8977 |
| 最高相似度 | 0.9797 |

这说明正式融合样本基本集中在高相似区间，相比 `0.70` 更能控制过度融合风险。

---

## 五、质量检查

| 检查项 | 结果 |
|---|---:|
| 空 child chunk | 0 |
| 重复 child ID | 0 |
| 重复 child 文本 | 0 |
| 孤儿 `parent_id` | 0 |
| 最大 child token 数 | 570 |
| 最大 child 字符数 | 1463 |

质量检查通过。当前 v2 产物可进入下一阶段的小规模检索验证。

---

## 六、输出文件说明

正式 v2 分块目录：

`data/processed/chunks_v2_semantic_merge/`

核心文件：

| 文件 | 说明 |
|---|---|
| `chunks.jsonl` | v2 全量 parent/child 汇总文件 |
| `chunk_summary.jsonl` | 每份文档的 v2 分块统计 |
| `<document>/parent_chunks.jsonl` | 单文档 parent chunks |
| `<document>/child_chunks.jsonl` | 单文档 v2 child chunks |
| `<document>/semantic_merge_pairs.jsonl` | 实际被融合的 pair |
| `<document>/semantic_merge_candidates.jsonl` | 所有相邻候选 pair，包括未融合 pair |
| `<document>/images_manifest.jsonl` | 图片清单 |

---

## 七、下一步建议

不建议立即跑完整 RAGAS。建议先进行小规模检索验证：

1. 使用同一测试集抽取 easy、medium、hard 各一部分问题。
2. 对比 v1 与 v2 的 top-k 检索结果。
3. 检查关键证据是否更容易被召回。
4. 检查是否引入更多无关上下文。
5. 如果检索层面没有明显退化，再构建 v2 Chroma 并运行完整 RAGAS。

---

## 八、当前结论

`0.85` 是当前更稳妥的 v2 正式候选阈值。它保留了语义融合带来的上下文补充能力，同时把 child 数减少控制在约 `20%`，比 `0.70` 的约 `32%` 更适合进入下一阶段检索验证。
