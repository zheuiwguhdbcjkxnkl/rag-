# v1 Baseline 目录说明与 v2 实验规划

- **版本定位**：`v1_baseline` 是第一版可复现 baseline 归档。
- **优化原则**：不移动原有运行路径，只新增整理目录，避免破坏现有脚本、配置和数据引用。
- **后续目标**：为 v2 子块语义融合、RAGAS 评估、badcase 分析和 v1/v2 对比报告预留统一结构。

---

## 一、当前目录角色

```text
v1_baseline/
├── configs/                      # 配置文件
├── data/                         # 测试集、处理后数据、chunks、Chroma 向量库
├── docs/                         # 文档索引与说明文档副本
├── experiments/                  # 后续实验工作区
│   └── v2_semantic_merge/        # v2 中间产物和调试材料
├── outputs/                      # v1 原始评估输出，保留脚本默认输出路径
├── reference/                    # 历史总结和参考材料
├── reports/                      # 按版本整理后的报告区
│   ├── v1_baseline/              # v1 报告副本
│   ├── v2_semantic_merge/        # v2 报告输出
│   └── comparison/               # v1/v2 对比报告
├── scripts/                      # 数据处理、分块、向量库、评估脚本
├── src/                          # RAG、chunking、embedding、vectorstore、evaluation 代码
├── README.md                     # v1 baseline 原始说明入口
├── CHUNKING_AND_TESTSET_GUIDE.md # v1 分块与测试集说明原始文档
├── DIRECTORY_GUIDE.md            # 本目录优化说明
└── MANIFEST.txt                  # v1 归档清单
```

---

## 二、为什么不移动原始文件

当前脚本默认依赖以下路径：

| 类型 | 默认路径 | 说明 |
|---|---|---|
| 配置 | `configs/baseline_config.yaml` | 全流程配置入口 |
| 测试集 | `data/test_dataset.jsonl` | RAGAS 评估输入 |
| 分块产物 | `data/processed/chunks/` | 向量库构建输入 |
| 向量库 | `data/chroma_db/` | 检索阶段读取 |
| 原始输出 | `outputs/` | `07_evaluate.py` 默认写入目录 |

因此本轮目录优化采用“新增整理层”的方式，而不是直接移动原始文件。这样既能让目录更清晰，也能保证 v1 baseline 可直接复现。

---

## 三、新增整理目录

### 3.1 `docs/`

用于集中放置说明文档副本，便于阅读和交付：

```text
docs/
├── README.md
└── CHUNKING_AND_TESTSET_GUIDE.md
```

说明：根目录原始文档仍保留，`docs/` 中是整理副本。

### 3.2 `reports/`

用于按实验版本整理评估报告：

```text
reports/
├── v1_baseline/
│   ├── ragas_evaluation_report.md
│   ├── ragas_evaluation_report.json
│   ├── badcases.jsonl
│   └── evaluation_rag_results.jsonl
├── v2_semantic_merge/
│   └── README.md
└── comparison/
    └── README.md
```

推荐把 v1 原始评估输出继续保留在 `outputs/`，把已经整理好的交付副本放在 `reports/v1_baseline/`，两边职责分开。
其中：

- `reports/v1_baseline/`：保存 v1 已完成评估结果。
- `reports/v2_semantic_merge/`：后续保存 v2 分块评估、RAGAS 评估和 badcase 分析。
- `reports/comparison/`：后续保存 v1/v2 对比报告。

### 3.3 `experiments/`

用于放置后续 v2 实验过程材料：

```text
experiments/
└── v2_semantic_merge/
```

建议 v2 的中间结果、参数记录、临时分析、消融表等放在这里，不直接污染 v1 的稳定产物。

---

## 四、v2 语义融合实验建议

你的 v2 思路是合理的，建议将它定义为：

> 在 v1 parent-child 分块基础上，对相邻 child chunks 做语义相似度判断，当相邻子块相似度达到 `0.7` 时进行语义融合，生成新的 v2 child chunks，再重建向量库并复用同一测试集评估。

推荐保持以下实验边界：

| 项目 | v1 | v2 |
|---|---|---|
| 原始文档 | 相同 | 相同 |
| 测试集 | `data/test_dataset.jsonl` | 同一份测试集 |
| Embedding 模型 | BGE-large-zh-v1.5 | 相同 |
| 向量库 | Chroma | Chroma，建议新 collection 或新目录 |
| 检索 top_k | 3 | 先保持 3，避免变量过多 |
| 生成模型 | DeepSeek | 相同 |
| 主要变量 | token-based child chunk | semantic-merged child chunk |

这样 v1/v2 对比才更可信，因为主要变量只有“分块策略”。

---

## 五、v2 推荐产物

后续 v2 完成后，建议至少产出三类报告：

### 5.1 v2 分块说明与质量评估报告

建议位置：

`reports/v2_semantic_merge/chunking_report.md`

建议内容：

- v2 分块策略说明
- 相似度阈值 `0.7` 的定义
- 融合前后 chunk 数量变化
- 融合前后字符长度分布
- 每份文档 parent/child 数量统计
- 语义融合样例
- 是否存在超长块、空块、孤儿 parent_id、重复块
- 与 v1 分块的差异说明

### 5.2 v2 RAGAS 与 badcase 报告

建议位置：

`reports/v2_semantic_merge/ragas_evaluation_report.md`

建议内容：

- `context_recall`
- `context_precision`
- `faithfulness`
- `answer_relevancy`
- 平均分
- badcase 总数和比例
- badcase 类型统计
- Top badcase 详情
- 对 v2 检索效果的解释

### 5.3 v1/v2 效果对比报告

建议位置：

`reports/comparison/v1_vs_v2_report.md`

建议内容：

- 分块数量对比
- chunk 长度分布对比
- RAGAS 指标对比
- badcase 数量对比
- badcase 类型变化
- 哪些问题改善、哪些问题变差
- 是否证明语义融合有效
- 下一版 v3 优化建议

---

## 六、后续推荐执行顺序

```text
1. 固定 v1 baseline 结果
2. 新建 v2 semantic merge chunker
3. 使用相同 blocks/multimodal 输入重新分块
4. 输出 v2 chunks 和分块质量报告
5. 使用 v2 chunks 重建独立 Chroma 向量库
6. 使用同一测试集运行 RAGAS
7. 统计 v2 badcase
8. 生成 v2 评估报告
9. 生成 v1/v2 对比报告
```

---

## 七、注意事项

1. v2 阈值 `0.7` 应写入配置文件，避免硬编码。
2. v2 不建议覆盖 v1 的 `data/processed/chunks/` 和 `data/chroma_db/`。
3. v2 应使用独立输出目录，例如 `data/processed/chunks_v2_semantic_merge/` 和 `data/chroma_db_v2_semantic_merge/`。
4. 对比实验中除分块策略外，其他参数尽量保持不变。
5. 如果 v2 同时调整 top_k、rerank 或 prompt，就不能把效果变化单独归因到语义融合。
