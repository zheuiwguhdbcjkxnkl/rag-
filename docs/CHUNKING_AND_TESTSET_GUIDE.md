# v1 Baseline 分块与测试集构建说明

- **版本**：v1 baseline
- **整理日期**：2026-08-06
- **适用目录**：`v1_baseline/`
- **处理文档数**：5 份
- **测试集规模**：50 条

本文档说明当前 v1 baseline 的文档分块方式、分块文件结构、测试集构建原则、字段定义、质量校验结果和已知限制，便于后续复现和对比实验。

---

## 一、输入文档与处理链路

当前 baseline 使用以下 5 份金融文档：

1. `中金公司2025年中期报告.pdf`
2. `同仁堂研报.pdf`
3. `国电电力.pdf`
4. `润本股份.pdf`
5. `芯片发展.pdf`

整体处理链路如下：

```text
手动处理后的 MinerU blocks
        ↓
blocks.jsonl
        ↓
multimodal.jsonl
        ↓
Parent-Child 分块
        ↓
parent_chunks.jsonl / child_chunks.jsonl
        ↓
BGE-large-zh-v1.5 向量化
        ↓
Chroma 向量库
        ↓
RAG 检索、DeepSeek 生成、RAGAS 评估
```

当前归档中的 `blocks.jsonl` 和 `multimodal.jsonl` 来自已经手动处理完成的 MinerU 结果目录。每份文档目录中包含 Markdown、结构化 JSON 和图片等解析产物。

---

## 二、分块配置

分块配置位于：

`configs/baseline_config.yaml`

当前策略为 `parent-child`：

| 层级 | 配置范围 | overlap | 主要用途 |
|---|---:|---:|---|
| Parent chunk | 800-1000 tokens | 50 tokens | 保存较完整的上下文，供生成阶段扩展语义范围 |
| Child chunk | 200-300 tokens | 30 tokens | 作为向量检索的基本单元，提高检索粒度 |

需要注意：代码使用 `jieba.cut()` 对中文文本进行分词，配置中的 `min_size`、`max_size` 和 `overlap` 是 jieba token 数，不是字符数。本文后面的长度统计使用 Python `len(text)` 统计字符数量，因此不能直接将两者等同。

---

## 三、分块实现说明

核心实现文件：

- `src/chunking/parent_child_chunker.py`
- `scripts/03_chunk_documents.py`

### 3.1 文本分词

`ParentChildChunker.tokenize()` 使用 jieba 对输入文本进行分词：

```python
return list(jieba.cut(text))
```

分块器以 token 列表为基础计算起止位置，并将 token 重新拼接成文本。

### 3.2 Parent chunk 生成

对每份 PDF 的完整文本单独执行 parent 分块：

1. 从 `multimodal.jsonl` 读取文档文本。
2. 按 `parent_min_size`、`parent_max_size` 和 `parent_overlap` 切分。
3. 生成类似以下格式的 ID：

```text
中金公司2025年中期报告_parent_0
中金公司2025年中期报告_parent_1
```

4. 每个 parent chunk 保存文档名、文本、元数据和起止位置。

### 3.3 Child chunk 生成

每个 parent chunk 再继续切分为 child chunks：

1. 对 parent 文本重新进行 jieba 分词。
2. 使用 child 的最小长度、最大长度和 overlap 配置切分。
3. 生成类似以下格式的 ID：

```text
中金公司2025年中期报告_parent_0_child_0
中金公司2025年中期报告_parent_0_child_1
```

4. 每个 child chunk 通过 `parent_id` 关联到所属 parent chunk。
5. child 的 `start_pos` 和 `end_pos` 会转换回原文的相对位置。

### 3.4 尾部合并规则

如果当前块切分后剩余 token 数小于最小块长度，分块器会把剩余内容并入当前块，避免生成过短的尾部块。因此，实际块长度可能大于配置中的 `max_size`，尤其是在文档尾部或特殊文本结构处。

---

## 四、分块文件结构

分块目录：

`data/processed/chunks/`

当前归档结构如下：

```text
data/processed/chunks/
├── chunks.jsonl
├── 中金公司2025年中期报告/
│   ├── parent_chunks.jsonl
│   ├── child_chunks.jsonl
│   ├── images_manifest.jsonl
│   └── images/
├── 同仁堂研报/
│   ├── parent_chunks.jsonl
│   ├── child_chunks.jsonl
│   ├── images_manifest.jsonl
│   └── images/
├── 国电电力/
│   ├── parent_chunks.jsonl
│   ├── child_chunks.jsonl
│   ├── images_manifest.jsonl
│   └── images/
├── 润本股份/
│   ├── parent_chunks.jsonl
│   ├── child_chunks.jsonl
│   ├── images_manifest.jsonl
│   └── images/
└── 芯片发展/
    ├── parent_chunks.jsonl
    ├── child_chunks.jsonl
    ├── images_manifest.jsonl
    └── images/
```

### 4.1 `chunks.jsonl`

`chunks.jsonl` 是全量汇总文件，每条记录对应一份文档，主要字段为：

```json
{
  "document_name": "文档名称",
  "parent_chunks": [],
  "child_chunks": []
}
```

该文件适合后续脚本一次性加载全部文档的 parent-child 关系。

### 4.2 `parent_chunks.jsonl`

每行是一条 parent chunk，典型字段包括：

| 字段 | 含义 |
|---|---|
| `chunk_id` | parent 唯一 ID |
| `document_name` | 所属文档 |
| `chunk_type` | 固定为 `parent` |
| `parent_id` | parent 通常为 `null` |
| `text` | parent 文本 |
| `metadata` | 来源、图片和多模态信息 |
| `start_pos` | 在文档 token 序列中的起始位置 |
| `end_pos` | 在文档 token 序列中的结束位置 |

### 4.3 `child_chunks.jsonl`

每行是一条 child chunk，典型字段包括：

| 字段 | 含义 |
|---|---|
| `chunk_id` | child 唯一 ID |
| `document_name` | 所属文档 |
| `chunk_type` | 固定为 `child` |
| `parent_id` | 所属 parent 的 ID |
| `text` | 用于向量检索的文本 |
| `metadata` | 继承自 parent 的元数据 |
| `start_pos` | 对应原文的起始位置 |
| `end_pos` | 对应原文的结束位置 |

当前向量库使用 child chunks 作为向量化和检索单元。

### 4.4 `images_manifest.jsonl`

图片清单记录每份文档的图片复制结果，主要字段包括：

- `document_name`
- `source_output_dir`
- `image_count`
- `images_dir`
- `images`
- `note`

图片会从手动处理后的 MinerU 输出目录复制到对应文档的 `images/` 目录，便于后续多模态处理或人工追溯。

---

## 五、分块结果统计

当前归档中的实际统计如下：

| 文档 | Parent 数量 | Child 数量 |
|---|---:|---:|
| 中金公司2025年中期报告 | 143 | 429 |
| 同仁堂研报 | 23 | 72 |
| 国电电力 | 10 | 30 |
| 润本股份 | 7 | 22 |
| 芯片发展 | 15 | 45 |
| **合计** | **198** | **598** |

基于字符长度的抽样统计：

| 层级 | 最小字符数 | 中位字符数 | 最大字符数 |
|---|---:|---:|---:|
| Parent | 1212 | 1565 | 2613 |
| Child | 327 | 509 | 1156 |

质量检查结果：

- Parent 空块：0
- Child 空块：0
- Child 的孤儿 `parent_id`：0
- 完全重复 chunk：0
- 文档数：5
- 图片已按文档复制并生成 manifest

### 5.1 当前分块优点

1. Parent-child 关系完整，便于先检索 child、再扩展 parent 上下文。
2. 每份 PDF 单独保存，便于定位来源和单文档实验。
3. 所有 chunk 都带有文档、来源路径、图片数量等 metadata。
4. child chunk 数量适中，适合 BGE 向量化。
5. pretty JSONL 便于人工检查和问题追踪。

### 5.2 当前分块限制

1. 当前切分主要依据 jieba token 数，不是标题、段落、表格语义边界。
2. 表格、HTML 表格、Markdown 图片引用可能与相邻说明落在同一 chunk 中。
3. 少量 child chunk 因尾部合并规则超过配置长度，最大字符数约为1156。
4. 部分 PDF 原始文本包含页眉、页脚、免责声明或 OCR 噪音，分块继承了部分噪音。
5. 当前检索阶段使用 child chunk，未在检索器中自动扩展 parent 上下文。

---

## 六、测试集构建目标

正式测试集文件：

`data/test_dataset.jsonl`

本轮测试集替换了之前的页码定位型问题。旧版本已备份为：

`data/test_dataset_page_style_2026-08-06.jsonl`

测试集的目标是模拟金融 RAG 用户，而不是考查系统能否定位某一页。正式问题遵循以下原则：

1. 以业务分析型问题为主。
2. 指标检索和报告理解型问题为辅。
3. 允许部分问题显式使用公司名或报告名。
4. 禁止“第几页是什么”“某页有哪些数字”“按目录复述”等定位型问题。
5. 困难题需要真正整合多个证据，而不是简单增加问题长度。
6. `ground_truth` 必须是自然语言完整答案，不能是 PDF 原文碎片或裸数字堆。
7. `contexts` 必须提供能够支撑答案的可读证据。
8. 跨文档题需要明确比较维度或推理关系。

---

## 七、测试集难度设计

当前正式测试集共 50 条，难度分布如下：

| 难度 | 数量 | 设计目标 |
|---|---:|---|
| easy | 10 | 直接事实查询、单一指标和简单报告理解 |
| medium | 22 | 单文档因果分析、趋势判断、多指标组合和预测理解 |
| hard | 18 | 跨文档对比、反直觉解释、多段证据整合和评价框架构建 |

困难题示例方向包括：

- 同仁堂与润本股份增长逻辑对比。
- 国电电力归母利润下降但扣非利润增长的反直觉解释。
- 中金公司与国电电力对外部市场/价格变量的敏感性比较。
- 中金公司、国电电力和润本股份的收入增长与利润质量比较。
- 五份材料中判断增长可持续性的指标框架。

---

## 八、测试集题型覆盖

当前题型统计如下：

| 题型 | 数量 |
|---|---:|
| 指标检索 | 8 |
| 事实查询 | 3 |
| 报告理解 | 11 |
| 业务分析 | 9 |
| 趋势判断 | 6 |
| 多文档对比 | 5 |
| 反直觉解释 | 2 |
| 多文档推理 | 5 |
| 指标综合 | 1 |
| **合计** | **50** |

其中：

- 单文档问题：40 条
- 跨文档问题：10 条
- 五份文档均有单文档问题覆盖
- 跨文档题主要集中在 `hard` 难度

---

## 九、测试集字段说明

每条记录采用 pretty JSONL 格式，字段如下：

```json
{
  "id": "test_000",
  "difficulty": "easy",
  "question": "用户问题",
  "ground_truth": "自然语言标准答案",
  "contexts": [
    "能够支撑标准答案的证据文本"
  ],
  "metadata": {
    "type": "指标检索",
    "difficulty": "easy",
    "source_doc": "国电电力.pdf",
    "document_name": "国电电力",
    "question_style": "direct_metric_query"
  }
}
```

### 9.1 `id`

使用连续编号：

```text
test_000 到 test_049
```

### 9.2 `difficulty`

取值为：

- `easy`
- `medium`
- `hard`

顶层 `difficulty` 与 `metadata.difficulty` 保持一致，便于按难度分组统计。

### 9.3 `question`

模拟真实用户的金融分析问题。问题可以询问：

- 业务变化及原因
- 指标变化及含义
- 增长驱动和约束
- 预测、估值和风险
- 不同公司或产业的比较
- 由多段证据推导出的结论

问题不使用页码定位，不要求用户先知道证据所在位置。

### 9.4 `ground_truth`

标准答案要求：

- 使用自然语言完整回答问题。
- 覆盖问题要求的主要信息。
- 数字、方向、原因和结论尽量同时完整。
- 对比较题分别说明比较对象。
- 对困难题给出证据之间的逻辑关系。
- 不直接复制带有页脚、页眉或孤立数字的 PDF 原文。

### 9.5 `contexts`

`contexts` 是用于 RAGAS 参考的证据文本列表。当前版本中，contexts 是从真实 blocks/chunks 内容整理出的可读证据，而不是正式评估时系统检索出来的结果。

清洗要求包括：

- 删除孤立数字行和明显页脚噪音。
- 将表格信息整理成可读句子或 Markdown 表格。
- 保留足以验证答案的关键数字、趋势和原因。
- 跨文档问题提供多个来源的证据。

### 9.6 `metadata`

主要字段包括：

| 字段 | 含义 |
|---|---|
| `type` | 题型，例如业务分析、指标检索、多文档推理 |
| `difficulty` | 题目难度 |
| `source_doc` | 来源 PDF，跨文档时用分号分隔 |
| `document_name` | 文档显示名称 |
| `question_style` | 更细粒度的问题风格标签 |

---

## 十、测试集生成脚本

当前生成脚本：

`scripts/build_testset_confirmed.py`

脚本特点：

1. 使用 `make_record()` 统一构造记录结构。
2. 显式维护 50 条经过人工设计的问题、答案和 contexts。
3. 使用 `json.dumps(..., ensure_ascii=False, indent=2)` 输出 pretty JSONL。
4. 输出目标固定为 `data/test_dataset.jsonl`。
5. 该脚本当前是已确认测试集的可复现快照，不是自动问答生成器。

如果后续修改测试集，建议先复制当前版本，再修改脚本和正式数据，避免直接丢失可比较的 baseline。

---

## 十一、测试集校验结果

当前版本已经完成以下校验：

- 记录数：50
- ID 连续性：通过
- 难度分布：`easy 10 / medium 22 / hard 18`
- 顶层字段完整性：50/50
- metadata 字段完整性：50/50
- 空 `ground_truth`：0
- 空 `contexts`：0
- 禁用页码型问题：0
- 单文档题：40
- 跨文档题：10
- pretty JSONL 可解析：通过

---

## 十二、与当前 RAGAS 结果的关系

当前 v1 baseline 使用这 50 条测试集完成了 RAG 查询和 RAGAS 评估。结果如下：

| 指标 | 得分 |
|---|---:|
| 平均分 | 0.4856 |
| context_recall | 0.3655 |
| faithfulness | 0.8705 |
| answer_relevancy | 0.3597 |
| context_precision | 0.3467 |

Badcase 数量为 `28/50`。

结果说明：

1. `faithfulness` 较高，表示已检索到的上下文通常能够约束生成内容。
2. `context_recall` 较低，说明系统没有稳定召回回答问题所需的全部证据。
3. `context_precision` 较低，说明 top-k 结果中存在不够相关的 chunk。
4. `answer_relevancy` 较低，说明部分答案没有充分贴合问题要求，尤其是多证据困难题。
5. 下一步应优先优化检索召回、chunk 语义边界和 parent 上下文扩展，再考虑生成模型调参。

完整结果见：

- `outputs/evaluation_report.md`
- `outputs/badcases.jsonl`
- `outputs/evaluation_rag_results.jsonl`

---

## 十三、复现顺序

在 `v1_baseline` 目录内，完整复现建议按以下顺序执行：

```bash
python scripts/03_chunk_documents.py
python scripts/04_build_vectorstore.py
python scripts/07_evaluate.py
```

注意：

1. `03_chunk_documents.py` 会重新生成分块目录。
2. `04_build_vectorstore.py` 会在重建前清空同名 Chroma 集合，避免旧 chunk 残留。
3. `07_evaluate.py` 会调用 DeepSeek API，必须提前设置 `DEEPSEEK_API_KEY`。
4. 本地 BGE 模型路径由 `configs/baseline_config.yaml` 指定。
5. RAGAS 评估过程中，DeepSeek 可能出现仅支持 `n=1` 的兼容提示；本轮评估仍然成功生成报告。

---

## 十四、后续优化建议

优先级建议如下：

1. **优化检索粒度**：减少表格、图片引用和页眉页脚噪音进入 child chunk。
2. **增加语义边界切分**：结合 Markdown 标题、段落和表格边界，而不是只按 token 数切分。
3. **启用 parent 扩展**：检索 child 后，将所属 parent 或相邻 child 合并为生成上下文。
4. **优化 top-k 和去重**：避免返回多个高度相似的 chunk，增加跨证据覆盖。
5. **建立检索专项评估**：分别统计 easy、medium、hard 以及单文档、跨文档题的召回率。
6. **处理 RAGAS n 参数兼容**：确认当前 RAGAS/DeepSeek 适配方式，避免评估过程产生批量生成警告。
7. **保留版本化数据集**：每次修改测试集时保存带日期的快照，确保不同 baseline 结果可比较。
