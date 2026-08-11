# 项目 PDF 解析与分块讲解文档

> 文档范围：项目中的 PDF 解析归档、文本汇总、v1 Parent-Child 分块和 v2 Semantic Merge 分块  
> 适用对象：项目讲解、技术汇报、代码交接与后续优化  
> 当前结论：仓库可以从现有 `multimodal.jsonl` 复现 v1/v2 分块，但暂不能仅依靠当前代码从原始 PDF 重新执行完整 MinerU 与 Qwen-VL 上游流程。

---

## 1. 文档目的

本项目的 RAG 系统需要先把 PDF 转换为可检索文本，再将长文档切成适合向量检索的 chunks。PDF 解析和分块位于整个 RAG 流程的最上游，其质量会直接影响后续 Embedding、向量检索、答案生成和 RAGAS 评测。

本文重点回答以下问题：

1. 项目中的 PDF 是如何被解析和归档的？
2. `blocks.jsonl` 与 `multimodal.jsonl` 分别是什么？
3. 当前仓库中哪些步骤可以直接复现，哪些属于历史归档？
4. v1 Parent-Child 分块是如何工作的？
5. v2 Semantic Merge 如何在 v1 基础上进行语义合并？
6. v1 和 v2 最终生成了多少 chunks？
7. 如何重新运行分块，以及需要注意哪些问题？

---

## 2. PDF 解析与分块在 RAG 中的位置

完整设计链路可以表示为：

```text
原始 PDF
    ↓
MinerU / magic-pdf
    ├── 提取正文
    ├── 识别页面布局
    ├── 提取表格
    ├── 提取图片
    └── 生成 Markdown / JSON 等产物
    ↓
Qwen-VL 多模态增强（设计口径）
    ├── 图表理解
    ├── 图片描述
    └── 表格内容增强
    ↓
blocks.jsonl / multimodal.jsonl
    ↓
文本提取与标准化
    ↓
分块
    ├── v1：Parent-Child
    └── v2：Parent-Child + Semantic Merge
    ↓
child_chunks.jsonl
    ↓
BGE Embedding
    ↓
Chroma 向量数据库
    ↓
检索、生成与 RAGAS 评测
```

PDF 解析解决的是“如何把非结构化文件变成机器可处理的文本与资源”；分块解决的是“如何把超长文本拆成适合检索、同时尽量保留语义的知识单元”。

---

## 3. 项目文档清单

配置文件声明了 5 份金融类 PDF：

1. `中金公司2025年中期报告.pdf`
2. `同仁堂研报.pdf`
3. `国电电力.pdf`
4. `润本股份.pdf`
5. `芯片发展.pdf`

相关配置位于：

```text
configs/baseline_config.yaml
configs/v2_semantic_merge_config.yaml
```

这 5 份文档覆盖公司中期报告、证券研报、行业研究和技术发展材料。文档中存在大量数字、财务指标、表格、图片和跨段落叙述，因此既需要较好的 PDF 版面解析，也需要合适的分块策略。

需要注意：当前仓库未保留可核实的 `data/raw` 原始 PDF 目录，本文中的文档清单来自配置、归档记录和分块产物。

---

## 4. 必须区分的三种状态

理解当前项目时，必须区分“配置声明”“当前代码可执行部分”和“已有归档产物”。

### 4.1 配置声明

`configs/baseline_config.yaml` 声明：

- PDF 解析器：MinerU；
- 解析输出：JSONL；
- 提取表格：开启；
- 提取图片：开启；
- 多模态模型：Qwen-VL；
- 图表处理：开启；
- 表格处理：开启。

这些配置反映项目原始设计和历史处理口径。

### 4.2 当前代码可执行部分

当前仓库实际存在并可以直接运行的是：

- 从 `multimodal.jsonl` 读取文本；
- v1 Parent-Child 分块；
- v2 Semantic Merge 分块；
- 分块结果落盘；
- 后续向量建库、检索与评测。

关键脚本：

```text
scripts/03_chunk_documents.py
scripts/03_chunk_documents_v2_semantic_merge.py
```

关键实现：

```text
src/chunking/parent_child_chunker.py
src/chunking/semantic_merge_chunker.py
```

### 4.3 已有归档产物

仓库已保存以下上游结果：

```text
data/processed/blocks/blocks.jsonl
data/processed/multimodal/multimodal.jsonl
data/processed/chunks/
data/processed/chunks_v2_semantic_merge/
```

这些文件说明项目过去已经完成 MinerU/magic-pdf 解析和数据整理，但当前仓库没有保存完整的上游执行代码。

### 4.4 当前缺少的上游实现

当前仓库未发现以下脚本或模块：

```text
scripts/01_parse_documents.py
scripts/02_multimodal_enhance.py
scripts/run_mineru_cli.py
src/parser/mineru_parser.py
```

也未发现现成的 Qwen-VL API 调用实现。

因此，当前实际可复现链路应表述为：

```text
已有 multimodal.jsonl → v1/v2 分块 → 建库 → 检索与评测
```

而不是：

```text
原始 PDF → 自动执行 MinerU → 自动执行 Qwen-VL → 分块
```

---

## 5. MinerU 解析阶段

### 5.1 MinerU 的作用

MinerU/magic-pdf 主要负责从复杂 PDF 中提取：

- 正文文本；
- 标题和段落；
- 页面布局信息；
- 表格；
- 图片；
- Markdown；
- 结构化 JSON。

金融 PDF 通常包含多栏排版、页眉页脚、图表、表格和密集数字。直接使用普通 PDF 文本提取容易出现阅读顺序错误、表格错位和图片信息丢失，因此项目选择 MinerU 作为解析工具。

### 5.2 项目配置

v1 配置中声明：

```yaml
parser:
  tool: "MinerU"
  executable_path: "D:/Mineru/MinerU.exe"
  output_format: "jsonl"
  extract_tables: true
  extract_images: true
```

不过，项目参考材料指出 `D:/Mineru/MinerU.exe` 是桌面程序，历史处理中实际更适合通过 `magic-pdf` 能力完成解析。因此，该路径更接近历史配置记录，而不是当前仓库中已经接通的 CLI 调用链。

### 5.3 归档记录

`data/processed/blocks/blocks.jsonl` 共 5 条文档记录。`parser_info` 中可以看到：

```text
parser: MinerU/magic-pdf
package: magic-pdf
source: manual_processed_blocks
has_model_json: true
has_content_list_json: true
has_markdown: true
has_middle_json: false
```

这些字段表明：

1. 文档曾使用 MinerU/magic-pdf 处理；
2. 每份文档存在 Markdown、内容列表 JSON 和模型 JSON；
3. 当前 `blocks.jsonl` 来自手工整理后的解析目录；
4. 它不是当前仓库中的脚本现场生成的产物。

---

## 6. `blocks.jsonl` 的作用与结构

### 6.1 文件位置

```text
data/processed/blocks/blocks.jsonl
```

该文件共 5 条记录，每条对应一份 PDF。

### 6.2 顶层字段

当前记录主要包含：

| 字段 | 作用 |
|---|---|
| `document_name` | 文档名称 |
| `source_path` | 原始文档路径记录 |
| `output_dir` | MinerU 解析产物目录 |
| `parsed_data` | 正文及解析结果封装 |
| `parser_info` | 解析器与产物状态信息 |

### 6.3 当前实际数据形态

虽然分块类兼容 block 列表，但当前归档里的 `parsed_data` 实际主要是字典形式，而不是逐 block 数组。

可以抽象为：

```json
{
  "document_name": "某文档.pdf",
  "source_path": "...",
  "output_dir": "...",
  "parsed_data": {
    "text": "整篇文档的文本内容"
  },
  "parser_info": {
    "parser": "MinerU/magic-pdf",
    "source": "manual_processed_blocks"
  }
}
```

因此，当前 `blocks.jsonl` 更接近“文档级解析结果索引与正文封装”，不是每一行代表一个页面 block。

---

## 7. 多模态增强阶段

### 7.1 设计目标

配置中声明使用 Qwen-VL 对图表和表格进行多模态增强：

```yaml
multimodal:
  model: "qwen-vl"
  process_charts: true
  process_tables: true
  api_key_env: "DASHSCOPE_API_KEY"
```

理论目标是把图片和图表中无法直接进入文本检索的信息转换为描述，例如：

```text
图中显示，公司营业收入从 2022 年的 X 亿元增长至 2024 年的 Y 亿元，整体呈上升趋势。
```

这些描述可被插入正文，随后与普通文本一起分块和向量化。

### 7.2 当前仓库状态

当前仓库没有发现 Qwen-VL 调用脚本，因此无法只依赖当前代码重新执行多模态增强。

`ParentChildChunker` 支持消费一种名为 `multimodal_enhancements` 的增强结构；如果某个 block 中存在增强描述，会把 `description` 拼接到正文。但这只是下游兼容能力，不是多模态模型调用实现。

### 7.3 图片归档

v1 的分块目录中实际保留了图片和 `images_manifest.jsonl`，5 份文档合计约 262 张图片。这说明历史 PDF 解析阶段确实产生过图片资源。

但需要区分：

- 图片文件被提取和归档：可以确认；
- 当前仓库可重新调用 Qwen-VL 生成图片描述：不能确认；
- `multimodal.jsonl` 中每幅图片均存在独立增强描述：当前数据结构中不能完整确认。

---

## 8. `multimodal.jsonl` 的作用与结构

### 8.1 文件位置

```text
data/processed/multimodal/multimodal.jsonl
```

该文件同样共 5 条记录，每条对应一份文档。

### 8.2 在当前流程中的真实作用

v1 和 v2 分块脚本都直接读取该文件：

```text
multimodal.jsonl → 提取 parsed_data.text → 分块
```

也就是说，它是当前仓库能够直接复现的分块起点。

### 8.3 文本提取规则

分块脚本兼容两种输入形态。

#### 情况一：`parsed_data` 是字典

直接读取：

```python
parsed_data["text"]
```

当前仓库的实际归档主要属于这种情况。

#### 情况二：`parsed_data` 是 block 列表

依次提取每个 block 的：

- `text`；
- `multimodal_enhancements.description`。

随后将所有内容按顺序拼接为整篇文档文本。

### 8.4 为什么先汇总整文再切分

分块阶段没有直接依赖原始 PDF 页码或坐标，而是针对清洗后的整文文本统一执行。这样实现简单，并能避免不同 PDF 解析格式影响分块器。

代价是：

- 标题层级信息可能减弱；
- 页面和版面边界没有直接参与切分；
- 表格结构可能被线性化；
- 图片与正文的精确位置关系可能丢失。

---

## 9. v1 Parent-Child 分块

### 9.1 为什么使用 Parent-Child

单一 chunk 大小时通常存在矛盾：

- Chunk 太短：检索精确，但语义不完整；
- Chunk 太长：信息完整，但容易混入噪声，向量语义也可能被稀释。

Parent-Child 策略同时保留两种粒度：

- Parent：较长，保存完整上下文；
- Child：较短，用于精细检索。

当前 v1 实际只将 child 写入向量库，但 parent-child 关系为后续 parent expansion 保留了基础。

### 9.2 参数

配置位于 `configs/baseline_config.yaml`：

| 层级 | 最小长度 | 最大长度 | Overlap |
|---|---:|---:|---:|
| Parent | 800 | 1000 | 50 |
| Child | 200 | 300 | 30 |

这里的长度单位是 jieba token，不是字符数或模型 tokenizer token。

### 9.3 Jieba Tokenization

代码使用：

```python
list(jieba.cut(text))
```

例如：

```text
公司营业收入同比增长
```

可能被切成：

```text
公司 / 营业收入 / 同比 / 增长
```

分块完成后再把 token 拼回文本。

优点：

- 更符合中文词语边界；
- 比按字符硬切更自然；
- 实现简单且速度快。

局限：

- 与 BGE 或 DeepSeek 的真实 tokenizer 不完全一致；
- 专业金融术语的分词质量依赖 jieba 词典；
- 拼接后标点与空格形式可能受实现影响。

### 9.4 Parent 切分过程

假设一篇文档共有 2500 个 jieba tokens：

```text
整篇文档
    ↓
Parent 1：约 1000 tokens
Parent 2：约 1000 tokens，与 Parent 1 重叠 50
Parent 3：剩余内容
```

每个 parent 记录：

- `chunk_id`；
- `document_name`；
- `chunk_type=parent`；
- `text`；
- `metadata`；
- `start_pos`；
- `end_pos`。

### 9.5 Child 切分过程

随后在每个 parent 内继续切 child：

```text
Parent 1
    ├── Child 1：约 300 tokens
    ├── Child 2：约 300 tokens，与 Child 1 重叠 30
    ├── Child 3：约 300 tokens，与 Child 2 重叠 30
    └── Child 4：尾部内容
```

每个 child 都记录所属 `parent_id`。

### 9.6 Overlap 的作用

如果完全无重叠地切分：

```text
Chunk A：……营业收入为 100 亿元，
Chunk B：同比增长 20%，主要原因是……
```

单独命中 Chunk A 时，会缺失同比增速；命中 Chunk B 时，可能缺失指标主体。

加入 overlap 后，相邻块会共享部分边界内容，从而降低语义在切点处完全断开的概率。

代码中的推进逻辑可概括为：

```text
下一块起点 = 当前块终点 - overlap
```

### 9.7 尾块处理

如果剩余 tokens 少于 `min_size`，代码不会单独生成一个过短尾块，而是将剩余内容并入当前块。

例如 child 参数为 200–300，而切到最后只剩 80 tokens：

```text
不生成独立 80-token child
而是并入前一个 child
```

这意味着个别实际 chunk 可能略微超过配置的 `max_size`。这是避免信息量过小碎片的一种折中。

### 9.8 Metadata

分块脚本会加入以下文档元数据：

| 字段 | 说明 |
|---|---|
| `source_path` | 原始 PDF 路径记录 |
| `mineru_output_dir` | MinerU 产物目录 |
| `image_count` | 文档图片数量 |
| `has_images` | 是否包含图片 |
| `has_multimodal` | 是否检测到多模态增强痕迹 |

Child 会继承 parent 的 metadata，并通过 `parent_id` 关联 parent。

### 9.9 v1 输出结构

输出根目录：

```text
data/processed/chunks/
```

总体文件：

```text
data/processed/chunks/chunks.jsonl
```

每份文档目录：

```text
<文档名>/
├── parent_chunks.jsonl
├── child_chunks.jsonl
├── images_manifest.jsonl
└── images/
```

### 9.10 Chunk 记录示意

Parent：

```json
{
  "chunk_id": "doc_parent_0001",
  "document_name": "某文档.pdf",
  "chunk_type": "parent",
  "parent_id": null,
  "text": "较长的父块文本",
  "metadata": {},
  "start_pos": 0,
  "end_pos": 1000
}
```

Child：

```json
{
  "chunk_id": "doc_parent_0001_child_0001",
  "document_name": "某文档.pdf",
  "chunk_type": "child",
  "parent_id": "doc_parent_0001",
  "text": "用于向量检索的子块文本",
  "metadata": {},
  "start_pos": 0,
  "end_pos": 300
}
```

---

## 10. v1 实际分块统计

| 文档 | Parent | Child |
|---|---:|---:|
| 中金公司2025年中期报告 | 143 | 429 |
| 同仁堂研报 | 23 | 72 |
| 国电电力 | 10 | 30 |
| 润本股份 | 7 | 22 |
| 芯片发展 | 15 | 45 |
| **合计** | **198** | **598** |

从统计可以看到，中金公司中期报告占据绝大多数 chunks，说明其篇幅远大于其他 4 份文档。后续向量检索如果不做文档多样性控制，较长文档也更容易占据候选空间。

v1 最终向量库只使用 598 个 child，198 个 parent 主要作为上下文关联信息保留。

---

## 11. v1 分块的优点与问题

### 11.1 优点

1. 实现简单，执行稳定；
2. 中文采用 jieba 分词，比单纯字符切分自然；
3. Parent 保存长上下文，Child 提供细粒度检索；
4. Overlap 降低切点处信息完全断裂的风险；
5. 尾块合并避免大量极短碎片；
6. 输出结构和 metadata 清晰，便于追溯来源。

### 11.2 问题

1. 切分依据主要是长度，不理解标题、段落和章节；
2. 一段完整论述仍可能被拆到两个 child；
3. 表格标题、数字和解释可能分离；
4. Overlap 会增加重复内容和冗余向量；
5. 当前检索主流程只使用 child，没有自动展开 parent；
6. 长文档拥有更多 child，可能影响不同文档之间的检索平衡。

这些问题是 v2 引入 semantic merge 的主要原因。

---

## 12. v2 Semantic Merge 分块

### 12.1 核心思想

v2 不推翻 v1，而是在 v1 初始 child 的基础上增加一步：

```text
同一 Parent 内
对相邻 Child 计算语义相似度
满足条件则合并
```

它试图在以下两点间取得平衡：

- 保留 child 的检索粒度；
- 恢复被固定长度切断的连续语义。

### 12.2 为什么只在同一 Parent 内合并

v2 不跨 parent 合并：

```text
允许：Parent A 的 Child A1 + Child A2
禁止：Parent A 的最后一个 Child + Parent B 的第一个 Child
```

原因：

1. Parent 本身已经形成较安全的长上下文边界；
2. 跨 parent 更容易混合不同章节；
3. 保持 parent 数量和边界不变，便于与 v1 公平对比；
4. 实验结果可以主要归因于 child semantic merge。

### 12.3 候选 Pair

对每个 parent 的 child 按顺序扫描：

```text
Child 1 ↔ Child 2
Child 2 ↔ Child 3
Child 3 ↔ Child 4
```

实现中维护一个 `buffer_chunk`，将其与下一个 child 组成候选 pair。如果合并成功，新的 merged chunk 会继续参与后续判断；如果不合并，则输出 buffer，并把下一个 child 设为新 buffer。

### 12.4 语义相似度

左右 child 使用 BGE 模型生成归一化 embedding：

```text
left_vector = BGE(left_text)
right_vector = BGE(right_text)
```

随后计算点积：

```text
similarity = left_vector · right_vector
```

因为 embedding 已归一化，所以该点积等价于 cosine similarity。

正式阈值：

```text
similarity_threshold = 0.85
```

该阈值较高，意味着只有语义非常接近的相邻 child 才会被合并。

### 12.5 长度规则

v2 配置：

| 参数 | 值 |
|---|---:|
| `similarity_threshold` | 0.85 |
| `min_merge_tokens` | 200 |
| `max_merge_tokens` | 600 |

主要逻辑：

```text
候选合并后长度 ≤ 600
并且
相似度 ≥ 0.85
```

另外，如果候选内容过短，算法可以优先合并，以避免产生信息量很小的碎片。

### 12.6 Overlap 去重

v1 相邻 child 有 30 token overlap，因此不能直接字符串拼接。

例如：

```text
左块：公司收入增长，主要得益于产品 A 销量提升
右块：产品 A 销量提升，同时海外市场快速扩张
```

简单拼接会重复“产品 A 销量提升”。

v2 根据左右块的位置计算重叠 token 数，只保留右块中的非重叠部分：

```text
合并后：公司收入增长，主要得益于产品 A 销量提升，同时海外市场快速扩张
```

### 12.7 Merged Chunk

实际合并后的块使用：

```text
chunk_type = child_merged
```

metadata 新增：

| 字段 | 说明 |
|---|---|
| `semantic_merged` | 是否经过语义合并 |
| `merge_source_ids` | 来源 child ID 列表 |
| `similarity_threshold` | 使用的相似度阈值 |
| `max_merge_tokens` | 最大合并长度 |

这些字段保证 merged chunk 可以追溯回原始 child。

### 12.8 Pair 记录

v2 还记录所有候选 pair，而不只记录实际成功合并的 pair。典型字段包括：

- 左右 chunk ID；
- similarity；
- candidate token 数；
- 是否 merged；
- 是否因最大长度被阻止。

这样可以分析：

- 阈值调低后会多合并多少块；
- 哪些 pair 语义相似但由于长度限制未合并；
- 某个检索退化样本是否与具体 merged chunk 有关。

---

## 13. v2 输出结构

输出根目录：

```text
data/processed/chunks_v2_semantic_merge/
```

总体文件：

```text
chunks.jsonl
chunk_summary.jsonl
```

每份文档目录：

```text
<文档名>/
├── parent_chunks.jsonl
├── child_chunks.jsonl
├── semantic_merge_pairs.jsonl
├── semantic_merge_candidates.jsonl
├── images_manifest.jsonl
└── images/
```

其中：

- `child_chunks.jsonl`：最终用于建库的 v2 child；
- `semantic_merge_pairs.jsonl`：候选 pair 的分析记录；
- `semantic_merge_candidates.jsonl`：达到候选条件的记录；
- `chunk_summary.jsonl`：按文档汇总 parent、child、融合次数等统计。

---

## 14. v2 实际分块统计

| 文档 | Parent | 最终 Child | 合并次数 | 候选 Pair |
|---|---:|---:|---:|---:|
| 中金公司2025年中期报告 | 143 | 352 | 77 | 286 |
| 同仁堂研报 | 23 | 55 | 17 | 49 |
| 国电电力 | 10 | 24 | 6 | 20 |
| 润本股份 | 7 | 16 | 6 | 15 |
| 芯片发展 | 15 | 33 | 12 | 30 |
| **合计** | **198** | **480** | **118** | **400** |

v1/v2 对比：

| 项目 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| Parent | 198 | 198 | 0 |
| Child | 598 | 480 | -118 |
| Child 减少比例 | 0% | 19.73% | 减少 |
| Child token 中位数 | 约 300 | 460 | 增大 |
| Child token 最大值 | 约 300+ | 570 | 未超过 600 |

每次合并都会让最终 child 数量减少 1。v2 共合并 118 次，因此正好从 598 降到 480。

---

## 15. 为什么正式阈值选择 0.85

项目分析了以下候选阈值：

```text
0.65、0.70、0.75、0.80、0.85
```

阈值越低：

- 合并数量越多；
- chunk 越长；
- 向量数量越少；
- 连续上下文更完整；
- 但不同子主题混合的风险越高。

例如，阈值 0.70 会把 child 压缩到约 404 个，减少约 32.44%，合并力度较大。正式版采用 0.85，最终保留 480 个 child，只减少 19.73%，属于保守方案。

正式 merged pair 的相似度分布约为：

| 统计项 | 相似度 |
|---|---:|
| 最低 | 0.8507 |
| 中位数 | 0.8977 |
| 最高 | 0.9797 |

这说明实际被合并的大多是高相似相邻内容。

---

## 16. v1 与 v2 分块方式对比

| 维度 | v1 Parent-Child | v2 Semantic Merge |
|---|---|---|
| 初始 Parent | 800–1000 token | 与 v1 相同 |
| 初始 Child | 200–300 token | 与 v1 相同 |
| Overlap | Parent 50，Child 30 | 初始分块与 v1 相同 |
| 语义判断 | 无 | BGE cosine similarity |
| 合并范围 | 无 | 同 Parent 内相邻 Child |
| 合并阈值 | 无 | 0.85 |
| 最大 Child | 尾块可能略超 300 | 合并后不超过 600 |
| Parent 数 | 198 | 198 |
| Child 数 | 598 | 480 |
| 特点 | 粒度细但容易碎片化 | 语义更完整但可能稀释精确词 |

---

## 17. 分块对检索结果的影响

分块并不是单纯的数据预处理，其结果会直接改变向量检索。

### 17.1 v1 的检索特点

- 每个 child 较短；
- 精确关键词较集中；
- 但一个完整答案可能分布在两个 child；
- Top-3 有时只命中局部证据；
- Overlap 可能使相似块重复占用 Top-K。

### 17.2 v2 的检索特点

- 每个 child 更长、语义更完整；
- 相邻证据更可能同时返回；
- 向量数量减少；
- 文档命中率从 94% 提升到 98%；
- RAGAS `answer_relevancy` 和 `context_precision` 明显提高；
- 但部分精确事实题会因更长文本而发生关键词稀释或排序变化。

### 17.3 关键认识

Chunk 不是越短越好，也不是越长越好。理想的 chunk 应满足：

1. 能独立表达一个较完整的事实或语义单元；
2. 不混入过多无关主题；
3. 保留来源和上下文关系；
4. 能被 embedding 模型稳定表示；
5. 适合后续 Top-K 和生成模型上下文窗口。

---

## 18. 图片与分块产物的注意事项

v1 分块目录中存在约 262 张复制后的图片及 manifest，说明 v1 执行时成功从 MinerU 输出目录收集了图片。

v2 当前图片 manifest 统计与 v1 不完全一致。该问题不属于 semantic merge 算法本身，而更可能与 `multimodal.jsonl` 中记录的 `output_dir`、源图片目录状态或脚本扫描路径有关。

因此，在将 v2 用作完整多模态版本前，建议额外核查：

1. `output_dir` 是否指向真实 MinerU 产物目录；
2. 目录中是否仍有 `.jpg`、`.png` 等图片；
3. v1/v2 是否使用同一图片来源；
4. 图片 manifest 是否需要直接从 v1 复制或统一重建；
5. 图片描述是否真正进入 `parsed_data.text`。

目前向量建库主要使用文本 child，因此图片文件缺失不一定阻止当前 dense RAG 运行，但会影响项目对“多模态 RAG”的完整表述和后续图表问答能力。

---

## 19. 如何运行分块

### 19.1 当前可复现起点

确认以下文件存在：

```text
data/processed/multimodal/multimodal.jsonl
```

当前仓库的 v1/v2 分块都从该文件开始。

### 19.2 运行 v1 分块

```bash
python scripts/03_chunk_documents.py
```

预期输出：

```text
data/processed/chunks/
```

重点检查：

- Parent 是否为 198；
- Child 是否为 598；
- 每份文档目录是否生成；
- `images_manifest.jsonl` 是否包含正确记录。

### 19.3 运行 v2 分块

v2 会加载本地 BGE 模型计算相邻 child 相似度，因此比 v1 更耗时。

```bash
python scripts/03_chunk_documents_v2_semantic_merge.py
```

预期输出：

```text
data/processed/chunks_v2_semantic_merge/
```

重点检查：

- Parent 是否仍为 198；
- Child 是否约为 480；
- 合并次数是否为 118；
- 是否生成 pair 和 candidate 文件；
- 最大 merged chunk 是否不超过 600 token。

### 19.4 阈值分析

```bash
python scripts/02_analyze_semantic_merge_thresholds.py
```

用于比较不同阈值下的：

- Child 数量；
- 合并次数；
- Chunk 长度；
- 压缩比例；
- 候选相似度分布。

### 19.5 后续建库

v1：

```bash
python scripts/04_build_vectorstore.py
```

v2：

```bash
python scripts/04_build_vectorstore_v2_semantic_merge.py
```

建库脚本只使用最终 child chunks，不会把 parent 全部写入 Chroma。

---

## 20. 从原始 PDF 完整复现还需要补什么

如果希望从原始 PDF 一键重跑，需要新增或恢复以下能力。

### 20.1 原始文件管理

建议恢复：

```text
data/raw/
```

并对 5 份 PDF 做存在性、文件哈希和版本记录。

### 20.2 MinerU CLI 封装

需要实现一个解析脚本，例如：

```text
scripts/01_parse_documents.py
```

职责包括：

1. 读取配置中的文档清单；
2. 调用 `magic-pdf` 或当前 MinerU 官方 CLI；
3. 校验解析是否成功；
4. 统一收集 Markdown、content list、model JSON 和图片；
5. 生成标准化 `blocks.jsonl`；
6. 记录解析版本、命令和异常。

### 20.3 多模态增强实现

需要实现：

```text
scripts/02_multimodal_enhance.py
```

职责包括：

1. 筛选图表、图片和复杂表格；
2. 调用 Qwen-VL 或其他视觉模型；
3. 保存图片描述与模型信息；
4. 将描述按位置关联回正文；
5. 生成可复现的 `multimodal.jsonl`；
6. 对 API 失败、空描述和重复图片进行处理。

### 20.4 标准化数据 Schema

建议明确区分：

- 文档级记录；
- 页面级记录；
- Block 级记录；
- 图片资源；
- 表格资源；
- 多模态增强记录。

避免 `parsed_data` 有时是字典、有时是列表，使下游需要依赖兼容分支。

### 20.5 解析质量检查

建议增加自动检查：

- 文本是否为空；
- 页数是否合理；
- 标题顺序是否异常；
- 表格是否丢列；
- 图片数量是否突变；
- 是否出现大量乱码；
- 页眉页脚是否重复；
- 解析前后文档数量是否一致。

---

## 21. 后续分块优化建议

### 21.1 利用标题与段落边界

当前主要按 token 长度切分。后续可先按 Markdown 标题、段落和列表分割，再在超长段内做 token 切分。

推荐顺序：

```text
文档
→ 标题章节
→ 段落/表格
→ 超长单元按 token 切分
→ 必要时语义合并
```

### 21.2 表格专用 Chunk

金融问题经常查询表格数字。建议表格保留：

- 表名；
- 行列标题；
- 单位；
- 时间范围；
- 来源页；
- Markdown 或结构化表示。

避免把表格简单线性化后与正文混在同一个 chunk。

### 21.3 Parent Expansion

继续使用 child 做检索，但命中后根据 `parent_id` 展开 parent 或相邻 child，并进行去重与长度控制。

这样可以兼顾：

- Child 的精确检索；
- Parent 的完整上下文。

### 21.4 自适应 Chunk

不同内容适合不同大小：

- 财务数字和表格：较短 chunk；
- 业务分析和趋势论述：较长 chunk；
- 跨段连续解释：semantic merge；
- 标题与短结论：可与后续段落组合。

### 21.5 防止长文档主导向量库

中金公司报告占 429 个 v1 child，远多于其他文档。后续可考虑：

- 检索时增加文档多样性；
- 每个文档限制候选数量；
- 使用 MMR；
- 对重复章节去重；
- 按文档或章节构建分层索引。

### 21.6 完善 Chunk 质量指标

除统计数量和长度外，还可增加：

- 标题保留率；
- 过短块比例；
- 重复率；
- 表格完整率；
- 跨页断裂率；
- 语义一致性；
- 每个 chunk 的主题数量；
- Chunk 对测试集 ground truth 的覆盖率。

---

## 22. 汇报时的推荐讲解顺序

可以按照以下顺序讲解本项目的 PDF 解析和分块：

1. **先讲位置**：解析与分块是 RAG 的数据入口，决定后续能检索到什么。
2. **讲数据来源**：5 份金融 PDF，历史上使用 MinerU/magic-pdf 解析。
3. **讲上游产物**：正文、Markdown、JSON 和图片被整理进 `blocks.jsonl`。
4. **讲多模态设计**：配置声明 Qwen-VL 处理图表与表格，但当前仓库缺少其执行脚本。
5. **讲当前真实起点**：v1/v2 都从 `multimodal.jsonl` 的整文文本开始。
6. **讲 v1**：先切 800–1000 token parent，再切 200–300 token child，加入 overlap。
7. **讲 v1 结果**：198 个 parent、598 个 child。
8. **讲 v1 痛点**：按长度切分会把连续语义拆开。
9. **讲 v2**：同 parent 内相邻 child 使用 BGE 相似度判断，阈值 0.85，最大 600 token。
10. **讲 v2 结果**：parent 不变，child 降至 480，共执行 118 次合并。
11. **讲收益与代价**：上下文更完整，但少数精确问题可能被长文本稀释。
12. **讲复现边界**：当前能复现分块，不能仅靠仓库从原始 PDF 完整重跑 MinerU/Qwen-VL。

---

## 23. 常见问题

### 23.1 为什么 parent 不直接全部入库？

Parent 较长，向量容易混合多个主题，精确检索能力较弱。项目选择较短的 child 入库，同时保留 `parent_id` 供以后扩展。

### 23.2 为什么需要 overlap？

减少语义在固定切点处完全断裂的概率。但 overlap 也会产生重复，因此后续检索需要考虑去重。

### 23.3 v2 为什么不直接把 child 大小改成 600？

无条件使用 600-token child 会把所有内容都扩大。v2 只合并高相似相邻 child，试图让较长 chunk 仍保持主题一致。

### 23.4 阈值是不是越低越好？

不是。阈值越低，合并越激进，可能把不同子主题混入同一个 chunk，导致精确关键词被稀释。

### 23.5 v2 是否改变了 parent？

没有。v1 和 v2 都是 198 个 parent，v2 只改变 parent 内的 child 组织方式。

### 23.6 当前能否从 PDF 一键重跑？

不能。当前仓库缺少 MinerU 和 Qwen-VL 的上游执行脚本，但可以从已存在的 `multimodal.jsonl` 开始重新执行 v1/v2 分块。

### 23.7 图片是否进入了向量库？

当前向量库主要写入文本 child。图片本身不会直接作为图像向量进入 Chroma；只有转成文本描述并进入正文的信息，才会被当前 BGE 文本向量模型使用。

---

## 24. 总结

本项目的 PDF 解析与分块可以分成两个层次理解。

第一层是历史上游处理：

```text
PDF → MinerU/magic-pdf → 文本、Markdown、JSON、图片 → 多模态归档
```

项目中已有 `blocks.jsonl`、`multimodal.jsonl` 和图片等归档证据，但当前仓库没有保存完整的 MinerU 与 Qwen-VL 执行脚本，因此上游不能直接从头复现。

第二层是当前可执行分块：

```text
multimodal.jsonl
→ v1 Parent-Child
→ v2 Semantic Merge
→ child chunks
```

v1 使用固定长度的 Parent-Child 策略，生成 198 个 parent 和 598 个 child。它结构简单、粒度细，但容易产生语义碎片。

v2 保持 198 个 parent 不变，在同一 parent 内使用 BGE 对相邻 child 做语义相似度判断，以 0.85 为阈值、600 token 为最大合并长度，执行 118 次合并，将 child 数量降至 480。

因此，项目目前最准确的技术定位是：

> 上游 PDF 解析与多模态处理以归档产物形式存在；下游 v1/v2 分块具备可执行、可追溯和可对比能力，其中 v2 通过保守的语义合并改善了固定长度分块的碎片化问题。

---

## 25. 关键文件索引

| 内容 | 文件 |
|---|---|
| v1 配置 | `configs/baseline_config.yaml` |
| v2 配置 | `configs/v2_semantic_merge_config.yaml` |
| MinerU 解析归档 | `data/processed/blocks/blocks.jsonl` |
| 分块真实输入 | `data/processed/multimodal/multimodal.jsonl` |
| v1 分块脚本 | `scripts/03_chunk_documents.py` |
| v2 阈值分析 | `scripts/02_analyze_semantic_merge_thresholds.py` |
| v2 分块脚本 | `scripts/03_chunk_documents_v2_semantic_merge.py` |
| Parent-Child 实现 | `src/chunking/parent_child_chunker.py` |
| Semantic Merge 实现 | `src/chunking/semantic_merge_chunker.py` |
| v1 分块产物 | `data/processed/chunks/` |
| v2 分块产物 | `data/processed/chunks_v2_semantic_merge/` |
| v2 分块报告 | `reports/v2_semantic_merge/chunking_report.md` |
| 阈值消融报告 | `reports/v2_semantic_merge/threshold_ablation_report.md` |
| 分块与测试集说明 | `CHUNKING_AND_TESTSET_GUIDE.md` |
| 目录说明 | `DIRECTORY_GUIDE.md` |
