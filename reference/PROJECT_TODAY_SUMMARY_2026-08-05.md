# 今日项目总结报告（2026-08-05）

## 一、今日目标

围绕金融 RAG baseline 项目继续推进，核心要求是：

1. 严格按照 `docs/superpowers/specs` 目录下的设计方案执行 baseline。
2. 技术栈不随意更换：MinerU、Qwen-VL、BGE-large-zh-v1.5、Chroma、DeepSeek、RAGAS。
3. 解析 PDF、生成分块结果、构建真实测试集、做 RAGAS 四指标评估，并输出 badcase 错误类型。
4. JSONL 文件采用“每个字段换行”的可读格式。
5. 修正测试集问题：`ground_truth` 需要自然语言答案，不能是 PDF 原文碎片或裸数字堆砌；`contexts` 需要清洗为可读文本或 Markdown 表格。

## 二、今日已完成事项

### 1. 确认 baseline 设计约束

已根据项目设计方案确认 baseline 技术栈：

- PDF 解析：MinerU / magic-pdf
- 图文增强：Qwen-VL
- 向量模型：BGE-large-zh-v1.5
- 向量库：Chroma
- 生成模型：DeepSeek
- 评估框架：RAGAS
- 分块策略：Parent-Child chunking
- 输出格式：pretty JSONL，每条记录多行缩进

### 2. 增强 JSONL 读写能力

已新增/使用多行 JSONL 读写工具，支持项目当前的 pretty JSONL 格式，避免普通逐行读取 JSONL 时失败。

相关文件：

- `src/utils/jsonl_io.py`
- `src/utils/__init__.py`

### 3. 修正分块输出逻辑

已将分块逻辑调整为“先按每个 PDF 单独分块”，并为每个 PDF 生成独立目录。

输出结构包括：

- `data/processed/chunks/chunks.jsonl`
- `data/processed/chunks/<document_name>/parent_chunks.jsonl`
- `data/processed/chunks/<document_name>/child_chunks.jsonl`
- `data/processed/chunks/<document_name>/images_manifest.jsonl`

如果 MinerU 解析结果中存在图片，后续会复制到对应 PDF 的 `images` 目录。

相关文件：

- `scripts/03_chunk_documents.py`

### 4. 重新构建真实测试集逻辑

之前测试集的问题是：`ground_truth` 直接粘贴了 PDF 原文片段，存在大量裸数字、表格碎片、页脚噪音，不适合 RAGAS 评估。

已调整测试集构建方向：

- 覆盖每个 PDF。
- 从真实 chunk 中抽取证据。
- 问题类型覆盖：事实查询、表格检索、数值计算、趋势判断、对比分析。
- `ground_truth` 必须能被 `contexts` 支撑。

相关文件：

- `scripts/05_build_testset.py`
- `data/test_dataset.jsonl`

### 5. 今日重点：按规则改写测试集 JSONL

根据最新要求，已对 `data/test_dataset.jsonl` 的 50 条测试样本完成清洗和改写。

执行规则：

1. 保留 `metadata`、`id`、`question` 不变。
2. 只修改 `ground_truth` 和 `contexts`。
3. `ground_truth` 改为自然语言概括，不再粘贴裸数字堆砌。
4. 答案覆盖问题涉及的全部关键信息。
5. `contexts` 中的孤立数字行、碎片表格和页脚噪音已清洗。
6. 可表格化的信息已整理为 Markdown 表格。
7. 事实查询类答案控制在较短自然语言范围内。
8. 趋势判断类答案包含变化方向、幅度和原因。

已验证：

- `data/test_dataset.jsonl` 共 50 条记录。
- 多行 JSONL 可以正常解析。
- 每条记录保留原始结构。
- `ground_truth` 不再包含内部换行碎片。
- `contexts` 为可读文本或 Markdown 表格。

## 三、今日发现的重要问题

### 1. 之前解析结果很可能不是完整 MinerU 产物

从历史报告和日志看，之前项目中曾使用 PyMuPDF / PyPDF 临时解析方案。

证据包括：

- 旧报告中明确写过“PyMuPDF 临时方案”。
- 日志中出现 PyPDF/PyMuPDF 读取 PDF 的记录。
- 原有 `blocks.jsonl` 缺少 MinerU 典型产物信息，例如 middle/model/content JSON。
- 旧解析输出中没有可靠图片目录。

因此，用户之前的怀疑是合理的：旧结果不能完全视为真实 MinerU baseline 输出。

### 2. `D:/Mineru/MinerU.exe` 是桌面程序，不是 CLI 解析器

已确认：

- `D:/Mineru/MinerU.exe` 会启动 Electron 桌面应用。
- 它不适合作为命令行 PDF 解析工具。
- 当前项目应通过 Python 包 `magic-pdf` 调用 MinerU 能力。

### 3. MinerU / magic-pdf 仍有依赖阻塞

当前真实 MinerU 解析流程已经能进入模型推理，并且曾经成功导出过部分图片。

已解决过的依赖问题：

- Python 3.9 类型标注兼容问题。
- `pycocotools` 缺失。
- `doclayout_yolo` 权重缺失。
- OCR 检测/识别权重缺失。
- `layoutlmv3` 在 Windows 上依赖 `detectron2` 的问题，已改用 `doclayout_yolo`。

当前未完成阻塞：

- `hantian/layoutreader` 模型未完整下载到本地。
- MinerU 在页面处理阶段尝试加载 layoutreader，在线下载失败。
- 因此完整 MinerU smoke parse 尚未跑通。

## 四、当前项目关键文件状态

### 配置文件

- `configs/baseline_config.yaml`
  - 已记录 MinerU 配置路径。
  - 实际解析仍应通过 `magic-pdf` 调用。

- `C:\Users\zengyawen\magic-pdf.json`
  - 已配置模型目录和 CPU 模式。
  - 已禁用 formula/table，降低额外模型依赖。
  - 已选择 `doclayout_yolo` 作为 layout 模型。

### 解析相关

- `src/parser/mineru_parser.py`
  - 已改为通过 `scripts/run_mineru_cli.py` 调用 `magic-pdf`。
  - 会记录 `parser_info`，用于证明是否真实使用 MinerU。

- `scripts/run_mineru_cli.py`
  - Python 3.9 兼容运行器。
  - 会给 `magic_pdf.tools.cli` 和 `magic_pdf.tools.common` 动态补 `from __future__ import annotations`。

### 分块与测试集

- `scripts/03_chunk_documents.py`
  - 已支持每个 PDF 单独分块和图片 manifest。

- `scripts/05_build_testset.py`
  - 已支持基于真实 chunk 构建测试集。

- `data/test_dataset.jsonl`
  - 今日已完成 50 条测试样本的自然语言化和 contexts 清洗。

### 评估相关

- `src/evaluation/ragas_evaluator.py`
  - 已处理 RAGAS 指标 NaN 问题。
  - 已支持 badcase 分类。

- `scripts/07_evaluate.py`
  - 已支持 pretty JSONL 读取。
  - 输出评估结果和 badcases。

### 向量库相关

- `src/vectorstore/chroma_store.py`
  - Chroma 写入已改为 `upsert`，便于重复运行。

- `src/rag/retriever.py`
  - 已修正 Chroma distance 越小越相关的过滤逻辑。

## 五、明天建议继续步骤

### Step 1：先确认测试集质量

建议先抽查 `data/test_dataset.jsonl`：

```bash
python - <<'PY'
import json
from pathlib import Path
path = Path('data/test_dataset.jsonl')
text = path.read_text(encoding='utf-8').strip()
dec = json.JSONDecoder()
pos = 0
items = []
while pos < len(text):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        break
    obj, end = dec.raw_decode(text, pos)
    items.append(obj)
    pos = end
print(len(items))
for item in items[:3]:
    print(item['id'], item['question'])
    print(item['ground_truth'])
    print(item['contexts'][0][:200])
PY
```

目标：确认 50 条测试样本均可读，且 `ground_truth` / `contexts` 符合评估要求。

### Step 2：继续解决 MinerU layoutreader 阻塞

当前最重要的技术阻塞是 `hantian/layoutreader` 模型。

建议路径：

1. 下载或补齐 `hantian/layoutreader` 本地模型。
2. 放到 MinerU 默认查找路径：

```text
C:\Users\zengyawen\.cache\modelscope\hub\ppaanngggg\layoutreader
```

3. 或者在 `C:\Users\zengyawen\magic-pdf.json` 中设置：

```json
"layoutreader-model-dir": "本地layoutreader模型目录"
```

4. 确认目录中至少包含模型配置和权重文件，例如：

```text
config.json
model.safetensors 或 pytorch_model.bin
```

### Step 3：重新跑 MinerU smoke parse

建议先用小 PDF 验证，不要直接全量跑。

命令：

```bash
python scripts/run_mineru_cli.py -p "data/raw/润本股份.pdf" -o data/processed/mineru_smoke -m auto
```

成功标准：

- 生成 Markdown 文件。
- 生成 `_middle.json`。
- 生成 `_model.json`。
- 生成 `_content_list.json`。
- 生成 `images/` 目录或确认无图。
- 日志中不再出现 layoutreader 在线下载失败。

### Step 4：重新跑真实 MinerU 全量解析

smoke parse 成功后，再跑：

```bash
python scripts/01_parse_documents.py
```

随后检查：

- `data/processed/blocks/blocks.jsonl`
- 每条记录中的 `parser_info`
- `parser_info.parser` 是否为 `MinerU/magic-pdf`
- 是否包含 `has_middle_json`、`has_model_json`、`has_content_list_json`、`image_count`

### Step 5：重新跑完整 baseline 流水线

建议顺序：

```bash
python scripts/02_multimodal_enhance.py
python scripts/03_chunk_documents.py
python scripts/05_build_testset.py
python scripts/04_build_vectorstore.py
python scripts/07_evaluate.py
```

注意：

- 如果重新运行 `scripts/05_build_testset.py`，可能覆盖今日手工清洗过的 `data/test_dataset.jsonl`。
- 如果明天要保留今日清洗版本，建议先备份：

```bash
cp data/test_dataset.jsonl data/test_dataset_cleaned_2026-08-05.jsonl
```

### Step 6：生成最终评估结果

最终需要输出：

- RAGAS 四指标：
  - `context_recall`
  - `faithfulness`
  - `answer_relevancy`
  - `context_precision`

- badcase 文件：
  - `outputs/badcases.jsonl`

- 评估报告：
  - `outputs/evaluation_report.json`
  - `outputs/evaluation_report.md`

## 六、明天重点注意事项

1. 不要再把 PyPDF/PyMuPDF 结果当作 MinerU 结果。
2. 必须先跑通 MinerU smoke parse，再跑全量 pipeline。
3. 重新构建测试集前，先备份今日清洗版 `data/test_dataset.jsonl`。
4. 如果 RAGAS 继续出现 NaN，要检查是否是样本答案、contexts 或 DeepSeek 多生成参数导致。
5. 如果 DeepSeek 报 `n > 1` 不支持，可以继续使用当前 NaN-safe 聚合逻辑，但报告中要如实说明。
6. 每次输出 JSONL 都保持 pretty 格式，方便人工检查。

## 七、明日推荐执行顺序简版

```text
1. 备份 data/test_dataset.jsonl
2. 补齐 hantian/layoutreader 本地模型
3. 跑 MinerU smoke parse
4. 确认 MinerU 输出 Markdown / JSON / images
5. 跑 scripts/01_parse_documents.py
6. 跑 scripts/02_multimodal_enhance.py
7. 跑 scripts/03_chunk_documents.py
8. 根据需要决定是否重建 testset
9. 跑 scripts/04_build_vectorstore.py
10. 跑 scripts/07_evaluate.py
11. 检查 RAGAS 四指标和 badcases
```

## 八、当前一句话状态

测试集已经按自然语言答案和可读 contexts 清洗完成；下一步应优先解决 MinerU 的 `hantian/layoutreader` 本地模型问题，跑通真实 MinerU smoke parse 后再全量重跑 baseline 和 RAGAS 评估。
