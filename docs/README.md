# v1_baseline 产物归档（2026-08-06）

本目录归档今天完成的金融 RAG v1 baseline 关键产物，便于后续复现实验、对比和提交。

## 核心数据

- `data/test_dataset.jsonl`：新版 50 条真实用户问题测试集，已覆盖旧页码型测试集。
- `data/test_dataset_page_style_2026-08-06.jsonl`：旧版页码型测试集备份。
- `data/test_dataset_samples_review_2026-08-06.jsonl`：用户确认过的 10 条分难度样例。
- `data/processed/blocks/blocks.jsonl`：基于手动处理 MinerU blocks 汇总后的解析结果。
- `data/processed/multimodal/multimodal.jsonl`：当前多模态阶段输入/输出汇总。
- `data/processed/chunks/`：重新生成的 parent-child 分块结果，共 198 个 parent chunks、598 个 child chunks。
- `data/chroma_db/`：基于 598 个 child chunks 重建后的 Chroma 向量库。

## 评估输出

- `outputs/evaluation_rag_results.json`：50 题 RAG 查询结果。
- `outputs/evaluation_rag_results.jsonl`：pretty JSONL 版本 RAG 查询结果。
- `outputs/badcases.jsonl`：RAGAS badcase 输出。
- `outputs/evaluation_report.json`：RAGAS 评估报告 JSON。
- `outputs/evaluation_report.md`：RAGAS 可读评估报告。

## 本轮评估指标

- 平均分：0.4856
- context_recall：0.3655
- faithfulness：0.8705
- answer_relevancy：0.3597
- context_precision：0.3467
- badcase：28 / 50

## 关键脚本与代码

- `scripts/build_testset_confirmed.py`：生成新版 50 条测试集的脚本。
- `scripts/03_chunk_documents.py`：按 PDF 单独输出 parent/child chunks 和 images manifest。
- `scripts/04_build_vectorstore.py`：重建 Chroma 前清空旧集合，避免旧 chunk 残留。
- `scripts/07_evaluate.py`：读取 pretty JSONL 测试集并执行 RAGAS 评估。
- `src/utils/jsonl_io.py`：支持 pretty JSONL 读写。
- `src/evaluation/ragas_evaluator.py`：RAGAS NaN-safe 聚合和 badcase 分类。

## 注意事项

- 本轮评估中 DeepSeek/RAGAS 仍出现 `n > 1` 兼容提示，但评估流程最终完成并生成报告。
- 主要瓶颈是检索召回和精度偏低，faithfulness 已达标。
- 后续优化建议优先处理检索策略，而不是优先调生成模型。
