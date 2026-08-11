"""生成 V5 固定结构化 Query 改写集"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.rag import StructuredQueryRewriter
from src.utils import get_path, load_config, read_jsonl, setup_logger, write_jsonl


def rewrite_item(rewriter, item, max_retries, logger):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            result = rewriter.rewrite(item["question"])
            return {
                "id": item["id"],
                "question": item["question"],
                **result,
                "rewrite_status": "success",
                "rewrite_error": "",
            }
        except Exception as exc:
            last_error = exc
            logger.warning(f"{item['id']} 第{attempt}次改写失败: {exc}")
            if attempt < max_retries:
                time.sleep(5 * attempt)
    return {
        "id": item["id"],
        "question": item["question"],
        "standalone_query": item["question"],
        "keyword_query": item["question"],
        "rewrite_validation": {"valid": False, "errors": [str(last_error)]},
        "rewrite_usage": {},
        "rewrite_status": "fallback",
        "rewrite_error": str(last_error),
    }


def validate_alignment(results, test_items):
    actual = [(item.get("id"), item.get("question")) for item in results]
    expected = [(item["id"], item["question"]) for item in test_items[:len(results)]]
    if actual != expected:
        raise ValueError("V5 改写断点与当前测试集不一致")


def main():
    logger = setup_logger()
    config = load_config("configs/v5_multi_query_config.yaml")
    test_items = read_jsonl(get_path(config, "test_dataset"))
    outputs_dir = get_path(config, "outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_file = outputs_dir / "v5_structured_queries.jsonl"
    results = read_jsonl(output_file) if output_file.exists() else []
    validate_alignment(results, test_items)

    rewrite_config = config["query_rewrite"]
    rewriter = StructuredQueryRewriter(
        model=rewrite_config["model"],
        temperature=rewrite_config["temperature"],
        max_tokens=rewrite_config["max_tokens"],
    )
    for index, item in enumerate(test_items[len(results):], start=len(results) + 1):
        logger.info(f"生成 V5 结构化 Query: {index}/{len(test_items)}")
        results.append(rewrite_item(
            rewriter,
            item,
            rewrite_config["max_retries"],
            logger,
        ))
        write_jsonl(results, output_file, pretty=True)

    validate_alignment(results, test_items)
    summary = {
        "total": len(results),
        "success_count": sum(item["rewrite_status"] == "success" for item in results),
        "fallback_count": sum(item["rewrite_status"] == "fallback" for item in results),
        "valid_count": sum(item["rewrite_validation"].get("valid", False) for item in results),
        "standalone_changed_count": sum(
            item["standalone_query"] != item["question"] for item in results
        ),
        "keyword_changed_count": sum(
            item["keyword_query"] != item["question"] for item in results
        ),
        "prompt_sha256": hashlib.sha256(
            StructuredQueryRewriter.SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "model": rewrite_config["model"],
        "temperature": rewrite_config["temperature"],
        "max_tokens": rewrite_config["max_tokens"],
    }
    (outputs_dir / "v5_structured_queries_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"V5 改写集完成: {summary}")


if __name__ == "__main__":
    main()
