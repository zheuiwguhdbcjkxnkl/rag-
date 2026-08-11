"""JSONL读写工具"""
import json
from pathlib import Path
from typing import Any, Iterable, List


def read_jsonl(file_path: Path) -> List[Any]:
    """读取标准或多行缩进JSONL文件"""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL文件不存在: {file_path}")

    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    items = []
    decoder = json.JSONDecoder()
    position = 0

    while position < len(content):
        while position < len(content) and content[position].isspace():
            position += 1

        if position >= len(content):
            break

        item, end_position = decoder.raw_decode(content, position)
        items.append(item)
        position = end_position

    return items


def write_jsonl(items: Iterable[Any], output_file: Path, pretty: bool = True):
    """写入JSONL文件，默认每个字段换行便于阅读"""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        for item in items:
            if pretty:
                f.write(json.dumps(item, ensure_ascii=False, indent=2))
                f.write("\n")
            else:
                f.write(json.dumps(item, ensure_ascii=False))
                f.write("\n")
