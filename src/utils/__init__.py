"""通用工具入口"""
from pathlib import Path
from typing import Any, Dict

import yaml
from loguru import logger

from .jsonl_io import read_jsonl, write_jsonl


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Any = "configs/baseline_config.yaml") -> Dict[str, Any]:
    """加载YAML配置文件"""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_path(config: Dict[str, Any], path_key: str) -> Path:
    """根据配置中的paths字段获取项目内路径"""
    path = Path(config["paths"][path_key])
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def setup_logger():
    """返回项目统一日志器"""
    return logger
