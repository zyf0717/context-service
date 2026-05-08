from __future__ import annotations

from dataclasses import asdict
from dataclasses import is_dataclass
from datetime import date
from datetime import datetime
import json
from pathlib import Path
from typing import Any
import uuid


def artifact_dir(*parts: str) -> Path:
    root = Path(__file__).resolve().parents[1] / "tmp" / "test_artifacts"
    path = root.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json_artifact(*parts: str, payload: Any) -> Path:
    path = artifact_dir(*parts[:-1]) / f"{parts[-1]}.json"
    path.write_text(json.dumps(_to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    return path


def write_text_artifact(*parts: str, content: str) -> Path:
    path = artifact_dir(*parts[:-1]) / f"{parts[-1]}.log"
    path.write_text(content, encoding="utf-8")
    return path


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {
            key: _to_jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return value
