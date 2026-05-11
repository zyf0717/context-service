from __future__ import annotations

from dataclasses import asdict
from dataclasses import is_dataclass
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import json
from pathlib import Path
from typing import Any
import uuid

GMT_PLUS_8 = timezone(timedelta(hours=8))
GENERATED_AT_GMT8_KEY = "generated_at_gmt8"


def artifact_dir(*parts: str) -> Path:
    root = Path(__file__).resolve().parents[1] / "tmp" / "test_artifacts"
    path = root.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json_artifact(*parts: str, payload: Any) -> Path:
    path = artifact_dir(*parts[:-1]) / f"{parts[-1]}.json"
    jsonable_payload = _to_jsonable(payload)
    path.write_text(
        json.dumps(_add_artifact_timestamp(jsonable_payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def write_text_artifact(*parts: str, content: str) -> Path:
    path = artifact_dir(*parts[:-1]) / f"{parts[-1]}.log"
    path.write_text(content, encoding="utf-8")
    return path


def _add_artifact_timestamp(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    if GENERATED_AT_GMT8_KEY in payload:
        return payload

    enriched_payload = dict(payload)
    enriched_payload[GENERATED_AT_GMT8_KEY] = datetime.now(GMT_PLUS_8).isoformat()
    return enriched_payload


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
