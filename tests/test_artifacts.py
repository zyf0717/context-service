from __future__ import annotations

import json

from tests.artifacts import GENERATED_AT_GMT8_KEY
from tests.artifacts import write_json_artifact


def test_write_json_artifact_adds_gmt8_timestamp_for_object_payloads(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    artifact_path = write_json_artifact("artifact_helper", "object_payload", payload={"ok": True})
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert payload["ok"] is True
    assert payload[GENERATED_AT_GMT8_KEY].endswith("+08:00")


def test_write_json_artifact_leaves_list_payloads_unchanged(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    artifact_path = write_json_artifact("artifact_helper", "list_payload", payload=[{"ok": True}])
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))

    assert payload == [{"ok": True}]
