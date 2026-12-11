# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Preview summaries preserve provenance without reopening committed result rows."""

import hashlib
import json
from pathlib import Path

from datus.utils.artifact_preview import (
    cache_result_metadata,
    cache_verified_result_metadata,
    read_preview_file,
    result_metadata,
)


def test_cached_summary_skips_large_result_reads_and_invalidates_on_edit(tmp_path: Path, monkeypatch):
    result = tmp_path / "queries" / "sales.json"
    result.parent.mkdir()
    content = json.dumps({"row_count": 1, "rows": [{"value": 42}], "datasource_id": "ds1"})
    result.write_text(content)
    cache_result_metadata(result, content)
    read_bytes = Path.read_bytes

    def forbid_result_read(path, *args, **kwargs):
        if path == result:
            raise AssertionError("Preview reopened the full saved result")
        return read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", forbid_result_read)
    metadata = json.loads(read_preview_file(result, "queries/sales.json"))
    assert metadata["row_count"] == 1
    assert metadata["datasource_id"] == "ds1"
    assert "rows" not in metadata
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    result.write_text(json.dumps({"row_count": 0, "rows": [], "datasource_id": "ds1"}))
    assert json.loads(read_preview_file(result, "queries/sales.json"))["row_count"] == 0


def test_summary_is_idempotent_and_preserves_identity_when_only_rows_change():
    original = json.dumps({"row_count": 1, "rows": [{"value": 42}]})
    updated = json.dumps({"row_count": 1, "rows": [{"value": 43}]})
    summary = result_metadata(original)
    assert result_metadata(summary) == summary
    assert json.loads(summary)["result_revision"] != json.loads(result_metadata(updated))["result_revision"]


def test_only_result_json_is_projected(tmp_path: Path):
    path = tmp_path / "settings.json"
    content = '{"rows":["render dependency"]}'
    path.write_text(content)
    assert read_preview_file(path, "render/settings.json") == content
    assert read_preview_file(path, "queries/sales.params.json") == content


def test_superseded_query_cannot_publish_a_stale_summary(tmp_path):
    path = tmp_path / "queries" / "report.json"
    path.parent.mkdir()
    previous = '{"rows":[1]}'
    current = '{"rows":[2]}'
    path.write_text(current, encoding="utf-8")
    cache_verified_result_metadata(path, result_metadata(previous), hashlib.sha256(previous.encode()).hexdigest())
    assert not (tmp_path / ".datus" / "preview" / path.name).exists()
    assert read_preview_file(path, "queries/report.json") == result_metadata(current)
