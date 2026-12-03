"""Capture successful YAML mutations at the write boundary."""

import pytest

from datus.storage.semantic_model.artifact_file import atomic_write_bytes, semantic_artifact_lock
from datus.storage.semantic_model.turn_changes import SemanticModelTurnChanges, track_semantic_model_write


def _write(path, content):
    with semantic_artifact_lock(path, load_before_lock=False):
        atomic_write_bytes(path, content)


def test_preserves_text_and_uses_last_uninterrupted_sequence_of_writes(tmp_path):
    path = tmp_path / "subject/semantic_models/shop/nested/model.yml"
    a, b = SemanticModelTurnChanges(tmp_path), SemanticModelTurnChanges(tmp_path)
    _write(path, b"# original\r\n")
    with a.activate():
        _write(path, b"# first A\r\n")
        with b.activate():
            _write(path, b"# B\r\n")
        _write(path, b"# second A\r\n")
    assert a.changes() == [
        {
            "filePath": "subject/semantic_models/shop/nested/model.yml",
            "changeType": "modified",
            "oldText": "# B\r\n",
            "newText": "# second A\r\n",
        }
    ]
    assert b.changes()[0]["newText"] == "# B\r\n"
    assert b.changes()[0]["oldText"] == "# first A\r\n"


def test_ignores_rolled_back_failed_binary_and_unrelated_writes(tmp_path):
    root = tmp_path / "subject/semantic_models/shop"
    existing = root / "existing.yaml"
    transient = root / "transient.yml"
    _write(existing, b"\xff")
    tracker = SemanticModelTurnChanges(tmp_path)
    with tracker.activate():
        _write(existing, b"# previously unreadable\n")
        _write(tmp_path / "notes.yaml", b"# unrelated\n")
        _write(transient, b"")
        with semantic_artifact_lock(transient, load_before_lock=False), track_semantic_model_write(transient):
            transient.unlink()
        with pytest.raises(PermissionError), track_semantic_model_write(existing):
            raise PermissionError("write denied")

    assert tracker.changes() == []
