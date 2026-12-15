"""Decision manifest invariants apply to both local and embedded projects."""

import pytest
from pydantic import ValidationError

from datus.schemas.decision import DecisionManifest

PATH = "subject/semantic_models/stock/items.yml"
MODEL = {"datasource_id": "db-id", "path": PATH}
SAVED = {
    "kind": "decision",
    "name": "Stock",
    "description": "Review inventory",
    "slug": "stock",
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-02T00:00:00Z",
    "models": [MODEL],
    "datasource_ids": ["db-id"],
}


def test_round_trip():
    manifest = DecisionManifest.model_validate(SAVED)
    assert manifest.model_dump() == SAVED
    assert DecisionManifest.model_validate_json(manifest.model_dump_json()) == manifest


@pytest.mark.parametrize(
    "change",
    [
        {"models": []},
        {"models": [MODEL, MODEL]},
        {"models": [{**MODEL, "datasource_id": "different"}]},
        {"models": [{**MODEL, "path": "subject/semantic_models/stock/../other/items.yml"}]},
        {"datasource_ids": []},
        {"datasource_ids": ["db-id", "other"]},
        {"updated_at": None},
        {"modelPath": PATH},
        {"kind": "report"},
        {"slug": "../outside"},
    ],
)
def test_reject_invalid_bindings(change):
    with pytest.raises(ValidationError):
        DecisionManifest.model_validate({**SAVED, **change})
