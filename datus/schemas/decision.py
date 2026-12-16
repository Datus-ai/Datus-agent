# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Persisted decision dependencies and sample input contracts."""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from datus.schemas.artifact_manifest import ArtifactManifestBase


def model_path(relative: str) -> Path:
    path = Path(relative)
    if (
        len(relative) > 1024
        or path.parts[:2] != ("subject", "semantic_models")
        or len(path.parts) < 4
        or ".." in path.parts
        or path.suffix not in {".yaml", ".yml"}
        or path.as_posix() != relative
    ):
        raise ValueError(
            "model_path must be the project-relative YAML file path, including the filename and extension. "
            "Copy the path you read under subject/semantic_models/<datasource>/ (e.g. "
            "subject/semantic_models/finance/portfolio.yml). A dataset name alone is not a file path."
        )
    return path


class DecisionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    datasource_id: str = Field(min_length=1, pattern=r"\S")
    path: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        model_path(value)
        return value


class DecisionManifest(ArtifactManifestBase):
    """A draft has no dependencies. Dosi currently runs one model on one connection."""

    kind: Literal["decision"]
    models: list[DecisionModel] = Field(max_length=1)

    @model_validator(mode="after")
    def validate_dependencies(self) -> "DecisionManifest":
        if self.models and len(self.datasource_ids) != 1:
            raise ValueError("A saved decision requires exactly one datasource ID.")
        if self.datasource_ids != [model.datasource_id for model in self.models]:
            raise ValueError("Decision model and datasource IDs disagree.")
        if bool(self.models) != bool(self.updated_at):
            raise ValueError("Only saved decisions have a model and update time.")
        return self


Scalar = StrictBool | StrictFloat | StrictInt | StrictStr


class Evaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    as_of: date
    params: dict[str, Scalar | None] = Field(default_factory=dict)
    keys: dict[str, Scalar | list[Scalar]] = Field(min_length=1)


class Preview(Evaluation):
    digest: str


class ParameterLabel(BaseModel):
    """A comparison describes the business quantity, e.g. a relative decline."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)
    label: str
    comparison: Literal["gt", "gte", "lt", "lte", "eq", "ne"] | None = None
    format: Literal["percent", "number"] = "number"
    unit: str | None = None
    advanced: bool = False

    @model_validator(mode="after")
    def validate_unit(self) -> "ParameterLabel":
        if self.format == "percent" and self.unit:
            raise ValueError("Percent already includes its unit. Omit unit.")
        return self


class DecisionLabels(BaseModel):
    """Localized presentation of a complete, ordered decision."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)
    names: dict[str, str]
    rules: dict[str, str]
    parameters: dict[str, ParameterLabel]
