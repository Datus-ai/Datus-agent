# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

from datus.tools.semantic_tools.dosi.model import split_metric_name


def query_metric_total(semantic, name: str) -> float:
    """Query by the catalog identifier. Dosi labels a single result with the short name."""
    result = semantic.query_metrics(metrics=[name])
    assert result.success == 1, result.error
    (row,) = result.result["data"]
    _, column = split_metric_name(name)
    return float(row[column])
