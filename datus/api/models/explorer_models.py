"""Data models for Explorer API endpoints."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

# ========== Catalog Models ==========


class DatabaseCatalogInfo(BaseModel):
    """Database catalog information."""

    name: str = Field(..., description="Database name")
    type: str = Field(..., description="Database type (snowflake, mysql, postgresql, starrocks)")
    uri: str = Field(..., description="Database connection URI")
    current: bool = Field(..., description="Whether this is the current database")
    catalog_name: Optional[str] = Field(None, description="Catalog name for databases that support catalogs")
    schema_name: Optional[str] = Field(None, description="Schema name")
    connection_status: str = Field(..., description="Connection status (connected/disconnected)")
    tables_count: int = Field(..., description="Number of tables")
    last_accessed: str = Field(..., description="Last accessed timestamp")
    schemas: Optional[Dict[str, List[str]]] = Field(
        None, description="Schema -> tables mapping (for databases with schemas)"
    )
    tables: Optional[List[str]] = Field(None, description="List of tables (for databases without schemas)")


class CatalogListData(BaseModel):
    """Catalog list data."""

    databases: List[DatabaseCatalogInfo]


# ========== Subject Tree Models ==========


class SubjectNodeType(str, Enum):
    """Subject node type."""

    DIRECTORY = "directory"
    METRIC = "metric"
    REFERENCE_SQL = "reference_sql"


class SubjectNode(BaseModel):
    """Subject tree node."""

    name: str = Field(..., description="Node name")
    type: Optional[SubjectNodeType] = Field(None, description="Node type")
    subject_path: List[str] = Field(default_factory=list, description="Full path from root")
    datasource_id: Optional[str] = Field(None, description="Data source owning the subject node")
    children: Optional[List["SubjectNode"]] = Field(None, description="Child nodes")


# Enable forward reference
SubjectNode.model_rebuild()


class SubjectListData(BaseModel):
    """Subject list data."""

    subjects: List[SubjectNode]
    datasource_id: Optional[str] = Field(None, description="Data source used to read the tree")


# ========== Create Operations ==========


class CreateDirectoryInput(BaseModel):
    """Create directory input."""

    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Parent path where directory will be created")


class CreateMetricInput(BaseModel):
    """Create metric input."""

    subject_path: List[str] = Field(..., description="Parent path where metric will be created")
    name: str = Field(..., min_length=1, description="Metric name")


# ========== Rename/Delete Operations ==========


class RenameSubjectInput(BaseModel):
    """Rename/move subject input."""

    type: SubjectNodeType = Field(..., description="Type of subject to rename")
    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Current path of the subject")
    new_subject_path: List[str] = Field(..., description="New path for the subject")


class DeleteSubjectInput(BaseModel):
    """Delete subject input."""

    type: SubjectNodeType = Field(..., description="Type of subject to delete")
    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Path of the subject to delete")


class ReconcileSubjectInput(BaseModel):
    """Reconcile the subject tree with semantic YAML after files changed."""

    paths: List[str] = Field(
        default_factory=list,
        description=(
            "Project-relative paths created, modified or renamed to. Deleted paths need not be listed: "
            "rows whose file is gone are pruned regardless."
        ),
    )


class ReconcileSubjectData(BaseModel):
    """Outcome of a subject reconcile."""

    synced_files: List[str] = Field(default_factory=list, description="Semantic YAML files re-projected")
    pruned_files: List[str] = Field(default_factory=list, description="Deleted files whose rows were dropped")
    removed_subject_paths: List[List[str]] = Field(
        default_factory=list, description="Subject directories removed because they were left empty"
    )
    failures: Dict[str, str] = Field(default_factory=dict, description="Path or datasource -> error")


# ========== Metric Get/Edit ==========


class MetricInfo(BaseModel):
    """Metric information."""

    name: str = Field(..., description="Metric name")
    yaml: str = Field(..., description="Metric YAML content")
    semantic_model_file: Optional[str] = Field(None, description="Project-relative source model for Studio editing")


class EditMetricInput(BaseModel):
    """Edit metric input."""

    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Path to the metric")
    yaml: str = Field(..., description="Updated YAML content")


class MetricPreviewInput(BaseModel):
    """Preview a saved metric by compiling it to SQL (dry-run)."""

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_filter(cls, values: Any) -> Any:
        if isinstance(values, dict) and "context_filter" in values:
            raise ValueError("context_filter is no longer supported. Use where for input predicates.")
        return values

    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Path to the saved metric; the leaf is the metric name")
    catalog: Optional[str] = Field(None, description="Current catalog context")
    database: Optional[str] = Field(None, description="Current database context")
    db_schema: Optional[str] = Field(None, description="Current schema context")
    dimensions: Optional[List[str]] = Field(None, description="Optional dimensions to group by")
    time_start: Optional[str] = Field(None, description="Optional start time (ISO or relative, e.g. '-7d')")
    time_end: Optional[str] = Field(None, description="Optional end time (ISO or relative, e.g. 'now')")
    time_granularity: Optional[str] = Field(None, description="Optional grain: day/week/month/quarter/year")
    where: Optional[str] = Field(None, description="Optional SQL WHERE clause (without the WHERE keyword)")
    limit: Optional[int] = Field(None, description="Optional row limit")
    order_by: Optional[List[str]] = Field(None, description="Optional order-by columns; prefix '-' for descending")


class MetricDimensionItem(BaseModel):
    """A queryable dimension of a metric."""

    name: str = Field(..., description="Dimension name")
    required: bool = Field(False, description="Whether this metric always requires the dimension in group-by")
    required_reason: Optional[str] = Field(None, description="Stable requirement reason code, e.g. 'metric_definition'")
    type: Optional[str] = Field(None, description="Dimension type, e.g. 'time', 'string', 'number'")
    description: Optional[str] = Field(None, description="Dimension description")
    is_primary_key: Optional[bool] = Field(None, description="Whether the dimension is a primary key")
    recommended: Optional[bool] = Field(
        None,
        description=(
            "Whether the dimension is recommended for analytical grouping; false does not prevent an explicit group-by"
        ),
    )
    recommendation_source: Optional[str] = Field(
        None,
        description="How the grouping recommendation was declared or inferred",
    )


class MetricDimensionsData(BaseModel):
    """Available dimensions for a saved metric."""

    metric: str = Field(..., description="Metric name")
    dimensions: List[MetricDimensionItem] = Field(default_factory=list, description="Queryable dimensions")
    time_dimension: Optional[str] = Field(None, description="Canonical time dimension for the metric")
    time_axis_required: bool = Field(
        False, description="Whether the metric requires its time dimension and a supported granularity in every query"
    )
    time_granularities: List[str] = Field(
        default_factory=list,
        description="Legal time grains ordered from finest to coarsest",
    )


class MetricDimensionPreflight(BaseModel):
    """Why the adapter rejected the preview before compiling any SQL.

    Covers both rejection shapes: unsupported dimensions (``invalid_dimensions``
    / ``common_dimensions``), and the adapter's structured query validation
    (``code`` plus the ``required_*`` / ``suggested_retry`` fields, mirroring
    ``SemanticValidationError``). Fields irrelevant to a given rejection stay
    empty, so a client renders whichever it finds.
    """

    message: str = Field(..., description="Human-readable explanation")
    code: Optional[str] = Field(None, description="Validation category when known, e.g. 'time_grain_required'")
    invalid_dimensions: List[Dict[str, Any]] = Field(
        default_factory=list, description="Requested dimensions the metric does not support"
    )
    common_dimensions: List[str] = Field(default_factory=list, description="Dimensions the metric does support")
    suggested_metric_groups: List[Dict[str, Any]] = Field(
        default_factory=list, description="Compatible metric/dimension groupings"
    )
    required_dimensions: List[str] = Field(
        default_factory=list, description="Dimensions the caller must add for the query to compile"
    )
    required_time_granularity: Optional[str] = Field(
        None, description="Required or corrected time granularity, e.g. 'day'"
    )
    suggested_retry: Optional[Dict[str, Any]] = Field(
        None, description="Concrete preview arguments the caller can retry with"
    )


class MetricPreviewData(BaseModel):
    """Compiled SQL for previewing a metric's data, or a dimension preflight error."""

    metric: str = Field(..., description="Metric name")
    sql: Optional[str] = Field(None, description="Runnable SQL compiled from the metric definition")
    database: Optional[str] = Field(None, description="Physical database the SQL should run against")
    preflight_error: Optional[MetricDimensionPreflight] = Field(
        None, description="Set instead of sql when the adapter rejected the query"
    )


class EditSemanticModelInput(BaseModel):
    """Edit semantic model entry (table or column)."""

    entry_id: str = Field(..., description="Entry ID (e.g., 'table:orders', 'column:orders.amount')")
    update_values: Dict[str, Any] = Field(..., description="Fields to update (e.g., {'description': 'new desc'})")


# ========== Reference SQL Create/Get/Edit ==========


class ReferenceSQLInfo(BaseModel):
    """Reference SQL information."""

    name: str = Field(..., description="Reference SQL name")
    sql: str = Field(..., description="SQL query")
    summary: str = Field(..., description="SQL summary")
    search_text: str = Field(..., description="Text for vector search")


class ReferenceSQLInput(ReferenceSQLInfo):
    """Create reference SQL input."""

    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Parent path where reference SQL will be created")


class SubjectPathInput(BaseModel):
    """Subject path input."""

    datasource_id: Optional[str] = Field(None, min_length=1, description="Project data source name")
    subject_path: List[str] = Field(..., description="Subject path name")
    catalog: Optional[str] = Field(None, description="Current catalog context")
    database: Optional[str] = Field(None, description="Current database context")
    db_schema: Optional[str] = Field(None, description="Current schema context")
