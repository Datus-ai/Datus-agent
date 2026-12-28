# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Generic policy lifecycle composed from active Datus plugins.

The agent owns execution order and fail-closed validation. Policy plugins own
the meaning of ``policy_context`` and the concrete read transformations.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Optional

import pyarrow as pa

from datus.plugins.registry import collect_plugin_policy_runtime_factories
from datus.utils.bounded_tool_output import bounded_text
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


def _has_mapping_rules(config: Any, *, datasource: Optional[str]) -> bool:
    """Only a confirmed, unrelated datasource can skip a legacy mapping guard."""
    if not isinstance(config, dict):
        return False
    rules = config.get("policies", [])
    confirmed = bool(datasource and datasource.strip())
    if isinstance(rules, dict):
        for kind in ("row_filters", "row_selectors"):
            for rule in rules.get(kind) or []:
                target = rule.get("target", {}).get("datasource")
                if ("mapping" in rule or rule.get("operator") == "in_mapping") and (
                    not confirmed or not target or target == datasource
                ):
                    return True
        return False
    if not isinstance(rules, (list, tuple)):
        return False
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        sources = rule.get("applies_to", {}).get("datasources", [])
        if confirmed and sources and datasource not in sources:
            continue
        condition = rule.get("condition", rule)
        if isinstance(condition, dict) and (
            "mapping" in condition or str(condition.get("operator")).strip().lower() == "in_mapping"
        ):
            return True
    return False


@dataclass(frozen=True)
class MetadataFilter:
    """A metadata decision belongs to one validated, connection-bound read."""

    fingerprint: str
    _bound: Any = field(repr=False)

    def filter_visible(self, candidates: list[str | dict[str, str | None]]) -> list[bool]:
        try:
            flags = self._bound.metadata_visibility(candidates)
            if (
                not isinstance(flags, list)
                or len(flags) != len(candidates)
                or not all(isinstance(v, bool) for v in flags)
            ):
                raise ValueError("Invalid metadata visibility decisions")
            return flags
        except Exception as exc:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Unable to determine metadata visibility") from exc

    def resolve_object(self, name: str) -> dict[str, str | None]:
        """Resolve an incomplete DDL target on the same binding that authorized it."""
        try:
            resolved = json.loads(self._bound.resolve_source(name, self._bound.context_json))["object"]
            if not isinstance(resolved, dict):
                raise ValueError("Invalid resolved object")
            return resolved
        except Exception as exc:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Object inspection is unavailable") from exc

    def check_inspection(self, name: str) -> None:
        try:
            if self._bound.check_metadata_inspection(name) is not None:
                raise ValueError("Invalid metadata inspection decision")
        except Exception as exc:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Object inspection is unavailable") from exc


def _datasource_kwargs(hook: Callable[..., Any], datasource: Optional[str]) -> dict[str, Any]:
    """Pass the optional keyword only to hooks whose calling convention supports it."""
    try:
        parameters = inspect.signature(hook).parameters.values()
    except (TypeError, ValueError):
        return {}
    for param in parameters:
        if param.kind == param.VAR_KEYWORD or (
            param.name == "datasource" and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
        ):
            return {"datasource": datasource}
    return {}


def _same_row_value(left: Any, right: Any) -> bool:
    """An Arrow bridge must not silently coerce unrelated ordinary-read values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and math.isnan(left) and math.isnan(right):
        return True
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_row_value(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_row_value(a, b) for a, b in zip(left, right))
    return left == right


#: Sibling key on ``policy_context`` carrying *why* SaaS denied this caller.
#:
#: Written by Datus-backend when it assembles the context; policy plugins read
#: only ``row_filter`` and ignore it. See ``saas_provider._DENIAL_KEY``.
_DENIAL_KEY = "x_saas_denial"


def _explain(context: Dict[str, Any], reason: Optional[str]) -> Optional[str]:
    """Append SaaS' explanation to a plugin's refusal.

    A plugin can only report that context validation failed. It does not know
    whose attributes are missing — or that attributes are involved at all — so
    the person reading "Policy context denies all data reads" has nothing to
    act on and no way to tell a gap in their own profile from a broken policy.
    SaaS decides ``access_mode`` precisely so the refusal can be explained;
    this is where that explanation reaches the caller.
    """
    detail = context.get(_DENIAL_KEY)
    if not isinstance(detail, str) or not detail.strip():
        return reason
    return f"{(reason or 'Policy denied the query').rstrip('. ')}: {detail.strip()}"


@dataclass(frozen=True)
class PolicyValidationResult:
    allowed: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class SqlReadDecision:
    allowed: bool
    sql: Optional[str] = None
    reason: Optional[str] = None
    applied_policies: list[str] = field(default_factory=list)
    verify_context: Optional[Callable[[], None]] = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ReadResultDecision:
    allowed: bool
    result: Any = None
    reason: Optional[str] = None
    applied_policies: list[str] = field(default_factory=list)
    # Projection of an Arrow replacement, even when the output rows are empty.
    column_names: Optional[list[str]] = None


@dataclass(frozen=True)
class MetricReadDecision:
    allowed: bool
    where: Optional[str] = None
    reason: Optional[str] = None
    applied_policies: list[str] = field(default_factory=list)


def write_read_policy_error(
    sql: str, *, dialect: str, agent_config: Any, policy_context: Optional[Dict[str, Any]], datasource: Optional[str]
) -> Optional[str]:
    """Return the refusal for a write that would bypass enforced reads."""
    from datus.utils.sql_utils import write_statement_reads_data

    if not write_statement_reads_data(sql, dialect):
        return None
    if policy_context is None:
        policy_context = getattr(agent_config, "policy_context", None)
    if PolicyRuntime(agent_config).protects_raw_reads(policy_context, datasource=datasource):
        return (
            "Cannot confirm an unprotected datasource for this write. A write statement that reads from a query "
            "cannot enforce row-level policies or column masking."
        )
    return None


class PolicyRuntime:
    """Compose policy runtimes declared by active plugin manifests."""

    def __init__(self, agent_config: Any) -> None:
        self._runtimes: list[tuple[str, Any]] = []
        self._legacy_profiles: list[dict[str, Any]] = []
        if agent_config is None:
            return
        try:
            active_names_getter = getattr(agent_config, "active_plugin_names", None)
            active_names = active_names_getter() if callable(active_names_getter) else None
            factories = collect_plugin_policy_runtime_factories(active_names)
            for plugin_name, factory in factories.items():
                profile_getter = getattr(agent_config, "get_plugin_profile", None)
                profile = profile_getter(plugin_name) if callable(profile_getter) else {}
                runtime = factory(dict(profile))
                if runtime is None:
                    raise TypeError("factory returned None")
                if not any(
                    callable(getattr(runtime, hook_name, None))
                    for hook_name in (
                        "validate_context",
                        "before_sql_read",
                        "before_metric_read",
                        "after_read_result",
                        "after_read_batch",
                    )
                ):
                    raise TypeError("factory returned an object without policy lifecycle hooks")
                self._runtimes.append((plugin_name, runtime))
                if getattr(runtime, "supports_metadata_visibility", False) is not True or not callable(
                    getattr(runtime, "bind_read", None)
                ):
                    self._legacy_profiles.append(profile)
            configured = getattr(agent_config, "get_plugin_profile", None)
            expected = (
                configured("sql-policy")
                if callable(configured) and (active_names is None or "sql-policy" in active_names)
                else {}
            )
            if (
                getattr(agent_config, "sql_policy_required", False) is True
                or isinstance(expected, dict)
                and (expected.get("policies") or expected.get("column_masking") or expected.get("masking_profiles"))
            ) and "sql-policy" not in {name for name, _ in self._runtimes}:
                raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Required SQL policy plugin is unavailable")
        except DatusException:
            raise
        except Exception as exc:
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR,
                message=f"Failed to initialize policy runtime: {exc}",
            ) from exc

    @property
    def runtime_names(self) -> tuple[str, ...]:
        """Names of runtimes actually instantiated, including no-policy reads."""
        return tuple(name for name, _runtime in self._runtimes)

    @property
    def has_metric_policies(self) -> bool:
        return any(callable(getattr(runtime, "before_metric_read", None)) for _, runtime in self._runtimes)

    @property
    def has_bound_read_provider(self) -> bool:
        return any(callable(getattr(runtime, "bind_read", None)) for _, runtime in self._runtimes)

    def requires_request_context(self) -> bool:
        """Ask plugins whether reads need trusted request-local authorization."""
        for plugin_name, runtime in self._runtimes:
            requirement = getattr(runtime, "requires_request_context", None)
            if callable(requirement):
                required = self._invoke(plugin_name, "requires_request_context", requirement)
                if not isinstance(required, bool):
                    raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Invalid policy context requirement")
                if required:
                    return True
            else:
                # Preserve existing providers which express required inputs
                # through their context validation hook.
                hook = getattr(runtime, "validate_context", None)
                if callable(hook):
                    result = self._invoke(plugin_name, "validate_context", hook, {}, **_datasource_kwargs(hook, None))
                    if not self._validation_decision(plugin_name, result).allowed:
                        return True
        return False

    def before_metric_read(
        self,
        *,
        datasets: Optional[set[str]],
        where: Optional[str],
        policy_context: Optional[Dict[str, Any]],
        datasource: Optional[str] = None,
        native_sql_execution: bool = False,
    ) -> MetricReadDecision:
        """Apply the same plugin metric hooks as interactive semantic tools."""
        context = self._normalize_context(policy_context)
        validation = self.validate_context(context, datasource=datasource)
        if not validation.allowed:
            return MetricReadDecision(allowed=False, reason=validation.reason)
        applied: list[str] = []
        current_where = where
        for name, runtime in self._runtimes:
            hook = getattr(runtime, "before_metric_read", None)
            if not callable(hook):
                continue
            if callable(getattr(runtime, "bind_read", None)):
                if native_sql_execution or (
                    name == "sql-policy"
                    and datasource
                    and not self._requires_binding(name, runtime, context, datasource)
                ):
                    continue
            if datasets is None:
                raise DatusException(ErrorCode.POLICY_DENIED, message="Metric policy datasets could not be resolved")
            raw = self._invoke(
                name,
                "before_metric_read",
                hook,
                datasets=datasets,
                where=current_where,
                policy_context=context,
                **_datasource_kwargs(hook, datasource),
            )
            if not self._allowed(name, raw):
                return MetricReadDecision(allowed=False, reason=_explain(context, getattr(raw, "reason", None)))
            rewritten_where = getattr(raw, "where", None)
            if rewritten_where is not None:
                if not isinstance(rewritten_where, str):
                    raise DatusException(
                        ErrorCode.COMMON_CONFIG_ERROR, message="Metric policy returned a non-string filter"
                    )
                current_where = rewritten_where
            applied.extend(self._policy_names(name, raw))
        return MetricReadDecision(allowed=True, where=current_where, applied_policies=applied)

    def validate_context(
        self, policy_context: Optional[Dict[str, Any]], *, datasource: Optional[str] = None
    ) -> PolicyValidationResult:
        context = self._normalize_context(policy_context)
        if not self._runtimes and any(
            key in context for key in ("row_filter", "column_masking", "column_mask", "sql_policy", "masking_profile")
        ):
            raise DatusException(
                ErrorCode.POLICY_DENIED, message="Request requires SQL policies but no implementation is loaded"
            )
        if any(key in context for key in ("sql_policy", "masking_profile")) and not any(
            callable(getattr(runtime, "bind_read", None)) for _, runtime in self._runtimes
        ):
            raise DatusException(
                ErrorCode.POLICY_DENIED,
                message="Effective SQL policies require a native source-policy provider",
            )
        for plugin_name, runtime in self._runtimes:
            hook = getattr(runtime, "validate_context", None)
            if not callable(hook):
                continue
            raw = self._invoke(plugin_name, "validate_context", hook, context, **_datasource_kwargs(hook, datasource))
            decision = self._validation_decision(plugin_name, raw)
            if not decision.allowed:
                return replace(decision, reason=_explain(context, decision.reason))
        row_filter = context.get("row_filter")
        if (
            context.get("access_mode") == "denied"
            or isinstance(row_filter, dict)
            and row_filter.get("access_mode") == "denied"
        ):
            return PolicyValidationResult(
                allowed=False, reason=_explain(context, "Policy context denies all data reads")
            )
        return PolicyValidationResult(allowed=True)

    def _requires_binding(self, name: str, runtime: Any, context: dict, datasource: Optional[str]) -> bool:
        requirement = getattr(runtime, "requires_bound_read", None)
        if callable(requirement):
            required = self._invoke(
                name, "requires_bound_read", requirement, context, **_datasource_kwargs(requirement, datasource)
            )
            if not isinstance(required, bool):
                raise DatusException(ErrorCode.COMMON_CONFIG_ERROR, message="Invalid bound read requirement")
            return required
        if callable(getattr(runtime, "bind_read", None)):
            return True
        if hasattr(runtime, "policies"):
            return bool(runtime.policies)
        return callable(getattr(runtime, "before_metric_read", None))

    def requires_bound_read(
        self,
        policy_context: Optional[Dict[str, Any]],
        *,
        datasource: Optional[str] = None,
        bound_providers_only: bool = False,
    ) -> bool:
        """Validate every plugin, then ask the providers relevant to this execution path."""
        context = self._normalize_context(policy_context)
        validation = self.validate_context(context, datasource=datasource)
        if not validation.allowed:
            raise DatusException(ErrorCode.POLICY_DENIED, message=validation.reason or "Policy denied")
        return any(
            self._requires_binding(name, runtime, context, datasource)
            for name, runtime in self._runtimes
            if not bound_providers_only or callable(getattr(runtime, "bind_read", None))
        )

    def protects_raw_reads(self, policy_context: Optional[Dict[str, Any]], *, datasource: Optional[str]) -> bool:
        """Raw write and quality paths cannot enforce a read policy or infer an unknown target."""
        if self.requires_bound_read(policy_context, datasource=datasource):
            return True
        if not datasource:
            return bool(self._runtimes)
        read_hooks = ("before_sql_read", "after_read_result", "after_read_batch")
        for _, runtime in self._runtimes:
            if callable(getattr(runtime, "requires_bound_read", None)):
                continue  # This provider already answered for the selected datasource.
            if not policy_context and getattr(runtime, "policies", None) == []:
                continue  # An empty legacy rule list has no work without a request policy context.
            if any(callable(getattr(runtime, hook, None)) for hook in read_hooks):
                return True
        return False

    def bind_read(self, *, connector: Any, datasource: Optional[str], policy_context: Optional[Dict[str, Any]]):
        context = self._normalize_context(policy_context)
        providers = [
            (name, runtime) for name, runtime in self._runtimes if callable(getattr(runtime, "bind_read", None))
        ]
        if len(providers) > 1:
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR, message="Only one source-level SQL policy provider can be bound"
            )
        # With a native provider, its requirement alone determines whether to bind.
        # Without one, fail closed if a legacy metric policy needed native protection.
        required = self.requires_bound_read(context, datasource=datasource, bound_providers_only=bool(providers))
        if providers and not datasource:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Cannot confirm the datasource for SQL policy")
        if not required:
            return None
        if not providers:
            raise DatusException(
                ErrorCode.POLICY_DENIED,
                message="Installed metric policy provider does not support native Dosi protection",
            )
        name, runtime = providers[0]

        from datus.tools.sql_read_context import SqlReadContext

        if connector is None:
            raise DatusException(ErrorCode.POLICY_DENIED, message="A live connector is required to bind SQL policies")
        read_context = SqlReadContext(connector, datasource, capture_metadata=False)
        bound = self._invoke(name, "bind_read", runtime.bind_read, read_context=read_context, policy_context=context)
        if bound is None:
            raise DatusException(
                ErrorCode.POLICY_DENIED, message="Required SQL policy provider returned no bound policy"
            )
        return bound

    def _check_metadata_support(self, context: dict[str, Any], *, datasource: Optional[str]) -> None:
        if "sql_policy" in context:
            # An effective request snapshot replaces all profile rules.
            if any(
                getattr(runtime, "supports_metadata_visibility", False) is True
                and callable(getattr(runtime, "bind_read", None))
                for _, runtime in self._runtimes
            ):
                return
            profiles = [context["sql_policy"]]
        else:
            profiles = self._legacy_profiles
        if any(_has_mapping_rules(profile, datasource=datasource) for profile in profiles):
            raise DatusException(ErrorCode.POLICY_DENIED, message="Mapping rules require metadata visibility support")

    def bind_metadata_filter(
        self,
        *,
        connector: Any,
        datasource: Optional[str],
        policy_context: Optional[Dict[str, Any]],
        resolve_connector: Callable[[], Any] | None = None,
    ) -> MetadataFilter | None:
        """Validate even cache hits, but only capture live metadata for active mappings."""
        try:
            context = self._normalize_context(policy_context)
            validation = self.validate_context(context, datasource=datasource)
            if not validation.allowed or (self._runtimes and not (datasource or "").strip()):
                raise ValueError("Invalid metadata policy context or datasource")
            self._check_metadata_support(context, datasource=datasource)
            for _, runtime in self._runtimes:
                if getattr(runtime, "supports_metadata_visibility", False) is not True:
                    continue
                required = runtime.requires_metadata_filtering(context, datasource=datasource)
                if required is False:
                    continue
                if required is not True or not callable(getattr(runtime, "bind_read", None)):
                    raise ValueError("Invalid metadata provider")
                if resolve_connector is not None:
                    connector = resolve_connector()
                bound = self.bind_read(connector=connector, datasource=datasource, policy_context=context)
                fingerprint = bound.metadata_fingerprint
                if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
                    raise ValueError("Invalid metadata fingerprint")
                return MetadataFilter(fingerprint, bound)
            return None
        except Exception as exc:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Metadata access denied by policy") from exc

    def before_sql_read(
        self,
        sql: str,
        *,
        datasource: Optional[str],
        dialect: str,
        policy_context: Optional[Dict[str, Any]],
        connector: Any = None,
    ) -> SqlReadDecision:
        context = self._normalize_context(policy_context)
        validation = self.validate_context(context, datasource=datasource)
        self._check_metadata_support(context, datasource=datasource)
        if not validation.allowed:
            return SqlReadDecision(allowed=False, reason=validation.reason)
        current_sql = sql
        verifier = None
        applied: list[str] = []
        for plugin_name, runtime in self._runtimes:
            if callable(getattr(runtime, "bind_read", None)):
                bound = self.bind_read(connector=connector, datasource=datasource, policy_context=context)
                if bound is not None:
                    current_sql = self._invoke(plugin_name, "rewrite_sql", bound.rewrite_sql, current_sql, bound.target)
                    verifier = bound.verify_context
                continue
            hook = getattr(runtime, "before_sql_read", None)
            if not callable(hook):
                continue
            raw = self._invoke(
                plugin_name,
                "before_sql_read",
                hook,
                current_sql,
                datasource=datasource,
                dialect=dialect,
                policy_context=context,
            )
            decision = self._sql_decision(plugin_name, raw, current_sql)
            if not decision.allowed:
                return replace(decision, reason=_explain(context, decision.reason))
            current_sql = decision.sql if decision.sql is not None else current_sql
            applied.extend(decision.applied_policies)
        logger.debug(
            "sql.policy.rewrite",
            datasource=datasource,
            dialect=dialect,
            original_sql_sha256=hashlib.sha256(sql.encode("utf-8")).hexdigest(),
            rewritten_sql_sha256=hashlib.sha256(current_sql.encode("utf-8")).hexdigest(),
            original_sql=bounded_text(sql, 1024),
            rewritten_sql=bounded_text(current_sql, 1024),
            rewritten=current_sql != sql,
            policy_runtimes=self.runtime_names,
            masking_profile=context.get("masking_profile"),
            policy_revision=context.get("policy_revision"),
        )
        return SqlReadDecision(allowed=True, sql=current_sql, applied_policies=applied, verify_context=verifier)

    @property
    def has_result_hooks(self) -> bool:
        return any(
            callable(getattr(runtime, hook, None))
            for _, runtime in self._runtimes
            for hook in ("after_read_result", "after_read_batch")
        )

    @property
    def has_batch_only_result_hooks(self) -> bool:
        return any(
            callable(getattr(runtime, "after_read_batch", None))
            and not callable(getattr(runtime, "after_read_result", None))
            for _, runtime in self._runtimes
        )

    @property
    def supports_streaming_results(self) -> bool:
        """Whether every result hook explicitly supports batch semantics."""
        return all(
            not (
                callable(getattr(runtime, "after_read_result", None))
                and not callable(getattr(runtime, "after_read_batch", None))
                and getattr(runtime, "supports_batch_results", False) is not True
            )
            for _, runtime in self._runtimes
        )

    def validate_streaming_results(self) -> None:
        """Require explicit batch semantics for plugins with result hooks."""
        if not self.supports_streaming_results:
            raise ValueError("Policy runtime does not support streaming result enforcement")

    def after_read_batch(self, result: Any, **context) -> ReadResultDecision:
        """Apply only result hooks whose batch behavior was explicitly declared."""
        self.validate_streaming_results()
        context["policy_context"] = self._normalize_context(context.get("policy_context"))
        current = result
        applied = []
        for name, runtime in self._runtimes:
            hook = getattr(runtime, "after_read_batch", None)
            hook_name = "after_read_batch"
            if not callable(hook):
                hook = getattr(runtime, "after_read_result", None)
                hook_name = "after_read_result"
            if not callable(hook):
                continue
            decision = self._result_decision(name, self._invoke(name, hook_name, hook, current, **context), current)
            if not decision.allowed:
                return decision
            current = decision.result
            applied.extend(decision.applied_policies)
        return ReadResultDecision(allowed=True, result=current, applied_policies=applied)

    def after_read_result(
        self,
        result: Any,
        *,
        sql: str,
        datasource: Optional[str],
        dialect: str,
        policy_context: Optional[Dict[str, Any]],
        batch_schema: Any = None,
    ) -> ReadResultDecision:
        """Apply complete-result policies, including plugins with only a batch hook.

        ``batch_schema`` retains database types when ordinary list results are
        empty or all-null. It is an internal hint and is not passed to plugins.
        """
        context = self._normalize_context(policy_context)
        current_result = result
        column_names = None
        applied: list[str] = []
        for plugin_name, runtime in self._runtimes:
            hook = getattr(runtime, "after_read_result", None)
            hook_name = "after_read_result"
            if not callable(hook):
                hook = getattr(runtime, "after_read_batch", None)
                hook_name = "after_read_batch"
            if not callable(hook):
                continue
            # Batch-only hooks receive Arrow in exports and ordinary reads.
            # Restore list rows before the next whole-result policy runs.
            list_result = hook_name == "after_read_batch" and isinstance(current_result, list)
            hook_result = current_result
            if list_result:
                try:
                    columns = set(current_result[0]) if current_result else set()
                    if any(not isinstance(row, dict) or set(row) != columns for row in current_result):
                        raise ValueError("Batch policies require rows with consistent column names")
                    candidate = None
                    if batch_schema is not None:
                        try:
                            candidate = pa.Table.from_pylist(current_result, schema=batch_schema)
                        except (pa.ArrowException, TypeError, ValueError, OverflowError):
                            pass  # A whole-result hook may have changed columns or value types.
                    hook_result = (
                        candidate
                        if candidate is not None and _same_row_value(current_result, candidate.to_pylist())
                        else pa.Table.from_pylist(current_result)
                    )
                    if not _same_row_value(current_result, hook_result.to_pylist()):
                        raise ValueError("Arrow conversion would change query values")
                except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
                    raise DatusException(
                        ErrorCode.TOOL_INVALID_INPUT,
                        message=f"Policy runtime {plugin_name!r} cannot convert query rows to an Arrow batch",
                    ) from exc
            raw = self._invoke(
                plugin_name,
                hook_name,
                hook,
                hook_result,
                sql=sql,
                datasource=datasource,
                dialect=dialect,
                policy_context=context,
            )
            decision = self._result_decision(plugin_name, raw, hook_result)
            if not decision.allowed:
                return replace(decision, reason=_explain(context, decision.reason))
            if list_result and not isinstance(decision.result, pa.Table):
                raise DatusException(
                    ErrorCode.TOOL_INVALID_INPUT,
                    message=f"Policy runtime {plugin_name!r} after_read_batch must return an Arrow table",
                )
            if isinstance(decision.result, pa.Table):
                batch_schema = decision.result.schema
                if decision.result is not hook_result:
                    column_names = batch_schema.names
            elif decision.result is not hook_result:
                column_names = None
                if isinstance(decision.result, list) and not decision.result:
                    # A replacement empty list cannot tell a later batch hook which columns survived.
                    batch_schema = None
            if list_result:
                current_result = current_result if decision.result is hook_result else decision.result.to_pylist()
            else:
                current_result = decision.result
            applied.extend(decision.applied_policies)
        return ReadResultDecision(
            allowed=True, result=current_result, applied_policies=applied, column_names=column_names
        )

    @staticmethod
    def _normalize_context(policy_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if policy_context is None:
            return {}
        if not isinstance(policy_context, dict):
            raise DatusException(ErrorCode.TOOL_INVALID_INPUT, message="policy_context must be a JSON object")
        return dict(policy_context)

    @staticmethod
    def _invoke(
        plugin_name: str,
        hook_name: str,
        hook: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        try:
            return hook(*args, **kwargs)
        except DatusException:
            raise
        except Exception as exc:
            raise DatusException(
                ErrorCode.TOOL_INVALID_INPUT,
                message=f"Policy runtime {plugin_name!r} {hook_name} failed: {exc}",
            ) from exc

    @staticmethod
    def _allowed(plugin_name: str, raw: Any) -> bool:
        allowed = getattr(raw, "allowed", None)
        if not isinstance(allowed, bool):
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR,
                message=f"Policy runtime {plugin_name!r} returned a decision without boolean allowed",
            )
        return allowed

    @classmethod
    def _validation_decision(cls, plugin_name: str, raw: Any) -> PolicyValidationResult:
        return PolicyValidationResult(
            allowed=cls._allowed(plugin_name, raw),
            reason=getattr(raw, "reason", None),
        )

    @classmethod
    def _sql_decision(cls, plugin_name: str, raw: Any, current_sql: str) -> SqlReadDecision:
        allowed = cls._allowed(plugin_name, raw)
        sql = getattr(raw, "sql", None)
        if sql is not None and not isinstance(sql, str):
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR,
                message=f"Policy runtime {plugin_name!r} returned a non-string SQL rewrite",
            )
        return SqlReadDecision(
            allowed=allowed,
            sql=current_sql if sql is None else sql,
            reason=getattr(raw, "reason", None),
            applied_policies=cls._policy_names(plugin_name, raw),
        )

    @classmethod
    def _result_decision(cls, plugin_name: str, raw: Any, current_result: Any) -> ReadResultDecision:
        allowed = cls._allowed(plugin_name, raw)
        result = getattr(raw, "result", current_result)
        return ReadResultDecision(
            allowed=allowed,
            result=result,
            reason=getattr(raw, "reason", None),
            applied_policies=cls._policy_names(plugin_name, raw),
        )

    @staticmethod
    def _policy_names(plugin_name: str, raw: Any) -> list[str]:
        names = getattr(raw, "applied_policies", None) or []
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise DatusException(
                ErrorCode.COMMON_CONFIG_ERROR,
                message=f"Policy runtime {plugin_name!r} returned invalid applied_policies",
            )
        return list(names)
