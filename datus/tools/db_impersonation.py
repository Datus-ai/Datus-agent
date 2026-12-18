"""Resolve trusted, request-local warehouse identity before database access."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from datus.utils.exceptions import DatusException, ErrorCode

if TYPE_CHECKING:
    from datus_db_core import DbImpersonation

    from datus.configuration.agent_config import DbConfig


_request_decisions: ContextVar[Mapping[str, Any] | None] = ContextVar("db_impersonation_decisions", default=None)


def freeze_db_impersonation(value: Any) -> Any:
    """Snapshot the host's JSON payload, including its nested decisions."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_db_impersonation(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_db_impersonation(item) for item in value)
    return value


def current_db_impersonation() -> Mapping[str, Any] | None:
    return _request_decisions.get()


@contextmanager
def db_impersonation_scope(payload: Mapping[str, Any] | None) -> Iterator[None]:
    token = _request_decisions.set(freeze_db_impersonation(payload))
    try:
        yield
    finally:
        _request_decisions.reset(token)


def impersonation_refusal(reason: str) -> DatusException:
    return DatusException(ErrorCode.DB_PERMISSION_DENIED, message=f"Database impersonation refused: {reason}")


def _config_value(config: DbConfig | Mapping[str, Any] | None, name: str) -> Any:
    return config.get(name) if isinstance(config, Mapping) else getattr(config, name, None)


def _decisions(config: DbConfig | Mapping[str, Any] | None, name: str, payload: Mapping[str, Any] | None) -> dict:
    entries = payload.get("datasources") if isinstance(payload, Mapping) else None
    if not isinstance(entries, Mapping):
        return {}
    datasource_id = _config_value(config, "datasource_id")
    return {
        key: entry
        for key, entry in entries.items()
        if (datasource_id and key == datasource_id)
        or (not datasource_id and key == name)
        or (
            isinstance(entry, Mapping)
            and ((datasource_id and entry.get("datasourceId") == datasource_id) or entry.get("datasourceName") == name)
        )
    }


def datasource_uses_impersonation(
    db_config: DbConfig | Mapping[str, Any] | None,
    datasource_name: str,
    db_impersonation: Mapping[str, Any] | None,
) -> bool:
    return _config_value(db_config, "impersonation_required") is True or any(
        not isinstance(entry, Mapping) or entry.get("status") != "disabled"
        for entry in _decisions(db_config, datasource_name, db_impersonation).values()
    )


def resolve_datasource_impersonation(
    db_config: DbConfig | Mapping[str, Any] | None,
    datasource_name: str,
    db_impersonation: Mapping[str, Any] | None,
) -> DbImpersonation | None:
    """Resolve only the selected source; a configured stable ID is authoritative."""
    if not datasource_uses_impersonation(db_config, datasource_name, db_impersonation):
        return None
    version = db_impersonation.get("version") if isinstance(db_impersonation, Mapping) else None
    if type(version) is not int or version != 1:
        raise impersonation_refusal("a version 1 request decision is required")
    decisions = _decisions(db_config, datasource_name, db_impersonation)
    if len(decisions) != 1:
        raise impersonation_refusal("the selected datasource requires one matching decision")
    key, entry = next(iter(decisions.items()))
    datasource_id = _config_value(db_config, "datasource_id")
    if (
        not isinstance(entry, Mapping)
        or not isinstance(key, str)
        or not key
        or entry.get("datasourceId") != key
        or (datasource_id and datasource_id != key)
        or (not datasource_id and entry.get("datasourceName") != datasource_name)
        or not isinstance(entry.get("datasourceName"), str)
        or not entry["datasourceName"].strip()
    ):
        raise impersonation_refusal("the request decision does not match the selected datasource")
    dialect = str(_config_value(db_config, "type") or "").strip().lower()
    if entry.get("dialect") != dialect or dialect not in {"trino", "starrocks"}:
        raise impersonation_refusal("the datasource dialect is mismatched or unsupported")
    if entry.get("status") == "denied":
        raise impersonation_refusal("the request decision denied access to the selected datasource")
    if entry.get("status") != "resolved":
        raise impersonation_refusal("the selected datasource has no authorized identity")
    if entry.get("mode") != "user" or not isinstance(entry.get("target"), str):
        raise impersonation_refusal("invalid user identity")
    try:
        from datus_db_core import DbImpersonation, validate_impersonation_target
    except ImportError as exc:
        raise impersonation_refusal("the installed database adapter core lacks impersonation support") from exc
    from datus_db_core import DatusDbException

    identity = DbImpersonation(mode="user", target=entry["target"])
    try:
        validate_impersonation_target(dialect, identity)
    except DatusDbException as exc:
        raise impersonation_refusal("invalid user identity") from exc
    return identity


def configured_datasource(config: Any, datasource: str) -> DbConfig | None:
    configs = getattr(config, "datasource_configs", None)
    return configs.get(datasource) if isinstance(configs, Mapping) else None
