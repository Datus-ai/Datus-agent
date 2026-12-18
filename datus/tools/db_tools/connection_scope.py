"""Keep database borrows alive for a complete synchronous tool operation."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Condition

_scope = ContextVar("database_connection_scope", default=None)


class _Lifetime:
    def __init__(self):
        self.condition = Condition()
        self.users = 0
        self.closed = False


def _lifetime(tool):
    state = tool.__dict__.get("_connection_lifetime")
    if state is None:
        state = tool.__dict__.setdefault("_connection_lifetime", _Lifetime())
    return state


@contextmanager
def _operation(tool):
    state = _lifetime(tool)
    with state.condition:
        if state.closed:
            raise RuntimeError("Database tool is closed")
        state.users += 1
    try:
        yield
    finally:
        with state.condition:
            state.users -= 1
            state.condition.notify_all()


def drain_connections(tool):
    """Wait for actual worker operations before detaching the tool's bindings."""
    state = _lifetime(tool)
    with state.condition:
        state.closed = True
        while state.users:
            state.condition.wait()


def connection_scope(method=None, *, owner_attr=None):
    if method is None:
        return lambda function: connection_scope(function, owner_attr=owner_attr)

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        tool = getattr(self, owner_attr) if owner_attr is not None else self
        current = _scope.get()
        if tool is None or (current is not None and current[0] is tool):
            return method(self, *args, **kwargs)
        with _operation(tool), ExitStack() as stack:
            token = _scope.set((tool, stack, {}))
            try:
                return method(self, *args, **kwargs)
            finally:
                _scope.reset(token)

    wrapped.__datus_database_operation__ = True
    return wrapped


def borrow_connector(tool, datasource, database, **kwargs):
    manager = tool._db_manager
    # Some integrations implement only the historical get_conn protocol.
    if not callable(getattr(type(manager), "acquire_conn", None)):
        return manager.get_conn(datasource, database, **kwargs)
    context = kwargs.get("context")
    key = (datasource, database, getattr(context, "catalog", None), getattr(context, "schema", None))
    scope = _scope.get()
    if scope is not None and scope[0] is tool:
        _, stack, leases = scope
        if key not in leases:
            lease = manager.acquire_conn(datasource, database, **kwargs)
            leases[key] = stack.enter_context(lease)
        return leases[key]
    # Returning a naked connector outside an operation must pin it until the
    # tool closes. This includes the primary connector used by legacy helpers.
    with getattr(tool, "_connection_lock", manager._condition):
        if _lifetime(tool).closed:
            raise RuntimeError("Database tool is closed")
        leases = tool.__dict__.setdefault("_borrowed_connections", {})
        if key not in leases:
            leases[key] = manager.acquire_conn(datasource, database, **kwargs)
        return leases[key].connector


@contextmanager
def adapter_impersonation_scope(connector, identity, *, sql_policy: bool = False):
    """Route one synchronous operation to the adapter's identity-aware transport."""
    from datus_db_core import BaseSqlConnector

    from datus.tools.db_impersonation import impersonation_refusal

    if identity is None:
        # A policy hook can perform a nested operation on a different datasource.
        try:
            from datus_db_core import get_active_impersonation, impersonation_scope
        except ImportError:
            yield
        else:
            if get_active_impersonation() is None:
                yield
            else:
                with impersonation_scope(None):
                    yield
        return

    dialect = str(connector.dialect).lower()
    scope = getattr(connector, "impersonation_scope", None)
    if dialect == "starrocks":
        # The exclusive session API is also the capability check: an older
        # StarRocks connector can inherit the core scope without consuming it.
        session = getattr(connector, "impersonated_session", None)
        if not callable(session):
            raise impersonation_refusal("the installed StarRocks adapter lacks impersonation support")
        if sql_policy:
            scope = session
    elif dialect == "trino" and getattr(scope, "__func__", None) is getattr(
        BaseSqlConnector, "impersonation_scope", None
    ):
        # The inherited core scope alone is insufficient with older Trino
        # adapters. The Phase 1 adapter implements its own transport checkout.
        transport = getattr(type(connector), "_conn", None)
        if getattr(transport, "__module__", None) != "datus_trino.connector":
            raise impersonation_refusal("the installed Trino adapter lacks impersonation support")
    if dialect not in {"starrocks", "trino"} or not callable(scope):
        raise impersonation_refusal("the installed database adapter lacks impersonation support")

    with scope(identity):
        yield


class ImpersonatedMetadataConnector:
    """Carry identity on native policy callbacks that can run on Rust worker threads."""

    def __init__(self, connector, identity):
        self._connector = connector
        self._identity = identity

    def __getattr__(self, name):
        attr = getattr(self._connector, name)
        if name not in {"execute_query", "get_relation_info", "get_schema", "get_tables", "get_views"}:
            return attr

        @wraps(attr)
        def read(*args, **kwargs):
            with adapter_impersonation_scope(self._connector, self._identity, sql_policy=True):
                return attr(*args, **kwargs)

        return read
