"""FastAPI dependency injection — plugin-based auth + DatusService cache."""

from typing import Annotated, Optional

from fastapi import Depends, HTTPException, Request

from datus.api.auth.context import AppContext
from datus.api.auth.provider import AuthProvider
from datus.api.services.chat_extensions import ChatTaskManagerFactory
from datus.api.services.datus_service import DatusService
from datus.api.services.datus_service_cache import DatusServiceCache
from datus.configuration.agent_config import AgentConfig
from datus.configuration.agent_config_loader import load_agent_config
from datus.tools.db_impersonation import db_impersonation_scope
from datus.utils.artifact_output import artifact_request_scope
from datus.utils.exceptions import DatusException
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

# Module-level singletons (set during lifespan via init_deps)
_auth_provider: Optional[AuthProvider] = None
_service_cache: Optional[DatusServiceCache] = None
_datasource: str = "default"
_default_source: Optional[str] = None
_default_interactive: bool = True
_stream_thinking: bool = False
_task_manager_factory: Optional[ChatTaskManagerFactory] = None

_DEFAULT_PROJECT_KEY = "default"


def init_deps(
    auth_provider: AuthProvider,
    cache: DatusServiceCache,
    datasource: str = "default",
    default_source: Optional[str] = None,
    default_interactive: bool = True,
    stream_thinking: bool = False,
    *,
    task_manager_factory: Optional[ChatTaskManagerFactory] = None,
) -> None:
    """Initialize global auth provider and service cache.

    Called from main.py lifespan to inject dependencies.
    """
    global _auth_provider, _service_cache, _datasource, _default_source, _default_interactive, _stream_thinking
    global _task_manager_factory
    _task_manager_factory = task_manager_factory
    _auth_provider = auth_provider
    _service_cache = cache
    _datasource = datasource
    _default_source = default_source
    _default_interactive = default_interactive
    _stream_thinking = stream_thinking
    # Wire eviction callback: auth config changes trigger cache eviction
    auth_provider.on_evict(cache.evict)


def create_datus_service(agent_config: AgentConfig, project_id: str) -> DatusService:
    """Construct an uncached service with the host's startup extensions.

    Background jobs use this same constructor inside their cache factory.
    Callers own cache lookup and shutdown; this function never replaces a live manager.
    """
    return DatusService(
        agent_config=agent_config,
        project_id=project_id,
        default_source=_default_source,
        default_interactive=_default_interactive,
        stream_thinking=_stream_thinking,
        task_manager_factory=_task_manager_factory,
    )


async def get_datus_service(request: Request) -> DatusService:
    """Primary dependency for all agent routes.

    Authenticates the request, caches the resulting ``AppContext`` on
    ``request.state`` for downstream dependencies (e.g. ``AppContextDep``),
    then returns a cached-per-project DatusService. If AppContext has no
    config, loads it on-demand from YAML.
    """
    if _auth_provider is None:
        raise RuntimeError("Auth provider not initialized. Call init_deps() in lifespan.")
    if _service_cache is None:
        raise RuntimeError("Service cache not initialized. Call init_deps() in lifespan.")

    try:
        ctx: AppContext = await _auth_provider.authenticate(request)
    except DatusException as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    request.state.app_context = ctx

    expected_fp = DatusService.compute_fingerprint(ctx.config) if ctx.config is not None else None
    cache_key = ctx.project_id or _DEFAULT_PROJECT_KEY

    async def _factory() -> DatusService:
        # Load config on-demand if not provided by auth provider
        """Load request configuration and construct the service with host extensions."""
        agent_config = ctx.config
        if agent_config is None:
            try:
                agent_config = load_agent_config(datasource=_datasource)
            except Exception as e:
                logger.error(f"Failed to load agent config for datasource '{_datasource}': {e}")
                raise RuntimeError(f"Failed to load agent config: {e}") from e

        return create_datus_service(agent_config, cache_key)

    return await _service_cache.get_or_create(
        cache_key, _factory, expected_fingerprint=expected_fp, agent_config=ctx.config
    )


def get_app_context(request: Request) -> AppContext:
    """Return the ``AppContext`` cached on the request by ``get_datus_service``.

    Must be used together with (and after) ``ServiceDep`` on the same route.
    """
    ctx = getattr(request.state, "app_context", None)
    if ctx is None:
        raise RuntimeError(
            "AppContext not found on request.state — ensure ServiceDep is declared before AppContextDep."
        )
    return ctx


async def service_request(request: Request, svc: Annotated[DatusService, Depends(get_datus_service)]):
    """Pin the service through the request, including streaming its response."""
    # Preserve the protocol used by older host-provided facades; default
    # DatusService instances always implement request ownership.
    owns_request = callable(getattr(svc, "acquire_request", None))
    if owns_request:
        while not svc.acquire_request():
            svc = await get_datus_service(request)
    context = getattr(request.state, "app_context", None)
    config = getattr(context, "config", None)
    if config is None:
        config = getattr(svc, "agent_config", None)
    try:
        # Cached facades retain structural config. The allocator is a fresh
        # host callback and can close over this request's occupied names.
        with artifact_request_scope(config), db_impersonation_scope(getattr(context, "db_impersonation", None)):
            yield svc
    finally:
        if owns_request:
            svc.release_request()


ServiceDep = Annotated[DatusService, Depends(service_request)]
AppContextDep = Annotated[AppContext, Depends(get_app_context)]


def get_scoped_sub_agent(request: Request, svc: ServiceDep) -> Optional[str]:
    """The request's sub-agent name, validated against the configuration.

    Returns ``None`` for an unscoped request — the single-tenant default.

    A name that is not a configured ``agentic_nodes`` key is refused with 400
    rather than passed on, because a service built from an unrecognised name has
    no scope filter at all: the read would succeed and return everything. That
    turns a caller's identifier mistake into a scope bypass. Rejecting here
    stops it before any route body runs, so nothing unscoped is ever built or
    cached.

    Taking ``svc`` as a dependency rather than reading ``request.state`` also
    fixes the ordering hazard by construction: FastAPI resolves ``ServiceDep``
    first because this depends on it, so a route can declare its parameters in
    any order.
    """
    sub_agent_name = get_app_context(request).sub_agent_name
    if sub_agent_name is None:
        return None
    if not svc.has_sub_agent(sub_agent_name):
        # Deliberately does not name the configured sub-agents: on a deployment
        # that publishes one of them to a consumer, listing the rest is its own
        # disclosure.
        raise HTTPException(status_code=400, detail=f"Unknown sub-agent: {sub_agent_name}")
    return sub_agent_name


SubAgentDep = Annotated[Optional[str], Depends(get_scoped_sub_agent)]
