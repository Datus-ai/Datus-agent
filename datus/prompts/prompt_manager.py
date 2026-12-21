# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Simple File-based Template Version Management

Manages prompt templates with simple file-based versioning.
Template files follow the pattern: {template_name}_{version}.j2
No configuration file needed - versions are determined by scanning files.
"""

import hashlib
import json
import re
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from jinja2 import Environment, FileSystemLoader, Template, TemplateNotFound, meta
from jinja2.sandbox import SandboxedEnvironment

from datus.utils.loggings import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from datus.utils.path_manager import DatusPathManager


class PromptManager:
    """Manages file-based versioned prompt templates with Jinja2 rendering support."""

    # Class-level Jinja2 environment cache, shared across instances.
    # Keyed by template directory path so different tenants get separate environments.
    # Uses OrderedDict with LRU eviction to prevent unbounded growth in long-running
    # SaaS servers where tenants come and go.
    _MAX_ENV_CACHE_SIZE: int = 128
    _env_cache: OrderedDict[str, Environment] = OrderedDict()
    _env_cache_lock = threading.Lock()

    def __init__(
        self,
        *,
        path_manager: Optional["DatusPathManager"] = None,
        agent_config: Optional[Any] = None,
    ):
        """
        Initialize the prompt manager.

        User templates are stored in {agent.home}/template/ (fixed path).
        Falls back to built-in prompt_templates/ directory if user template not found.
        Configure agent.home in agent.yml to change the root directory.
        """
        self.default_templates_dir = Path(__file__).parent / "prompt_templates"
        self._path_manager = path_manager
        self._agent_config = agent_config

    @property
    def user_templates_dir(self) -> Path:
        """Get user templates directory from the current configured home."""
        from datus.utils.path_manager import get_path_manager

        return get_path_manager(path_manager=self._path_manager, agent_config=self._agent_config).template_dir

    def _get_env(self) -> Environment:
        """Get Jinja2 environment with multi-directory search path.

        Cached per ``user_templates_dir`` so different homes (SaaS tenants)
        get separate Jinja2 environments without re-creating on every call.
        Uses LRU eviction when the cache exceeds ``_MAX_ENV_CACHE_SIZE``.
        """
        cache_key = str(self.user_templates_dir)
        with self._env_cache_lock:
            env = self._env_cache.get(cache_key)
            if env is not None:
                self._env_cache.move_to_end(cache_key)
                return env
        search_paths = [cache_key, str(self.default_templates_dir)]
        # SandboxedEnvironment, not Environment: ``search_paths[0]`` is the user
        # template dir (``{agent.home}/template``), which is user-writable AND
        # takes precedence over the built-in templates. A template dropped there
        # is untrusted input, and a bare Environment would let it walk into
        # Python internals (``{{ x.__class__.__mro__[1].__subclasses__() }}``)
        # from inside the agent process. The sandbox blocks unsafe attribute
        # traversal; nothing else about rendering changes.
        #
        # Deliberately keeps the default lenient ``Undefined``: callers of
        # ``render_template`` pass ad-hoc kwargs and the shipped templates rely
        # on missing variables rendering empty. ``trim_blocks``/``lstrip_blocks``
        # shape the emitted prompt text, and the loader is what makes
        # ``{% import %}`` / ``{% include %}`` resolve — none of the three may
        # change here.
        env = SandboxedEnvironment(loader=FileSystemLoader(search_paths), trim_blocks=True, lstrip_blocks=True)
        with self._env_cache_lock:
            # A concurrent miss may have already populated this key during construction.
            cached_env = self._env_cache.get(cache_key)
            if cached_env is not None:
                self._env_cache.move_to_end(cache_key)
                return cached_env
            self._env_cache[cache_key] = env
            if len(self._env_cache) > self._MAX_ENV_CACHE_SIZE:
                self._env_cache.popitem(last=False)
        logger.debug(f"Template search paths: {search_paths}")
        return env

    @classmethod
    def clear_env_cache(cls) -> None:
        """Remove all cached Jinja2 environments."""
        with cls._env_cache_lock:
            cls._env_cache.clear()

    @classmethod
    def invalidate_env(cls, user_templates_dir: str) -> None:
        """Remove a single tenant's cached Jinja2 environment.

        Args:
            user_templates_dir: The template directory path used as cache key.
        """
        with cls._env_cache_lock:
            cls._env_cache.pop(user_templates_dir, None)

    def _get_template_path(self, template_name: str, version: Optional[str] = None) -> Path:
        """
        Get the actual file path for a template and version.

        Args:
            template_name: Name of the template (without version suffix)
            version: Version string or None for latest version

        Returns:
            Actual file_path
        """
        if not version:
            # Find the latest version
            version = self.get_latest_version(template_name)
            if not version:
                raise FileNotFoundError(f"No versions found for template '{template_name}'")

        filename = f"{template_name}_{version}.j2"

        # Check user templates directory first
        user_file_path = self.user_templates_dir / filename

        if user_file_path.exists():
            logger.debug(f"Loading template from user directory: {user_file_path}")
            return user_file_path

        # Fallback to default templates directory
        default_file_path = self.default_templates_dir / filename
        if default_file_path.exists():
            logger.debug(f"Loading template from default directory: {default_file_path}")
            return default_file_path

        raise FileNotFoundError(
            f"Prompt Template file '{filename}' not found in user directory ({self.user_templates_dir})"
            f" or default directory ({self.default_templates_dir})"
        )

    def _get_template_filename(self, template_name: str, version: Optional[str] = None) -> str:
        """
        Get the actual filename for a template and version.

        Args:
            template_name: Name of the template (without version suffix)
            version: Version string or None for latest version

        Returns:
            Actual filename with version
        """
        file_path = self._get_template_path(template_name, version)
        return file_path.name

    def load_template(self, template_name: str, version: Optional[str] = None) -> Template:
        """
        Load a template by name and version.

        Args:
            template_name: Name of the template (without version suffix)
            version: Version string (e.g., '1.0') or None for latest

        Returns:
            Jinja2 Template object
        """
        filename = self._get_template_filename(template_name, version)
        return self._get_env().get_template(filename)

    def render_template(self, template_name: str, version: Optional[str] = None, **kwargs) -> str:
        """
        Render a template with the given variables.

        Args:
            template_name: Name of the template
            version: Version string (e.g., '1.0') or None for latest
            **kwargs: Variables to pass to the template

        Returns:
            Rendered template string
        """
        template = self.load_template(template_name, version)
        return template.render(**kwargs)

    def get_raw_template(self, template_name: str, version: Optional[str] = None) -> str:
        """
        Get the raw template content without rendering.

        Args:
            template_name: Name of the template
            version: Version string (e.g., '1.0') or None for latest

        Returns:
            Raw template string
        """
        template_path = self._get_template_path(template_name, version)

        with open(template_path, "r", encoding="utf-8") as f:
            return f.read()

    def template_fingerprint(self, template_name: str, version: Optional[str] = None) -> str:
        """Hash the effective template and its include/import/extends graph.

        Dynamic template references conservatively invalidate on any loader
        template change. Cycles and ignored missing includes remain finite.
        """
        env = self._get_env()
        pending = [self._get_template_filename(template_name, version)]
        sources = {}
        while pending:
            name = pending.pop()
            if name in sources:
                continue
            try:
                source, _, _ = env.loader.get_source(env, name)
            except TemplateNotFound:
                sources[name] = None
                continue
            sources[name] = source
            references = list(meta.find_referenced_templates(env.parse(source)))
            pending.extend(ref for ref in references if ref is not None)
            if None in references:
                pending.extend(env.list_templates())
        return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()

    def list_templates(self) -> List[str]:
        """
        List all available template names (without versions).

        Returns:
            List of template names
        """
        template_names = set()

        # Check user templates directory first
        if self.user_templates_dir.exists():
            for file_path in self.user_templates_dir.glob("*.j2"):
                match = re.match(r"(.+)_(\d+\.\d+)\.j2$", file_path.name)
                if match:
                    template_names.add(match.group(1))

        # Also check default templates directory
        for file_path in self.default_templates_dir.glob("*.j2"):
            match = re.match(r"(.+)_(\d+\.\d+)\.j2$", file_path.name)
            if match:
                template_names.add(match.group(1))

        return sorted(template_names)

    def list_template_versions(self, template_name: str) -> List[str]:
        """
        List all available versions for a specific template.

        Args:
            template_name: Name of the template

        Returns:
            List of version strings sorted by version number
        """
        versions = set()

        # Check user templates directory first
        pattern = f"{template_name}_*.j2"

        if self.user_templates_dir.exists():
            for file_path in self.user_templates_dir.glob(pattern):
                match = re.search(r"_(\d+\.\d+)\.j2$", file_path.name)
                if match:
                    versions.add(match.group(1))

        # Also check default templates directory for versions not in user directory
        for file_path in self.default_templates_dir.glob(pattern):
            match = re.search(r"_(\d+\.\d+)\.j2$", file_path.name)
            if match:
                version = match.group(1)
                # Only add if not already found in user directory
                user_file = self.user_templates_dir / f"{template_name}_{version}.j2"
                if not user_file.exists():
                    versions.add(version)

        # Sort versions naturally (1.0, 1.1, 2.0, etc.)
        def version_key(v):
            try:
                return tuple(map(int, v.split(".")))
            except BaseException:
                return (0, 0)

        return sorted(versions, key=version_key)

    def get_latest_version(self, template_name: str) -> str:
        """
        Get the latest version for a template.

        Args:
            template_name: Name of the template

        Returns:
            Latest version string
        """
        versions = self.list_template_versions(template_name)
        if not versions:
            raise FileNotFoundError(f"No versions found for template '{template_name}'")
        return versions[-1]

    def create_template_version(self, template_name: str, new_version: str, base_version: Optional[str] = None) -> None:
        """
        Create a new version of a template by copying from an existing version.

        Args:
            template_name: Name of the template
            new_version: New version string (e.g., '1.1')
            base_version: Version to copy from, or None for latest version
        """
        # Get source file
        if base_version is None:
            base_version = self.get_latest_version(template_name)

        source_path = self._get_template_path(template_name, base_version)

        # Create new file in user templates directory
        new_filename = f"{template_name}_{new_version}.j2"
        new_path = self.user_templates_dir / new_filename

        if new_path.exists():
            raise ValueError(f"Version '{new_version}' already exists for template '{template_name}'")

        # Ensure user templates directory exists
        self.user_templates_dir.mkdir(parents=True, exist_ok=True)

        # Copy content
        shutil.copy2(source_path, new_path)
        logger.info(f"Created {new_filename} based on {source_path.name}")

    def template_exists(self, template_name: str, version: Optional[str] = None) -> bool:
        """
        Check if a template exists.

        Args:
            template_name: Name of the template
            version: Version string or None for any version

        Returns:
            True if template exists
        """
        try:
            self._get_template_filename(template_name, version)
            return True
        except FileNotFoundError:
            return False

    def get_template_info(self, template_name: str) -> dict:
        """
        Get information about a template.

        Args:
            template_name: Name of the template

        Returns:
            Dictionary with template information
        """
        versions = self.list_template_versions(template_name)
        latest_version = versions[-1] if versions else None

        return {
            "name": template_name,
            "available_versions": versions,
            "latest_version": latest_version,
            "total_versions": len(versions),
        }

    def copy_to(
        self,
        src_name: str,
        target_name: str,
        target_version: str = "1.0",
        overwrite: bool = False,
    ) -> str:
        if not self.user_templates_dir.exists():
            self.user_templates_dir.mkdir(parents=True)

        target_path = self.user_templates_dir / f"{target_name}_{target_version}.j2"
        if overwrite or not target_path.exists():
            src_path = self._get_template_path(src_name)
            shutil.copy2(src_path, target_path)
        return str(target_path)


def get_prompt_manager(agent_config: Optional[Any] = None) -> "PromptManager":
    """
    Get a prompt manager instance for the given agent context.

    Resolution order:
    1. ``agent_config.prompt_manager`` if already attached
    2. A new ``PromptManager`` bound to ``agent_config`` (and its path_manager)
    3. Default ``PromptManager()`` (falls back to the path_manager ContextVar)

    Calling convention in prompt utility functions:

    * If a function renders exactly **one** template, call inline:
      ``get_prompt_manager(agent_config=agent_config).render_template(...)``
    * If a function renders **two or more** templates, bind a local first:
      ``pm = get_prompt_manager(agent_config=agent_config)``
      then reuse ``pm.render_template(...)`` at each call site.

    Both forms are functionally equivalent because the Jinja2 environment is
    cached on the class-level ``_env_cache``; this split is a readability
    convention only.

    Args:
        agent_config: Optional config object exposing ``prompt_manager`` or ``path_manager``.

    Returns:
        PromptManager instance
    """
    if agent_config is None:
        return PromptManager()

    config_pm = getattr(agent_config, "prompt_manager", None)
    if config_pm is not None:
        return config_pm

    return PromptManager(
        path_manager=getattr(agent_config, "path_manager", None),
        agent_config=agent_config,
    )


# Backward-compatible global instance.
# Prefer ``get_prompt_manager()`` for new code so that SaaS multi-tenant
# isolation is respected.
prompt_manager = PromptManager()
