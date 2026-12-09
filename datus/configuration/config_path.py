# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Resolve the base agent configuration path without initializing the runtime."""

from pathlib import Path

from datus.utils.exceptions import DatusException, ErrorCode


def parse_config_path(config_file: str = "", create_if_missing: bool = False) -> Path:
    """
    Parse and resolve agent configuration file path.

    Priority:
    1. Explicit config_file parameter if provided
    2. ./conf/agent.yml in current directory
    3. ~/.datus/conf/agent.yml (fixed path, not from agent.home config)

    When ``create_if_missing`` is True and no config file is found, a minimal
    agent.yml is bootstrapped at ``~/.datus/conf/agent.yml`` instead of raising.

    Args:
        config_file: Optional explicit config file path
        create_if_missing: Bootstrap a minimal config when no file exists

    Returns:
        Resolved Path to configuration file

    Raises:
        DatusException: If configuration file not found (and create_if_missing is False)
    """
    # 1. Check explicit config file
    if config_file:
        config_path = Path(config_file).expanduser()
        if config_path.exists():
            return config_path.resolve()
        elif config_file != "conf/agent.yml":
            raise DatusException(
                code=ErrorCode.COMMON_FILE_NOT_FOUND, message=f"Agent configuration file not found: {config_path}"
            )

    # 2. Check current directory
    local_config = Path("conf/agent.yml")
    if local_config.exists():
        return local_config.resolve()

    # 3. Check default home directory (~/.datus/conf/agent.yml)
    # Note: This path is fixed because we need to read the config file
    # to determine agent.home location for other directories
    home_config = Path.home() / ".datus" / "conf" / "agent.yml"
    if home_config.exists():
        return home_config.resolve()

    if create_if_missing:
        from datus.configuration.agent_config_loader import _bootstrap_agent_config

        _bootstrap_agent_config(home_config)
        return home_config.resolve()

    raise DatusException(
        code=ErrorCode.COMMON_FILE_NOT_FOUND,
        message=(
            "Agent configuration file not found. Please configure your `conf/agent.yaml` or `.datus/conf/agent.yml`"
            ". You can also use --config <your_config_file_path>"
        ),
    )
