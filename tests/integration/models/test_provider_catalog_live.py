"""A live challenge through the configured DeepSeek production model factory."""

import os
import secrets
from importlib.resources import files

import pytest
import yaml

from datus.configuration.agent_config import AgentConfig
from datus.models.base import LLMBaseModel

pytestmark = [pytest.mark.nightly, pytest.mark.provider_health]


def test_deepseek_returns_challenge(tmp_path):
    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        project_root=str(tmp_path),
        target_provider="deepseek",
        target_model=os.environ["CI_DEEPSEEK_MODEL_NAME"],
        providers={"deepseek": {"api_key": os.environ["DEEPSEEK_API_KEY"]}},
        skip_init_dirs=True,
    )
    config.set_provider_catalog(yaml.safe_load(files("datus").joinpath("conf/providers.yml").read_text()))
    model = LLMBaseModel.create_model(config)
    challenge = secrets.token_hex(6)
    answer = model.generate(f"Reply with exactly this code, copied verbatim: {challenge}", max_tokens=1024)
    assert challenge in answer
