"""Pin the runner-provided agent configuration to the single nightly inference target."""

import sys
from pathlib import Path

import yaml


def pin_model(path: Path) -> None:
    config = yaml.safe_load(path.read_text())
    agent = config["agent"]
    agent["target"] = "deepseek"
    agent.pop("target_provider", None)
    agent.pop("target_model", None)
    agent["models"] = {
        "deepseek": {
            "type": "deepseek",
            "model": "${CI_DEEPSEEK_MODEL_NAME}",
            "api_key": "${DEEPSEEK_API_KEY}",
            "base_url": "https://api.deepseek.com",
        }
    }
    agent["providers"] = {"deepseek": {"api_key": "${DEEPSEEK_API_KEY}"}}
    for group in ("nodes", "agentic_nodes"):
        for node in (agent.get(group) or {}).values():
            if isinstance(node, dict) and "model" in node:
                node["model"] = "deepseek"
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    pin_model(Path(sys.argv[1]))
