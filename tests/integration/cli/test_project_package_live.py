"""Exercise the public package command and read the archive as its recipient."""

import os
import subprocess
import sys
import zipfile

import pytest
import yaml


@pytest.mark.nightly
def test_cli_exports_portable_project(tmp_path):
    project = tmp_path / "project"
    (project / "conf").mkdir(parents=True)
    (project / ".datus").mkdir()
    (project / ".datus/config.yml").write_text("project_name: nightly_package\n")
    credential = "nightly-fixture-credential"
    config = {"agent": {"home": ".", "providers": {"openai": {"api_key": credential}}}}
    (project / "conf/agent.yml").write_text(yaml.safe_dump(config))
    model = project / "subject/semantic_models/sales/orders.yml"
    model.parent.mkdir(parents=True)
    model.write_text("name: orders\n")
    (project / "guide.md").write_text("example project guide")
    (project / ".env").write_text("OPENAI_API_KEY=" + credential)
    home = tmp_path / "home"
    home.mkdir()
    subprocess.run(
        [sys.executable, "-m", "datus.cli.main", "package", "--yes"],
        cwd=project,
        env={**os.environ, "HOME": str(home), "USERPROFILE": str(home)},
        check=True,
        timeout=120,
    )
    (archive,) = project.glob("*.zip")
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        exported = yaml.safe_load(bundle.read("conf/agent.yml"))["agent"]
        assert exported["home"] == "."
        assert exported["project_name"] == "nightly_package"
        assert bundle.read("subject/semantic_models/sales/orders.yml") == model.read_bytes()
        assert exported["providers"]["openai"]["api_key"].startswith("${")
        assert bundle.read("guide.md") == b"example project guide"
        assert "scripts/rebuild_kb.sh" in bundle.namelist()
        assert ".env" not in bundle.namelist()
        assert all(credential.encode() not in bundle.read(name) for name in bundle.namelist())
