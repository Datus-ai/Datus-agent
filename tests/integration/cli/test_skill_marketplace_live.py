"""Town round trip on a disposable CI marketplace with writable metadata and bundle storage."""

import json
import os
from uuid import uuid4

import httpx
import pytest


@pytest.mark.nightly
@pytest.mark.timeout(300)
def test_town_skill_publish_install_update_remove(managed_plugin_runtime, tmp_path, monkeypatch):
    """Publish two versions, check independent public CLI invocations and clean up the test-owned listing."""
    required = ("DATUS_TEST_TOWN_URL", "DATUS_TEST_TOWN_EMAIL", "DATUS_TEST_TOWN_PASSWORD")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        pytest.fail("Disposable Town marketplace requires " + ", ".join(missing), pytrace=False)
    url = os.environ["DATUS_TEST_TOWN_URL"].rstrip("/")
    name = "nightly-" + uuid4().hex[:16]
    source = tmp_path / "source"
    source.mkdir()
    (source / "references").mkdir()
    install = managed_plugin_runtime.home / ".datus" / "skills" / name
    auth_file = managed_plugin_runtime.home / ".datus" / "marketplace_auth.json"
    monkeypatch.setenv("COLUMNS", "150")

    def skill(*args, **kwargs):
        __tracebackhide__ = True
        return managed_plugin_runtime.run("skill", *args, "--marketplace", url, timeout=70, **kwargs).stdout

    def write_version(version):
        (source / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Nightly marketplace round trip\nversion: {version}\n---\n"
            "Read the packaged reference.\n"
        )
        (source / "references" / "version.txt").write_text(version)

    # Feed the login secret through stdin to avoid exposing it in process listings and failure commands.
    skill(
        "login",
        "--email",
        os.environ["DATUS_TEST_TOWN_EMAIL"],
        stdin=os.environ["DATUS_TEST_TOWN_PASSWORD"] + "\n",
        sensitive_stdin=True,
    )
    try:
        assert auth_file.is_file(), "Town login did not persist credentials"
        # The public CLI removes local installs. Remote fixture teardown uses Town's authenticated skills API.
        with httpx.Client(
            base_url=url,
            headers={"Authorization": "Bearer " + json.loads(auth_file.read_text())[url]["token"]},
            timeout=30,
        ) as api:
            remote = f"/api/skills/{name}"
            assert api.get(remote).status_code == 404
            try:
                write_version("1.0.0")
                skill("publish", str(source))
                assert f"{name} v1.0.0" in skill("search", name)
                assert f"Marketplace: {name} v1.0.0" in skill("info", name)
                skill("install", name, "1.0.0")
                assert (install / "references/version.txt").read_text() == "1.0.0"
                assert (install / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()

                write_version("1.1.0")
                skill("publish", str(source))
                assert api.get(remote).json()["latest_version"] == "1.1.0"
                skill("update")
                updated_version = (install / "references/version.txt").read_text()
                updated_doc_matches = (install / "SKILL.md").read_bytes() == (source / "SKILL.md").read_bytes()
                skill("remove", name)
                listed_after_removal = name in skill("list")
                assert api.get(remote).status_code == 200
                assert (updated_version, updated_doc_matches, listed_after_removal) == ("1.1.0", True, False)
            finally:
                assert api.delete(remote).status_code in (204, 404)
                assert api.get(remote).status_code == 404
    finally:
        skill("logout")
        if url in json.loads(auth_file.read_text()):
            pytest.fail("Town logout retained CI credentials", pytrace=False)
