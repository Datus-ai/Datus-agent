"""Search the public SQLite documentation and read back a ranked result."""

from urllib.parse import urlparse

import pytest

from datus.configuration.agent_config import AgentConfig
from datus.tools.func_tool.web_tool import WebTool


@pytest.mark.nightly
def test_search_and_fetch_published_document(tmp_path):
    config = AgentConfig(nodes={}, home=str(tmp_path), project_root=str(tmp_path), skip_init_dirs=True)
    web = WebTool(config)
    search = web.web_search(["SQLite SQL SELECT syntax"], include_domains=["sqlite.org"])
    assert search.success == 1, search.error
    candidates = [
        row
        for row in search.result["results"]
        if (urlparse(row["url"]).hostname or "").removeprefix("www.") == "sqlite.org"
    ]
    assert candidates, "Tavily returned no SQLite documentation"
    page = web.web_fetch(candidates[0]["url"])
    assert page.success == 1, page.error
    assert page.result["title"] and "select" in page.result["content"].lower()
