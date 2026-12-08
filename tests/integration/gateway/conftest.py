"""Keep credentials out of manual IM test reports, including SDK traceback frames."""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    with pytest.MonkeyPatch.context() as patch:
        if item.path.name == "test_live_channels.py":
            patch.setattr(item.config.option, "showlocals", False)
        return (yield)
