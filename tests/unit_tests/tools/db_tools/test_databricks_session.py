"""Exercise the weekly warehouse connection without a driver or credentials."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from tests.integration.adapters.test_databricks import connect_warehouse, warehouse_config

RESOURCE_ERROR = "BAD_REQUEST: Cannot create the resource, please try again later."


class RequestError(Exception):
    pass


class UnsafeToRetryError(RequestError):
    pass


@pytest.fixture
def driver():
    return SimpleNamespace(connect=Mock(), exc=SimpleNamespace(RequestError=RequestError))


def test_strict_weekly_run_requires_opt_in_before_loading_the_driver(monkeypatch):
    monkeypatch.delenv("ADAPTERS_DATABRICKS", raising=False)
    monkeypatch.setenv("DATUS_STRICT_NIGHTLY_REQUIREMENTS", "1")
    with pytest.raises(RuntimeError, match="ADAPTERS_DATABRICKS=1 not set"):
        warehouse_config.__wrapped__()


def test_session_recovers_from_resource_error_before_opening_a_cursor(driver):
    connection = Mock()
    driver.connect.side_effect = [RequestError(f"Error during request to server: {RESOURCE_ERROR}"), connection]
    with patch("time.sleep") as sleep:
        assert connect_warehouse(driver, Mock()) is connection
    sleep.assert_called_once_with(5)
    assert driver.connect.call_count == 2
    assert driver.connect.call_args_list[0] == driver.connect.call_args_list[1]
    connection.cursor.assert_not_called()


def test_session_raises_last_resource_error_after_bounded_waits(driver):
    errors = [RequestError(RESOURCE_ERROR) for _ in range(3)]
    driver.connect.side_effect = errors
    with patch("time.sleep") as sleep, pytest.raises(RequestError) as exc:
        connect_warehouse(driver, Mock())
    assert exc.value is errors[-1]
    assert sleep.call_args_list == [call(5), call(15)]
    assert driver.connect.call_count == 3


@pytest.mark.parametrize(
    "error",
    [
        RequestError("BAD_REQUEST: invalid warehouse"),
        RequestError("Unauthorized"),
        ValueError(RESOURCE_ERROR),
        UnsafeToRetryError(RESOURCE_ERROR),
    ],
)
def test_other_connection_failures_propagate_immediately(driver, error):
    driver.connect.side_effect = error
    with patch("time.sleep") as sleep, pytest.raises(type(error)) as exc:
        connect_warehouse(driver, Mock())
    assert exc.value is error
    driver.connect.assert_called_once()
    sleep.assert_not_called()
