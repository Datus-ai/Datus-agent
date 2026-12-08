"""Failure paths for the live OTLP worker and its owned collector."""

import subprocess
import traceback

import pytest

from tests.integration.tools import test_live_trace_export as live


@pytest.mark.parametrize("failure", ["timeout", "nonzero"])
def test_worker_failure_does_not_expose_provider_environment(monkeypatch, tmp_path, failure):
    secret = "nightly-regression-credential"
    monkeypatch.setenv("LANGSMITH_API_KEY", secret)

    def failed_worker(command, **kwargs):
        assert kwargs["env"]["LANGSMITH_API_KEY"] == secret
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 75, stderr=secret)
        raise subprocess.CalledProcessError(12, command, stderr=secret)

    monkeypatch.setattr(subprocess, "run", failed_worker)
    with pytest.raises(RuntimeError) as raised:
        live.run_export_worker("langsmith", tmp_path, tmp_path / "receipt", None)
    frame = raised.value.__traceback__.tb_next
    rendered = "".join(
        traceback.TracebackException(type(raised.value), raised.value, frame, capture_locals=True).format()
    )
    assert secret not in rendered
    assert raised.value.__context__ is None
    assert ("timed out" if failure == "timeout" else "status 12") in rendered


@pytest.mark.parametrize("leftovers", [(False,), (True, False), (True, True)])
def test_cleanup_after_timeout_requires_confirmed_absence(monkeypatch, leftovers):
    container = "1" * 64
    requests = []

    def remove(args, **_kwargs):
        assert args == ["docker", "rm", "--force", container]
        requests.append("remove")
        raise subprocess.TimeoutExpired(args, 30)

    remaining = iter(leftovers)

    def inspect(args, **_kwargs):
        assert args[-1] == f"id={container}"
        requests.append("inspect")
        return container if next(remaining) else ""

    monkeypatch.setattr(subprocess, "run", remove)
    monkeypatch.setattr(subprocess, "check_output", inspect)
    if all(leftovers):
        with pytest.raises(RuntimeError, match="Could not remove"):
            live.remove_collector(container)
    else:
        live.remove_collector(container)
    assert requests == ["remove", "inspect"] * len(leftovers)


@pytest.mark.parametrize(
    "backend,missing",
    [
        ("langsmith", "LANGSMITH_API_KEY or LANGCHAIN_API_KEY"),
        ("braintrust", "BRAINTRUST_API_KEY; BRAINTRUST_PARENT or BRAINTRUST_PROJECT_ID or BRAINTRUST_PROJECT_NAME"),
        ("datadog", "DD_OTLP_TRACES_ENDPOINT or DATADOG_OTLP_TRACES_ENDPOINT"),
    ],
)
def test_missing_receiver_settings_identified_before_start(monkeypatch, tmp_path, backend, missing):
    for name in live.PROVIDER_ENV[backend]:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError) as raised:
        live.run_export_worker(backend, tmp_path, tmp_path / "receipt", None)
    assert str(raised.value) == f"{backend} trace receiver missing required environment: {missing}"
