"""Require receiver acknowledgement for a unique span sent by the Datus OTLP adapter."""

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytestmark = [pytest.mark.nightly, pytest.mark.product_e2e]

PROVIDER_ENV = {
    "langsmith": (
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_ENDPOINT",
    ),
    "braintrust": (
        "BRAINTRUST_API_KEY",
        "BRAINTRUST_PROJECT_ID",
        "BRAINTRUST_PROJECT_NAME",
        "BRAINTRUST_PARENT",
        "BRAINTRUST_REGION",
        "BRAINTRUST_API_URL",
        "BRAINTRUST_OTEL_ENDPOINT",
    ),
    "datadog": ("DD_OTLP_TRACES_ENDPOINT", "DATADOG_OTLP_TRACES_ENDPOINT", "DD_API_KEY", "DATADOG_API_KEY"),
    "otlp": ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_HEADERS"),
}


def export_and_check(backend):
    from google.protobuf.json_format import Parse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
        ExportTraceServiceResponse,
    )

    from datus.observability.config import ObservabilityConfig
    from datus.observability.manager import ObservabilityManager

    adapter = {"type": backend, "timeout": 12}
    if backend == "otlp":
        adapter["endpoint"] = os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"]
    elif backend == "datadog":
        endpoint = urlsplit(os.getenv("DD_OTLP_TRACES_ENDPOINT") or os.getenv("DATADOG_OTLP_TRACES_ENDPOINT", ""))
        assert endpoint.scheme in {"http", "https"} and endpoint.hostname, (
            "Set DD_OTLP_TRACES_ENDPOINT to the dedicated Datadog Agent's OTLP HTTP trace receiver"
        )

    cfg = ObservabilityConfig.from_dict(
        {"tracing": {"enabled": True, "service_name": "datus-nightly", "capture_content": False, "adapters": [adapter]}}
    )
    manager = ObservabilityManager()
    assert manager.configure(cfg), f"Could not initialize {backend}; verify its receiver and credentials"
    run = uuid.uuid4().hex
    name = f"datus.nightly.export.{run}"
    acknowledgements = []

    def observe(data, status_code, content, content_type):
        # Match the serialized span so unrelated successful requests cannot satisfy this case.
        batch = ExportTraceServiceRequest.FromString(data)
        for resource in batch.resource_spans:
            for scope in resource.scope_spans:
                for sent in scope.spans:
                    if sent.name != name or sent.trace_id.hex() != trace_id or sent.span_id.hex() != span_id:
                        continue
                    if not any(a.key == "datus.nightly.run" and a.value.string_value == run for a in sent.attributes):
                        continue
                    if status_code != 200:
                        continue
                    if content and "json" in content_type:
                        ack = Parse(content.decode("utf-8"), ExportTraceServiceResponse())
                    else:
                        ack = ExportTraceServiceResponse.FromString(content)
                    acknowledgements.append(ack.partial_success.rejected_spans)

    try:
        exporter = manager.adapters[0]._processor.span_exporter
        if hasattr(exporter, "_client"):
            # The locked SDK uses its HTTP transport interface. Leave the real
            # transport in place and inspect the bytes returned by the receiver.
            transport = exporter._client._transport
            send = transport.request

            def observed_request(method, url, **kwargs):
                response = send(method, url, **kwargs)
                if response.status_code == 200:
                    observe(
                        kwargs["data"],
                        response.status_code,
                        response.content(),
                        response.headers().get("content-type", ""),
                    )
                return response

            transport.request = observed_request
        else:
            # Earlier supported SDKs export through a requests session.
            def response_hook(response, **_kwargs):
                observe(
                    response.request.body,
                    response.status_code,
                    response.content,
                    response.headers.get("Content-Type", ""),
                )

            exporter._session.hooks["response"].append(response_hook)
        with manager.span(name, {"datus.nightly.run": run}, run_id=run) as span:
            assert span is not None and span.is_recording()
            context = span.get_span_context()
            trace_id = f"{context.trace_id:032x}"
            span_id = f"{context.span_id:016x}"
        manager.flush()
        return {"trace_id": trace_id, "span_id": span_id, "rejected_spans": acknowledgements}
    finally:
        manager.shutdown()


@contextmanager
def local_collector(tmp_path):
    # Use a published Collector with a local debug exporter. Random host port,
    # container name, and config keep concurrent checkouts independent.
    config = tmp_path / "otelcol.yaml"
    config.write_text(
        "receivers:\n  otlp:\n    protocols:\n      http:\n        endpoint: 0.0.0.0:4318\n"
        "exporters:\n  debug: {}\n"
        "service:\n  pipelines:\n    traces:\n      receivers: [otlp]\n      exporters: [debug]\n"
    )
    name = f"datus-nightly-otel-{uuid.uuid4().hex}"
    image = (
        "otel/opentelemetry-collector:0.121.0@sha256:5fdfd70f8e54b0dfb1ce3f403978a56054aba49a2922b6b118bb30d301812cde"
    )
    container = subprocess.check_output(
        [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--name",
            name,
            "--publish",
            "127.0.0.1::4318",
            "--volume",
            f"{config}:/etc/otelcol/config.yaml:ro",
            image,
        ],
        text=True,
        timeout=180,
    ).strip()
    try:
        binding = subprocess.check_output(["docker", "port", container, "4318/tcp"], text=True, timeout=10).strip()
        host, port = binding.rsplit(":", 1)
        assert host == "127.0.0.1", binding
        deadline = time.monotonic() + 20
        while True:
            try:
                with socket.create_connection((host, int(port)), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        yield f"http://{binding}/v1/traces"
    finally:
        remove_collector(container)


def remove_collector(container):
    # A timed-out Docker client can leave the daemon still removing the container.
    # Confirm its absence even when the CLI reports a timeout or an already-removed ID.
    for _ in range(2):
        try:
            subprocess.run(["docker", "rm", "--force", container], timeout=30, capture_output=True)
        except subprocess.TimeoutExpired:
            pass
        remaining = subprocess.check_output(
            ["docker", "container", "ls", "--all", "--quiet", "--no-trunc", "--filter", f"id={container}"],
            timeout=20,
            text=True,
        ).strip()
        if not remaining:
            return
    raise RuntimeError(f"Could not remove the nightly OTLP collector {container}")


def check_receiver_environment(backend):
    requirements = {
        "langsmith": [("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")],
        "braintrust": [
            ("BRAINTRUST_API_KEY",),
            ("BRAINTRUST_PARENT", "BRAINTRUST_PROJECT_ID", "BRAINTRUST_PROJECT_NAME"),
        ],
        "datadog": [("DD_OTLP_TRACES_ENDPOINT", "DATADOG_OTLP_TRACES_ENDPOINT")],
    }
    missing = [
        " or ".join(names)
        for names in requirements.get(backend, ())
        if not any(os.environ.get(name, "").strip() for name in names)
    ]
    if missing:
        raise RuntimeError(f"{backend} trace receiver missing required environment: {'; '.join(missing)}")


def run_export_worker(backend, tmp_path, receipt, local_url):
    check_receiver_environment(backend)
    repo = Path(__file__).resolve().parents[3]
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(repo),
        **{key: os.environ[key] for key in PROVIDER_ENV[backend] if os.environ.get(key)},
    }
    if local_url:
        env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = local_url
        env.pop("OTEL_EXPORTER_OTLP_TRACES_HEADERS", None)
    try:
        # Child SDK errors may include request headers. Do not attach child output
        # or the credentials passed to Popen to pytest's --showlocals traceback.
        subprocess.run(
            [sys.executable, "-m", "tests.integration.tools.test_live_trace_export", backend, str(receipt)],
            cwd=tmp_path,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=75,
            check=True,
        )
        return
    except subprocess.CalledProcessError as error:
        failure = f"exited with status {error.returncode}"
    except subprocess.TimeoutExpired:
        failure = "timed out after 75 seconds"
    except OSError as error:
        failure = f"could not start ({type(error).__name__})"
    finally:
        env.clear()
    raise RuntimeError(f"{backend} trace export {failure}. Check the receiver and {', '.join(PROVIDER_ENV[backend])}.")


@pytest.mark.parametrize("backend", PROVIDER_ENV)
def test_receiver_accepts_span(backend, tmp_path):
    # Global OTel providers can only be installed once per interpreter.
    use_local = backend == "otlp" and not os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    with local_collector(tmp_path) if use_local else nullcontext() as local_url:
        receipt = tmp_path / "receipt.json"
        run_export_worker(backend, tmp_path, receipt, local_url)
        ack = json.loads(receipt.read_text())
        assert ack["rejected_spans"] == [0], f"{backend} failed to acknowledge {ack}"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(export_and_check(sys.argv[1])))
