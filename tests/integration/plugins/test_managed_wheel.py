"""Check the managed CLI lifecycle with an offline, provider-independent wheel."""

import zipfile

import pytest


@pytest.mark.nightly
def test_managed_wheel_lifecycle(managed_plugin_runtime, tmp_path):
    wheel = tmp_path / "datus_demo_plugin-1.0.0-py3-none-any.whl"
    dist = "datus_demo_plugin-1.0.0.dist-info"
    payload = {
        "datus_demo_plugin/__init__.py": "",
        "datus_demo_plugin/datus-plugin.yml": "manifest_version: 1\n",
        f"{dist}/METADATA": "Metadata-Version: 2.1\nName: datus-demo-plugin\nVersion: 1.0.0\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist}/entry_points.txt": "[datus.plugins]\nwheel-demo = datus_demo_plugin\n",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, content in payload.items():
            archive.writestr(path, content)
        archive.writestr(f"{dist}/RECORD", "".join(f"{path},,\n" for path in [*payload, f"{dist}/RECORD"]))

    runtime = managed_plugin_runtime
    assert "wheel-demo" not in runtime.run("plugin", "list").stdout
    runtime.install(wheel)
    assert "wheel-demo" in runtime.run("plugin", "list").stdout
    runtime.run("plugin", "uninstall", "wheel-demo")
    assert "wheel-demo" not in runtime.run("plugin", "list").stdout
