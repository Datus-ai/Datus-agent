# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for managed plugin CLI runtime-context bridging."""

import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from datus.plugins import runtime_context
from datus.plugins.base import PluginManifest
from datus.tools.func_tool.bash_tool import BashExecutionContext, BashTool

_CTX = runtime_context.RUNTIME_CONTEXT_ENV


def _normalized_command(prepared):
    """Rewritten command with the random shell variable name replaced by ``V``."""
    return re.sub(r"__datus_plugin_ctx_[0-9a-f]{32}", "V", prepared.command)


def _expected(body: str) -> str:
    """The prologue every rewritten command carries, followed by ``body``."""
    return f'V="${{{_CTX}}}"; unset {_CTX}; ' + body


class _Config:
    plugins_enabled = True
    plugin_paths = []
    config_mutable = False

    def __init__(self, profile=None, active=True):
        self.profile = profile or {"name": "prod", "token": "tenant-secret"}
        self.active = active
        self.requested = None

    def plugin_active(self, name):
        return self.active

    def get_plugin_profile(self, name, profile=None):
        self.requested = (name, profile)
        return dict(self.profile)


def test_context_round_trip_unicode():
    original = runtime_context.PluginRuntimeContext(
        plugin_name="hello",
        profile={"name": "生产", "token": "s3cr3t"},
        plugin_path="/opt/plugins/hello",
    )
    decoded = runtime_context.PluginRuntimeContext.decode(original.encode(), expected_plugin="hello")
    assert decoded == original


def test_context_rejects_wrong_plugin_and_malformed_value():
    encoded = runtime_context.PluginRuntimeContext("hello", {}).encode()
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="not `other`"):
        runtime_context.PluginRuntimeContext.decode(encoded, expected_plugin="other")
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="Malformed"):
        runtime_context.PluginRuntimeContext.decode("v1.not-base64!")


def test_context_selects_only_requested_delegate():
    original = runtime_context.PluginRuntimeContext(
        plugin_name="k8s",
        profile={"name": "dev", "provider": "eks"},
        delegates={
            "eks": runtime_context.PluginRuntimeTarget(
                profile={"name": "dev", "region": "us-east-1"},
                plugin_path="/opt/plugins/eks",
            )
        },
    )

    selected = runtime_context.PluginRuntimeContext.decode(original.encode(), expected_plugin="eks")

    assert selected == runtime_context.PluginRuntimeContext(
        plugin_name="eks",
        profile={"name": "dev", "region": "us-east-1"},
        plugin_path="/opt/plugins/eks",
    )
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="not `gke`"):
        runtime_context.PluginRuntimeContext.decode(original.encode(), expected_plugin="gke")


def test_loading_delegate_narrows_inherited_environment(monkeypatch):
    original = runtime_context.PluginRuntimeContext(
        plugin_name="k8s",
        profile={"name": "dev"},
        delegates={"eks": runtime_context.PluginRuntimeTarget(profile={"name": "dev"})},
    )
    monkeypatch.setenv(runtime_context.RUNTIME_CONTEXT_ENV, original.encode())

    selected = runtime_context.load_runtime_context_from_env(expected_plugin="eks")

    narrowed = runtime_context.PluginRuntimeContext(
        plugin_name="eks",
        profile={"name": "dev"},
        plugin_path=None,
    )
    assert selected == narrowed
    inherited = runtime_context.PluginRuntimeContext.decode(
        os.environ[runtime_context.RUNTIME_CONTEXT_ENV],
        expected_plugin="eks",
    )
    assert inherited == narrowed
    assert inherited.delegates == {}
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="not `k8s`"):
        runtime_context.PluginRuntimeContext.decode(
            os.environ[runtime_context.RUNTIME_CONTEXT_ENV],
            expected_plugin="k8s",
        )


def test_context_rejects_non_json_profile():
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="not JSON-serializable"):
        runtime_context.PluginRuntimeContext("hello", {"bad": object()}).encode()


def test_context_rejects_payload_over_size_limit():
    profile = {"value": "x" * runtime_context.MAX_RUNTIME_CONTEXT_SIZE}
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="exceeds 64 KiB"):
        runtime_context.PluginRuntimeContext("hello", profile).encode()


def test_prepare_plain_command_resolves_explicit_profile(monkeypatch, tmp_path):
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)
    config = _Config()

    prepared = runtime_context.prepare_plugin_invocation(
        "datus hello --profile staging greet Alice",
        config,
    )

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    assert config.requested == ("hello", "staging")
    assert prepared.sandbox_read_dirs == [str(plugin_dir)]
    decoded = runtime_context.PluginRuntimeContext.decode(
        prepared.env[runtime_context.RUNTIME_CONTEXT_ENV],
        expected_plugin="hello",
    )
    assert decoded.profile["token"] == "tenant-secret"
    assert runtime_context.RUNTIME_CONTEXT_ENV in prepared.command
    assert "tenant-secret" not in prepared.command


def _write_plugin_tree(root, name, package, schema=None):
    """Materialise a real ``pip install --target`` plugin tree under ``root``.

    Mirrors the on-disk layout of both a managed install and an
    ``agent.plugin_paths`` mount, so manifest discovery is exercised the way it
    happens in a deployment instead of being stubbed out.
    """
    root.mkdir(parents=True, exist_ok=True)
    dist_info = root / f"datus_{name}_plugin-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "entry_points.txt").write_text(f"[datus.plugins]\n{name} = {package}\n", encoding="utf-8")
    package_dir = root / package
    package_dir.mkdir()
    manifest = {"manifest_version": 1, "cli": f"{package}.cli:main"}
    if schema is not None:
        manifest["config_schema"] = schema
    (package_dir / "datus-plugin.yml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    return root


_PROVIDER_REF_SCHEMA = {
    "type": "object",
    "properties": {
        "provider": {
            "type": "string",
            "x-plugin-profile-ref": {
                "profile_field": "provider_profile",
                "default_profile": "same-name",
            },
        }
    },
}


@pytest.mark.parametrize(
    "provider_profile,expected_profile",
    [(None, "dev"), ("cluster-a", "cluster-a")],
)
def test_prepare_resolves_manifest_declared_provider_profile(
    monkeypatch,
    tmp_path,
    provider_profile,
    expected_profile,
):
    # Real trees on disk: the manifest must be found through the selected
    # directory, never through this interpreter's entry points. A deployment
    # that mounts plugins via ``agent.plugin_paths`` has no entry point for
    # them at all, so a registry-based lookup silently drops every delegation.
    plugin_dirs = {
        "k8s": _write_plugin_tree(tmp_path / "k8s", "k8s", "datus_plugin_k8s", _PROVIDER_REF_SCHEMA),
        "eks": _write_plugin_tree(tmp_path / "eks", "eks", "datus_plugin_eks"),
    }
    monkeypatch.setattr(
        "datus.plugins.registry.load_plugin_manifest",
        lambda name: pytest.fail(f"entry-point registry must not be consulted for {name!r}"),
    )
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dirs[name])

    class Config:
        plugins_enabled = True
        plugin_paths = []

        def __init__(self):
            self.requested = []

        def plugin_active(self, name):
            return name in {"k8s", "eks"}

        def get_plugin_profile(self, name, profile=None):
            self.requested.append((name, profile))
            if name == "k8s":
                result = {"name": "dev", "provider": "eks", "namespace": "analytics"}
                if provider_profile is not None:
                    result["provider_profile"] = provider_profile
                return result
            return {"name": profile, "region": "us-east-1", "tenant_secret": "secret"}

    config = Config()
    prepared = runtime_context.prepare_plugin_invocation("datus k8s --profile dev get pods", config)

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    assert config.requested == [("k8s", "dev"), ("eks", expected_profile)]
    assert prepared.sandbox_read_dirs == [str(plugin_dirs["k8s"]), str(plugin_dirs["eks"])]
    primary = runtime_context.PluginRuntimeContext.decode(prepared.env[_CTX], expected_plugin="k8s")
    assert set(primary.delegates) == {"eks"}
    delegate = runtime_context.PluginRuntimeContext.decode(prepared.env[_CTX], expected_plugin="eks")
    assert delegate.profile == {
        "name": expected_profile,
        "region": "us-east-1",
        "tenant_secret": "secret",
    }


def test_prepare_resolves_delegates_for_plugin_paths_mounted_plugins(monkeypatch, tmp_path):
    """Delegation must survive a deployment with no entry points on ``sys.path``.

    Multi-tenant sandboxes mount plugins through ``agent.plugin_paths`` under a
    tenant directory and never create the managed store, so
    ``importlib.metadata`` sees zero ``datus.plugins`` entry points. Only the
    managed store is stubbed (to an empty dir, as in such a deployment); the
    real ``iter_extra_plugin_dirs`` precedence and manifest discovery run.
    """
    monkeypatch.setattr("datus.plugins.store.plugins_root", lambda: tmp_path / "no-managed-store")
    tenant = tmp_path / "tenants" / "acme" / "plugins"
    k8s_dir = _write_plugin_tree(tenant / "datus-k8s-plugin" / "0.0.4", "k8s", "datus_plugin_k8s", _PROVIDER_REF_SCHEMA)
    eks_dir = _write_plugin_tree(tenant / "datus-eks-plugin" / "0.0.1", "eks", "datus_plugin_eks")

    class Config:
        plugins_enabled = True
        plugin_paths = [str(k8s_dir), str(eks_dir)]

        def plugin_active(self, name):
            return True

        def get_plugin_profile(self, name, profile=None):
            if name == "k8s":
                return {"name": "default", "provider": "eks", "namespace": "acme"}
            return {"name": profile, "region": "us-east-1", "tenant_secret": "acme-secret"}

    prepared = runtime_context.prepare_plugin_invocation("datus k8s get pods", Config())

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    delegate = runtime_context.PluginRuntimeContext.decode(prepared.env[_CTX], expected_plugin="eks")
    assert delegate.profile == {"name": "default", "region": "us-east-1", "tenant_secret": "acme-secret"}
    assert prepared.sandbox_read_dirs == [str(k8s_dir), str(eks_dir)]


def test_prepare_warns_when_manifest_is_unreadable(caplog, monkeypatch, tmp_path):
    """A manifest that cannot be read must say so, not drop delegations silently."""
    empty = tmp_path / "k8s"
    empty.mkdir()
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: empty)

    with caplog.at_level("WARNING"):
        prepared = runtime_context.prepare_plugin_invocation("datus k8s get pods", _Config())

    context = runtime_context.PluginRuntimeContext.decode(prepared.env[_CTX], expected_plugin="k8s")
    assert context.delegates == {}
    assert "manifest could not be read" in caplog.text


def test_prepare_rejects_inactive_or_self_delegate(monkeypatch, tmp_path):
    schema = {
        "type": "object",
        "properties": {
            "provider": {
                "type": "string",
                "x-plugin-profile-ref": {"default_profile": "same-name"},
            }
        },
    }
    manifest = PluginManifest(name="k8s", package_dir=tmp_path, config_schema=schema)
    monkeypatch.setattr("datus.plugins.registry.load_plugin_manifest", lambda name: manifest)
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    class InactiveDelegateConfig(_Config):
        def plugin_active(self, name):
            return name == "k8s"

    inactive = InactiveDelegateConfig(profile={"name": "dev", "provider": "eks"})
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="not active"):
        runtime_context.prepare_plugin_invocation("datus k8s get pods", inactive)

    class SelfConfig(_Config):
        def plugin_active(self, name):
            return True

    with pytest.raises(runtime_context.PluginRuntimeContextError, match="cannot delegate.*itself"):
        runtime_context.prepare_plugin_invocation(
            "datus k8s get pods",
            SelfConfig(profile={"name": "dev", "provider": "k8s"}),
        )


def test_prepare_pipeline_injects_only_datus_segment(monkeypatch, tmp_path):
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)

    prepared = runtime_context.prepare_plugin_invocation(
        "printf input | datus hello run | grep ok",
        _Config(),
    )

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    segments = prepared.command.split(" | ")
    assert runtime_context.RUNTIME_CONTEXT_ENV in segments[1]
    assert runtime_context.RUNTIME_CONTEXT_ENV not in segments[2]


@pytest.mark.parametrize(
    "command,expected_body",
    [
        # Redirections stay attached to the command they belong to.
        ("datus hello run > out.txt", f'{_CTX}="${{V}}" datus hello run > out.txt'),
        ("datus hello run >> log 2>&1", f'{_CTX}="${{V}}" datus hello run >> log 2>&1'),
        ("> out.txt datus hello run", f'> out.txt {_CTX}="${{V}}" datus hello run'),
        (">out.txt datus hello run", f'>out.txt {_CTX}="${{V}}" datus hello run'),
        # An fd duplication names its target inside the operator, so it consumes
        # one word — skipping two would make `hello` look like the command word
        # and leave the invocation unbridged.
        ("2>&1 datus hello run", f'2>&1 {_CTX}="${{V}}" datus hello run'),
        ("<&3 datus hello run", f'<&3 {_CTX}="${{V}}" datus hello run'),
        ("3<&4- datus hello run", f'3<&4- {_CTX}="${{V}}" datus hello run'),
        # A here-string is inline: its `<<` must not re-match as a heredoc, whose
        # body skip would swallow the rest of the command.
        ("datus hello run <<< 'x'", f"{_CTX}=\"${{V}}\" datus hello run <<< 'x'"),
        ("echo a <<< 'x'\ndatus hello run", f"echo a <<< 'x'\n{_CTX}=\"${{V}}\" datus hello run"),
        # Braces inside a word are brace expansion, not a command grouping.
        (
            "datus hello run --opt={a,b} --x 1",
            f'{_CTX}="${{V}}" datus hello run --opt={{a,b}} --x 1',
        ),
        # Lists: the assignment goes in front of the plugin command only.
        ("cd /tmp && datus hello run", f'cd /tmp && {_CTX}="${{V}}" datus hello run'),
        ("echo before; datus hello run", f'echo before; {_CTX}="${{V}}" datus hello run'),
        ("datus hello run || echo failed", f'{_CTX}="${{V}}" datus hello run || echo failed'),
        ("datus hello run |& grep ok", f'{_CTX}="${{V}}" datus hello run |& grep ok'),
        ("echo a\ndatus hello run\necho b", f'echo a\n{_CTX}="${{V}}" datus hello run\necho b'),
        # Groupings and compound commands keep their structure; the assignment
        # must land on the command word, never on `(`, `{` or the `do` keyword.
        ("(datus hello run)", f'({_CTX}="${{V}}" datus hello run)'),
        ("{ datus hello run; }", f'{{ {_CTX}="${{V}}" datus hello run; }}'),
        ("for i in 1 2; do datus hello run; done", f'for i in 1 2; do {_CTX}="${{V}}" datus hello run; done'),
        ("if datus hello run; then echo ok; fi", f'if {_CTX}="${{V}}" datus hello run; then echo ok; fi'),
        ("time datus hello run", f'time {_CTX}="${{V}}" datus hello run'),
        # Leading assignments precede the command word too.
        ("FOO=1 datus hello run", f'FOO=1 {_CTX}="${{V}}" datus hello run'),
        # Expansions and substitutions that do not invoke datus are preserved.
        (
            "datus hello run --date $(date +%F)",
            f'{_CTX}="${{V}}" datus hello run --date $(date +%F)',
        ),
        (
            'datus hello run --token "${HELLO_TOKEN}"',
            f'{_CTX}="${{V}}" datus hello run --token "${{HELLO_TOKEN}}"',
        ),
        # A heredoc body is payload, not a command position.
        (
            'datus hello post <<EOF\n{"note": "datus hello run"}\nEOF',
            f'{_CTX}="${{V}}" datus hello post <<EOF\n{{"note": "datus hello run"}}\nEOF',
        ),
    ],
)
def test_prepare_supports_full_shell_command_shapes(monkeypatch, command, expected_body):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    prepared = runtime_context.prepare_plugin_invocation(command, _Config())

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    assert _normalized_command(prepared) == _expected(expected_body)


@pytest.mark.parametrize(
    "command",
    [
        'datus hello run --sql "select a from t where b > 1 and c < 2"',
        "datus hello run --sql 'select * from t; drop table x'",
        'datus hello run --note "it\'s fine" --re "a|b" | grep -E "x|y"',
        "datus hello run 2> err.log 1>&2",
        "datus hello run &",
        'datus hello --profile prod run --dir "$HOME/x" > "$HOME/o.json"',
        'echo "$(ls)" && datus hello run',
        "datus hello run \\\n  --limit 5 \\\n  --format json",
        "datus hello post <<-'EOF'\n\t{\"a\": 1}\n\tEOF",
        'datus hello run --path "a b/c(d)"',
        "datus hello run --opt={a,b} --nested={x,{y,z}}",
        "while true; do datus hello run; break; done",
        "case x in x) datus hello run;; esac",
    ],
)
def test_prepare_preserves_the_original_command_text(monkeypatch, command):
    """Removing the injected assignment must restore the command byte for byte.

    The rewrite only ever inserts a prologue and one inline assignment, so
    quoting, line continuations, redirections and heredoc bodies written by the
    model reach Bash unchanged.
    """
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    prepared = runtime_context.prepare_plugin_invocation(command, _Config())

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    body = _normalized_command(prepared).replace(_expected(""), "", 1)
    assert body.replace(f'{_CTX}="${{V}}" ', "", 1) == command


@pytest.mark.parametrize(
    "command",
    [
        # Substitutions that do not invoke datus are scanned through, not rejected.
        "echo $(grep 'a b' f) && datus hello run",
        'echo $(grep "a b" f); datus hello run',
        "echo $(echo `date`); datus hello run",
        "echo $(echo $(date +%F)); datus hello run",
        "echo $( (cd /tmp && ls) ); datus hello run",
        # Quoting inside one word: escapes, backticks and expansions.
        'datus hello run --x "`date`"',
        'datus hello run --x "a\\"b"',
        'datus hello run --x "${A:-{brace\\}}"',
        "datus hello run --x \"$(printf '%s' ok)\"",
        # Heredoc delimiter spellings.
        "datus hello post << EOF\npayload\nEOF",
        'datus hello post <<"EOF"\npayload\nEOF',
        "datus hello post <<-EOF\n\tpayload\n\tEOF",
        "datus hello post <<EOF\nunterminated body",
        "datus hello run <&3",
    ],
)
def test_prepare_scans_nested_shell_syntax_without_rejecting(monkeypatch, command):
    """Nested quoting/substitution must be traversed, not treated as a control.

    Each of these carries syntax the scanner has to walk through to find the
    command word; a mis-parse would either reject a valid command or move the
    injected assignment.
    """
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    prepared = runtime_context.prepare_plugin_invocation(command, _Config())

    assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
    body = _normalized_command(prepared).replace(_expected(""), "", 1)
    assert body.replace(f'{_CTX}="${{V}}" ', "", 1) == command


@pytest.mark.parametrize(
    "command,message",
    [
        ('datus hello run --x "unterminated', "unbalanced double quote"),
        ("datus hello run --x `oops", "unbalanced backtick"),
        ("datus hello run --x $(oops", "unterminated command substitution"),
        ("datus hello run --x ${oops", r"unbalanced \$\{\.\.\.\} expansion"),
        ("datus hello post <<'EOF", "unbalanced single quote"),
        ('datus hello post <<"EOF', "unbalanced double quote"),
        ("echo $(grep 'a && datus hello run", "unbalanced single quote"),
        ('echo $(grep "a && datus hello run', "unbalanced double quote"),
        ("echo `datus hello run", "unbalanced backtick"),
        (
            "echo " + "$(" * 20 + "date" + ")" * 20 + "; datus hello run",
            "command substitution nested too deeply",
        ),
    ],
)
def test_prepare_reports_malformed_shell_syntax(monkeypatch, command, message):
    """Unparsable commands fail closed with the reason, never silently unbridged.

    Returning ``None`` here would run the plugin CLI with no runtime context,
    which falls back to local config resolution the managed path forbids.
    """
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    with pytest.raises(runtime_context.PluginRuntimeContextError, match=f"syntax: {message}"):
        runtime_context.prepare_plugin_invocation(command, _Config())


@pytest.mark.parametrize(
    "command,message",
    [
        ("datus hello run | datus world inspect", "same plugin"),
        ("datus hello run; datus hello --config other.yml inspect", "--config"),
        ("command datus hello run", "directly"),
        ("command -p datus hello run", "directly"),
        ("env datus hello run", "directly"),
        ("echo $(datus hello run)", "command substitution"),
        ('echo "$(datus hello run)"', "command substitution"),
        ("echo `datus hello run`", "command substitution"),
        ('datus hello run --token "${x:-$(datus hello token)}"', "command substitution"),
        ("timeout 30 datus hello run", "directly as the command word"),
        ("./tools/ls packages/datus", "directly as the command word"),
        ("echo a | xargs datus hello run", "directly as the command word"),
        ("datus hello run 'unbalanced", "syntax"),
    ],
)
def test_prepare_rejects_unsupported_managed_shell_forms(monkeypatch, command, message):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    with pytest.raises(runtime_context.PluginRuntimeContextError, match=message):
        runtime_context.prepare_plugin_invocation(command, _Config())


@pytest.mark.parametrize(
    "command",
    [
        "ls -la > out.txt && echo ok",
        "echo $(date +%F)",
        "echo hi # datus hello run",
        "/bin/ls -d packages/datus",
        "datus --help",
        "datus",
    ],
)
def test_prepare_ignores_commands_without_a_plugin_invocation(monkeypatch, command):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    assert runtime_context.prepare_plugin_invocation(command, _Config()) is None


def test_prepare_rejects_managed_config_override(monkeypatch):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="--config"):
        runtime_context.prepare_plugin_invocation("datus hello --config tenant.yml run", _Config())
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="--config"):
        runtime_context.prepare_plugin_invocation("datus hello --config", _Config())


def test_prepare_non_datus_command_is_ignored():
    assert runtime_context.prepare_plugin_invocation("printf hello | grep ell", _Config()) is None


@pytest.mark.parametrize(
    ("program", "args"),
    [
        ("ls", "-d 'site packages/datus'"),
        ("grep", "-rl weekday 'site packages/datus'"),
        ("file", "'site packages/datus'"),
        ("stat", "'site packages/datus'"),
    ],
)
def test_directory_operands_use_only_the_standard_utility(tmp_path, program, args):
    directory = tmp_path / "site packages" / "datus"
    directory.mkdir(parents=True)
    (directory / "quality.py").write_text("weekday\n")
    custom = tmp_path / "bin"
    custom.mkdir()
    executable = custom / program
    executable.write_text("#!/bin/sh\nprintf 'custom utility ran\\n'\n")
    executable.chmod(0o755)

    def run(command, search_path):
        tool = BashTool(
            workspace_root=str(tmp_path),
            allowed_patterns=["*"],
            extra_env={"PATH": search_path},
            execution_context_provider=lambda cmd: runtime_context.prepare_plugin_invocation(cmd, _Config()),
        )
        return tool.bash(command)

    command = f"{program} {args}"
    listed = run(command, os.defpath)
    assert listed.success == 1
    assert "site packages/datus" in listed.result
    shadowed = run(command, f"{custom}{os.pathsep}{os.defpath}")
    assert shadowed.success == 0
    assert "custom utility ran" not in str(shadowed.result)
    assert "standard" in str(shadowed.result) + str(shadowed.error)
    # A segment can change PATH after the process has started.
    rebound = run(f"PATH={shlex.quote(str(custom))} {command}", os.defpath)
    assert rebound.success == 0
    assert "standard" in str(rebound.result) + str(rebound.error)


def test_bash_pipeline_scopes_context_to_plugin_segment(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    fake_datus = workspace / "datus"
    fake_datus.write_text(
        "#!/bin/bash\n"
        "python -c 'import os; "
        'print("plugin=" + str(bool(os.environ.get("DATUS_PLUGIN_RUNTIME_CONTEXT"))))\'\n',
        encoding="utf-8",
    )
    fake_datus.chmod(0o755)
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)

    config = _Config()

    def provider(command):
        prepared = runtime_context.prepare_plugin_invocation(command, config)
        if prepared is None:
            return None
        return BashExecutionContext(
            command=prepared.command,
            env=prepared.env,
            sandbox_read_dirs=prepared.sandbox_read_dirs,
        )

    tool = BashTool(
        workspace_root=str(workspace),
        allowed_patterns=["*"],
        extra_env={"PATH": f"{workspace}{os.pathsep}{os.environ.get('PATH', '')}"},
        execution_context_provider=provider,
    )
    result = tool.bash(
        "datus hello run | "
        "python -c 'import os,sys; "
        "print(sys.stdin.read().strip()); "
        'print("sibling=" + str(bool(os.environ.get("DATUS_PLUGIN_RUNTIME_CONTEXT"))))\''
    )

    assert result.success == 1
    assert "plugin=True" in result.result
    assert "sibling=False" in result.result


def test_bash_command_list_scopes_context_to_plugin_command(monkeypatch, tmp_path):
    """A `&&` list with a redirection still isolates the context to datus."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    fake_datus = workspace / "datus"
    fake_datus.write_text(
        "#!/bin/bash\n"
        "python -c 'import os; "
        'print("plugin=" + str(bool(os.environ.get("DATUS_PLUGIN_RUNTIME_CONTEXT"))))\'\n',
        encoding="utf-8",
    )
    fake_datus.chmod(0o755)
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)

    config = _Config()

    def provider(command):
        prepared = runtime_context.prepare_plugin_invocation(command, config)
        if prepared is None:
            return None
        return BashExecutionContext(
            command=prepared.command,
            env=prepared.env,
            sandbox_read_dirs=prepared.sandbox_read_dirs,
        )

    tool = BashTool(
        workspace_root=str(workspace),
        allowed_patterns=["*"],
        extra_env={"PATH": f"{workspace}{os.pathsep}{os.environ.get('PATH', '')}"},
        execution_context_provider=provider,
    )
    sibling = 'python -c \'import os; print("sibling=" + str(bool(os.environ.get("DATUS_PLUGIN_RUNTIME_CONTEXT"))))\''
    (workspace / "packages" / "datus").mkdir(parents=True)
    result = tool.bash(
        f"cd 'packages/datus' && datus hello run > plugin.txt && {sibling} && datus hello inspect && cd ../.. && grep -r plugin packages/datus"
    )

    assert result.success == 1
    assert result.result.count("plugin=True") == 2
    assert "sibling=False" in result.result


def test_bash_provider_does_not_mutate_parent_environment(monkeypatch, tmp_path):
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)
    before = os.environ.get(runtime_context.RUNTIME_CONTEXT_ENV)

    def provider(command):
        prepared = runtime_context.prepare_plugin_invocation(command, _Config())
        assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
        return BashExecutionContext(prepared.command, prepared.env, prepared.sandbox_read_dirs)

    tool = BashTool(
        workspace_root=str(tmp_path),
        allowed_patterns=["*"],
        execution_context_provider=provider,
    )
    # No real datus execution is needed to prove the provider did not mutate
    # the parent; use the child env builder directly with the prepared value.
    context = provider("datus hello run")
    child_env = tool._get_safe_env(context.env)
    assert runtime_context.RUNTIME_CONTEXT_ENV in child_env
    assert os.environ.get(runtime_context.RUNTIME_CONTEXT_ENV) == before


def test_concurrent_tenants_keep_profiles_isolated_on_redirect_path(monkeypatch, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    fake_datus = workspace / "datus"
    fake_datus.write_text(
        "#!/usr/bin/env python3\n"
        "import base64\n"
        "import json\n"
        "import os\n"
        "\n"
        'value = os.environ["DATUS_PLUGIN_RUNTIME_CONTEXT"]\n'
        'payload = value.split(".", 1)[1]\n'
        'data = json.loads(base64.urlsafe_b64decode(payload).decode("utf-8"))\n'
        'print(data["profile"]["token"])\n',
        encoding="utf-8",
    )
    fake_datus.chmod(0o755)
    monkeypatch.delenv(runtime_context.RUNTIME_CONTEXT_ENV, raising=False)
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)

    def run_for_tenant(token):
        config = _Config(profile={"name": token, "token": token})

        def provider(command):
            prepared = runtime_context.prepare_plugin_invocation(command, config)
            assert isinstance(prepared, runtime_context.PreparedPluginInvocation)
            return BashExecutionContext(prepared.command, prepared.env, prepared.sandbox_read_dirs)

        tool = BashTool(
            workspace_root=str(workspace),
            allowed_patterns=["*"],
            extra_env={"PATH": f"{workspace}{os.pathsep}{os.environ.get('PATH', '')}"},
            output_dir_provider=lambda: output_dir,
            execution_context_provider=provider,
        )
        return tool.bash("datus hello show-profile")

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run_for_tenant, ["tenant-a-secret", "tenant-b-secret"]))

    assert [result.success for result in results] == [1, 1]
    assert [result.result.strip() for result in results] == [
        "tenant-a-secret",
        "tenant-b-secret",
    ]
    assert runtime_context.RUNTIME_CONTEXT_ENV not in os.environ


def test_parent_logging_reaches_managed_command_and_delegate(monkeypatch, tmp_path):
    """Authoritative redaction survives the existing command-scoped and delegate bridges."""
    from datus.configuration.logging_config import LoggingConfig

    plugin_dir = tmp_path / "hello"
    plugin_dir.mkdir()
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: plugin_dir)
    config = _Config()
    config.logging = LoggingConfig(
        timezone="Asia/Shanghai", redact={"enabled": True, "fields": ["tenant_secret"], "patterns": ["TENANT_[A-Z]+"]}
    )
    prepared = runtime_context.prepare_plugin_invocation("datus hello status", config)
    primary = runtime_context.PluginRuntimeContext.decode(prepared.env[_CTX], expected_plugin="hello")
    assert primary.logging == {"level": "INFO", "redact": config.logging.redact, "timezone": "Asia/Shanghai"}
    composed = runtime_context.PluginRuntimeContext(
        "hello", {}, delegates={"other": runtime_context.PluginRuntimeTarget({})}, logging=primary.logging
    )
    delegate = runtime_context.PluginRuntimeContext.decode(composed.encode(), expected_plugin="other")
    assert delegate.logging == primary.logging
    assert delegate.delegates == {}


@pytest.mark.parametrize("settings", [{"redact": "private-value"}, {"level": "private-value"}, []])
def test_invalid_managed_logging_has_a_payload_free_error(settings):
    """Malformed settings never expose the encoded context or offending value."""
    encoded = runtime_context.PluginRuntimeContext("hello", {}, logging=settings).encode()
    with pytest.raises(runtime_context.PluginRuntimeContextError, match="logging settings are invalid") as error:
        runtime_context.PluginRuntimeContext.decode(encoded)
    assert "private-value" not in str(error.value)


@pytest.mark.parametrize("separator", [" | ", "; ", " && ", "\n"])
def test_managed_chain_prefixes_only_plugin_commands(monkeypatch, tmp_path, separator):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: tmp_path)
    cmd = f"datus -h; datus hello datasets -h{separator}datus hello databases -h; datus --help"
    prepared = runtime_context.prepare_plugin_invocation(cmd, _Config())
    prefix = f'{_CTX}="${{V}}" '
    assert _normalized_command(prepared) == _expected(
        f"datus -h; {prefix}datus hello datasets -h{separator}{prefix}datus hello databases -h; datus --help"
    )
    assert prepared.sandbox_read_dirs == [str(tmp_path)]


def test_managed_chain_rejects_different_profiles(monkeypatch):
    monkeypatch.setattr(runtime_context, "_resolve_plugin_path", lambda config, name: None)

    class Config(_Config):
        def get_plugin_profile(self, name, profile=None):
            return {"name": profile}

    with pytest.raises(runtime_context.PluginRuntimeContextError, match="same plugin"):
        runtime_context.prepare_plugin_invocation(
            "datus hello --profile dev list; datus hello --profile prod list", Config()
        )


@pytest.mark.parametrize("lookup", ["which", "type", "command -v", "command -V"])
def test_managed_lookup_uses_real_utility(tmp_path, lookup):
    exe = tmp_path / "datus"
    exe.write_text("#!/bin/sh\necho unexpected")
    exe.chmod(0o755)
    tool = BashTool(
        str(tmp_path),
        ["*"],
        extra_env={"PATH": f"{tmp_path}{os.pathsep}{os.defpath}"},
        execution_context_provider=lambda cmd: runtime_context.prepare_plugin_invocation(cmd, _Config()),
    )
    result = tool.bash(f"{lookup} datus")
    assert result.success == 1
    assert str(exe) in result.result
