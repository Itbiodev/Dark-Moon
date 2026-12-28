"""The lightweight settings reload recreates only opencode, before any campaign gate.

Run the real launcher and apply-settings.sh with a fake Compose runtime: it snapshots
.opencode.env on creation, just like env_file (exec/restart keep the old environment).
No Docker daemon, image build or model request is needed.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def reload_cli(tmp_path):
    work = tmp_path / "dm"
    work.mkdir()
    shutil.copy(ROOT / "darkmoon.sh", work / "darkmoon.sh")
    apply = (ROOT / "conf" / "apply-settings.sh").read_text() \
        .replace("/root/.config/opencode", str(work / "cfg")) \
        .replace("/root/.local/share/opencode", str(work / "share"))
    (work / "apply-settings.sh").write_text(apply)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(r'''#!/usr/bin/env bash
printf '%s\n' "$*" >> "$FAKE_LOG"
case "$*" in
  "compose version") exit "${FAKE_COMPOSE_VERSION_RC:-0}" ;;
  "compose up "*|"up "*)
    [ "${FAKE_RELOAD_RC:-0}" = 0 ] || exit "$FAKE_RELOAD_RC"
    cp .opencode.env container.env
    set -a; source container.env; set +a
    exec bash apply-settings.sh ;;
esac
exit 99
''')
    docker.chmod(0o755)
    shutil.copy(docker, bindir / "docker-compose")
    log = tmp_path / "docker.log"
    env = {"PATH": f"{bindir}:{os.environ['PATH']}", "HOME": str(tmp_path),
           "FAKE_LOG": str(log), "DARKMOON_MCP_TRANSPORT": "stdio"}

    def run(args=("--reload-env",), **extra):
        log.write_text("")
        result = subprocess.run(["bash", "./darkmoon.sh", *args], cwd=work, env={**env, **extra},
                                text=True, capture_output=True, timeout=30)
        return result, log.read_text()

    return work, run


def test_reload_reads_edits_and_keeps_data(reload_cli):
    work, run = reload_cli
    sentinel = work / "sessions" / "saved-session"
    sentinel.parent.mkdir()
    sentinel.write_text("keep me")
    for model, key in [("old-model", "old-secret"), ("new-model", "new-secret")]:
        (work / ".opencode.env").write_text(
            "OPENCODE_LOCAL_MODE=true\nOPENCODE_LOCAL_PROVIDER_ID=local\n"
            "OPENCODE_LOCAL_BASE_URL=https://llm.example.com/v1\n"
            f"OPENCODE_LOCAL_MODEL={model}\nOPENCODE_LOCAL_API_KEY={key}\n"
        )
        result, calls = run()
        assert result.returncode == 0, result.stdout + result.stderr
        assert calls.splitlines() == ["compose version",
            "compose up -d --no-deps --no-build --force-recreate --pull never opencode"]
        cfg = json.loads((work / "cfg" / "opencode.json").read_text())
        assert cfg["model"] == f"local/{model}"
        assert all(agent["model"] == f"local/{model}" for agent in cfg["agent"].values())
        assert cfg["provider"]["local"]["options"]["apiKey"] == "{env:OPENCODE_LOCAL_API_KEY}"
        assert key not in json.dumps(cfg) and key not in result.stdout + result.stderr
    assert sentinel.read_text() == "keep me"
    assert "active sessions are interrupted" in result.stdout


def test_reload_propagates_compose_failure(reload_cli):
    _, run = reload_cli
    result, calls = run(FAKE_RELOAD_RC="7")
    assert result.returncode == 7
    assert "mcp_readiness" not in calls and "bash -lc" not in calls


def test_legacy_compose_fallback_omits_v2_pull_flag(reload_cli):
    work, run = reload_cli
    (work / ".opencode.env").write_text("")
    result, calls = run(FAKE_COMPOSE_VERSION_RC="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls.splitlines() == ["compose version", "up -d --no-deps --no-build --force-recreate opencode"]


def test_reload_rejects_extra_arguments(reload_cli):
    _, run = reload_cli
    result, calls = run(("--reload-env", "scan"))
    assert result.returncode == 1 and "Usage:" in result.stderr
    assert "compose up" not in calls
