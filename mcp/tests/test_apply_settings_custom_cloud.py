"""Custom OpenAI-compatible cloud providers need a provider/model block, not just auth.json.

Run the real settings generator. Optional integration uses OpenCode's real model
resolver (DARKMOON_TEST_OPENCODE_BIN), with no network or real credentials.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def custom_cloud(tmp_path):
    script = (ROOT / "conf" / "apply-settings.sh").read_text() \
        .replace("/root/.config/opencode", str(tmp_path / "config" / "opencode")) \
        .replace("/root/.local/share/opencode", str(tmp_path / "share" / "opencode"))
    apply = tmp_path / "apply-settings.sh"
    apply.write_text(script)

    def run(**extra):
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path),
               "XDG_CONFIG_HOME": str(tmp_path / "config"), "XDG_DATA_HOME": str(tmp_path / "share"),
               "XDG_CACHE_HOME": str(tmp_path / "cache"), "XDG_STATE_HOME": str(tmp_path / "state"),
               "OPENCODE_DISABLE_MODELS_FETCH": "true", "OPENCODE_DISABLE_AUTOUPDATE": "true",
               "OPENROUTER_PROVIDER": "fixture-cloud", "OPENCODE_MODEL": "org/deepseek-fixture",
               "OPENROUTER_API_KEY": "fixture-token.fixture-secret",
               "OPENROUTER_BASE_URL": "https://llm.example.com/v1", **extra}
        result = subprocess.run(["bash", str(apply)], env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        cfg = json.loads((tmp_path / "config" / "opencode" / "opencode.json").read_text())
        return cfg, env, result.stdout + result.stderr

    return run, tmp_path


def test_custom_cloud_declares_provider_and_model_without_persisting_key(custom_cloud):
    run, tmp_path = custom_cloud
    cfg, env, out = run()
    provider = cfg["provider"]["fixture-cloud"]
    assert provider == {"npm": "@ai-sdk/openai-compatible", "name": "fixture-cloud",
                        "options": {"baseURL": "https://llm.example.com/v1",
                                    "apiKey": "{env:OPENROUTER_API_KEY}"},
                        "models": {"org/deepseek-fixture": {"name": "org/deepseek-fixture"}}}
    assert cfg["model"] == cfg["small_model"] == "fixture-cloud/org/deepseek-fixture"
    assert all(agent["model"] == cfg["model"] for agent in cfg["agent"].values())
    assert env["OPENROUTER_API_KEY"] not in json.dumps(cfg) + out
    assert not (tmp_path / "share" / "opencode" / "auth.json").exists()


def test_native_cloud_without_url_is_unchanged(custom_cloud):
    run, tmp_path = custom_cloud
    cfg, env, _ = run(OPENROUTER_BASE_URL="", OPENROUTER_PROVIDER="openai", OPENCODE_MODEL="gpt-4o")
    assert "provider" not in cfg and cfg["model"] == "openai/gpt-4o"
    auth = json.loads((tmp_path / "share" / "opencode" / "auth.json").read_text())
    assert auth == {"openai": {"type": "api", "key": env["OPENROUTER_API_KEY"]}}


def test_switch_from_native_to_custom_removes_stale_auth(custom_cloud):
    run, tmp_path = custom_cloud
    run(OPENROUTER_BASE_URL="")
    cfg, _, _ = run()
    assert "fixture-cloud" in cfg["provider"]
    assert not (tmp_path / "share" / "opencode" / "auth.json").exists()


@pytest.mark.parametrize("extra,model", [
    ({"OPENCODE_LOCAL_MODE": "true", "OPENCODE_LOCAL_PROVIDER_ID": "local",
      "OPENCODE_LOCAL_BASE_URL": "http://127.0.0.1:8080/v1", "OPENCODE_LOCAL_MODEL": "local-model"},
     "local/local-model"),
    ({"ANTHROPIC_BASE_URL": "https://anthropic.example.com/v1", "ANTHROPIC_MODEL": "claude-fixture"},
     "anthropic/claude-fixture"),
    ({"AZURE_RESOURCE_NAME": "fixture", "AZURE_MODEL": "deployment"}, "azure/deployment"),
])
def test_existing_provider_priority_is_preserved(custom_cloud, extra, model):
    run, _ = custom_cloud
    cfg, _, _ = run(**extra)
    assert cfg["model"] == model
    assert "fixture-cloud" not in cfg.get("provider", {})


@pytest.mark.parametrize("missing", ["OPENROUTER_PROVIDER", "OPENCODE_MODEL", "OPENROUTER_API_KEY"])
def test_incomplete_cloud_configuration_still_falls_back(custom_cloud, missing):
    run, _ = custom_cloud
    cfg, _, _ = run(**{missing: ""})
    assert cfg["model"] == "opencode/big-pickle" and "provider" not in cfg


def test_custom_cloud_uses_existing_adapter_setting(custom_cloud):
    run, _ = custom_cloud
    cfg, _, _ = run(OPENCODE_LOCAL_NPM="@ai-sdk/openai")
    assert cfg["provider"]["fixture-cloud"]["npm"] == "@ai-sdk/openai"


def test_custom_provider_resolves_in_opencode(custom_cloud):
    binary = os.environ.get("DARKMOON_TEST_OPENCODE_BIN")
    if not binary:
        pytest.skip("set DARKMOON_TEST_OPENCODE_BIN for the real provider-resolver test")
    run, tmp_path = custom_cloud
    _, env, _ = run(OPENROUTER_BASE_URL="")
    result = subprocess.run([binary, "models", "fixture-cloud", "--pure"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "Provider not found: fixture-cloud" in result.stderr
    cfg, env, _ = run()
    result = subprocess.run([binary, "models", "fixture-cloud", "--pure"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert cfg["model"] in result.stdout
