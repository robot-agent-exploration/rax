"""Unit tests for the local oMLX Codex provider profile."""
import json
from pathlib import Path
import pytest

from harness import agent_host
from harness.codex_cli import auto_research as codex_ar


def test_omlx_secret_is_hidden():
    assert '.omlx' in agent_host.SECRETS


def test_omlx_profile_requires_model(tmp_path, monkeypatch):
    monkeypatch.delenv('OMLX_MODEL', raising=False)
    monkeypatch.delenv('OMLX_API_KEY', raising=False)
    fake_omlx = tmp_path / 'omlx'
    fake_omlx.write_text('#!/bin/sh\n')
    fake_omlx.chmod(0o755)
    monkeypatch.setattr('harness.codex_cli.auto_research.shutil.which', lambda name: str(fake_omlx) if name == 'omlx' else None)
    with pytest.raises(ValueError, match='OMLX_MODEL'):
        codex_ar.provider_login(tmp_path, 'omlx')


def test_omlx_launcher_mode_and_command(tmp_path, monkeypatch):
    monkeypatch.delenv('OMLX_API_KEY', raising=False)
    fake_omlx = tmp_path / 'omlx'
    fake_omlx.write_text('#!/bin/sh\n')
    fake_omlx.chmod(0o755)
    monkeypatch.setattr('harness.codex_cli.auto_research.shutil.which', lambda name: str(fake_omlx) if name == 'omlx' else None)
    login = codex_ar.provider_login(
        tmp_path, 'omlx', model_override='gemma-4-31B-it-oQ4e-mtp', base_url_override='http://127.0.0.1:8888/v1'
    )
    assert login['omlx_launcher'] == str(fake_omlx.resolve())
    assert login['omlx_host'] == '127.0.0.1'
    assert login['omlx_port'] == 8888
    assert login['model'] == 'gemma-4-31B-it-oQ4e-mtp'

    login_file = tmp_path / 'agent-login.json'
    login_file.write_text(json.dumps(login))
    workspace = tmp_path / 'agent-workspace'
    workspace.mkdir()
    deployed = {'login': login_file, 'workspace': workspace, 'codex': tmp_path / 'codex'}
    cmd = codex_ar.agent_command(None, deployed, prompt='hello', interactive=False, json_output=True)
    assert cmd[:9] == [
        str(fake_omlx.resolve()), 'launch', 'codex', '--model', 'gemma-4-31B-it-oQ4e-mtp',
        '--host', '127.0.0.1', '--port', '8888',
    ]
    assert cmd[9:] == ['--', '--cd', str(workspace), 'exec', '--skip-git-repo-check', '--json', 'hello']


def test_omlx_env_key_mode(tmp_path, monkeypatch):
    monkeypatch.setenv('OMLX_API_KEY', 'local-secret-token')
    login = codex_ar.provider_login(tmp_path, 'omlx', model_override='qwen3.5')
    assert login['key_env'] == 'OMLX_API_KEY'
    assert login['provider']['wire_api'] == 'responses'
    assert 'local-secret-token' not in json.dumps(login)


def test_omlx_key_file_mode(tmp_path, monkeypatch):
    monkeypatch.delenv('OMLX_API_KEY', raising=False)
    key = tmp_path / 'omlx_key'
    key.write_text('file-secret-token\n')
    key.chmod(0o600)
    login = codex_ar.provider_login(tmp_path, 'omlx', key_file=key, model_override='qwen3.5')
    assert login['key_file'] == str(key.resolve())
    assert login['provider']['base_url'] == 'http://127.0.0.1:8000/v1'
    assert 'file-secret-token' not in json.dumps(login)
