import os
import subprocess
import sys

from localrag.offline import apply_offline_env, marker_matches, write_marker, cache_dir_for_embedder


def test_marker_must_match_both_model_ids(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert not marker_matches(tmp_path, "m", "e")
    write_marker(tmp_path, "m", "e")
    assert marker_matches(tmp_path, "m", "e")
    assert not marker_matches(tmp_path, "other", "e")
    assert not marker_matches(tmp_path, "m", "other")


def test_apply_offline_env_sets_variable_only_when_matching(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    assert apply_offline_env(tmp_path, "m", "e") is False
    assert "HF_HUB_OFFLINE" not in os.environ
    write_marker(tmp_path, "m", "e")
    assert apply_offline_env(tmp_path, "m", "e") is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def test_embedder_cache_lives_in_data_dir(tmp_path):
    assert str(cache_dir_for_embedder(tmp_path)).startswith(str(tmp_path))


def test_importing_app_does_not_import_huggingface_hub():
    code = "import sys, localrag.__main__; print('huggingface_hub' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
