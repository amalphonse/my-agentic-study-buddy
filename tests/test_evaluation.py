"""Saved evaluation reports must never contain secrets or personal data."""

import json

from buddy.config import Settings
from buddy.evaluation import EvalResult, report_settings, save_report


def result():
    return EvalResult("q", True, "a", ["f.txt"], True, True, None, 1.0)


def test_report_settings_excludes_secrets_and_personal_data():
    s = Settings()
    s.secret_key = "s" * 40
    s.google_client_id = "123.apps.googleusercontent.com"
    s.allowed_emails = frozenset({"me@example.com"})
    s.app_url = "https://private.example.com"
    out = report_settings(s)
    blob = json.dumps(out)
    assert "secret_key" not in out and "allowed_emails" not in out and "google_client_id" not in out
    assert "me@example.com" not in blob and "googleusercontent" not in blob and "s" * 40 not in blob
    assert out["retrieval"] == "hybrid" and out["fused_k"] == 15  # the settings that matter are kept


def test_save_report_scrubs_sensitive_keys_even_if_a_caller_passes_them(tmp_path):
    path = tmp_path / "r.json"
    save_report(
        path, {"questions": 1}, [result()],
        {"retrieval": "hybrid", "secret_key": "topsecret", "OPENAI_API_KEY": "sk-x", "allowed_emails": frozenset({"a@b.c"})},
    )
    text = path.read_text()
    assert "topsecret" not in text and "sk-x" not in text and "a@b.c" not in text
    assert json.loads(text)["settings"] == {"retrieval": "hybrid"}


def test_save_report_handles_frozensets_without_crashing(tmp_path):
    path = tmp_path / "r.json"
    save_report(path, {}, [result()], {"tags": frozenset({"x"})})
    assert json.loads(path.read_text())["settings"]["tags"] == ["x"]
