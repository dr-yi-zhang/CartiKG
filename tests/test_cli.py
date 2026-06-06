"""CLI behavior tests."""

import importlib.util

from click.testing import CliRunner

from cartikg.cli.main import cli


def test_serve_reports_missing_streamlit(monkeypatch, tmp_path):
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name):
        if name == "streamlit":
            return None
        return real_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    result = CliRunner().invoke(
        cli,
        ["--kg-path", str(tmp_path / "cartikg.kuzu"), "serve"],
    )

    assert result.exit_code == 1
    assert "Streamlit is not installed" in result.output
    assert "cartikg[ui]" in result.output
    assert '"streamlit>=1.30"' in result.output
