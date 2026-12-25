"""Run the Streamlit app without calling Gemini."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "main.py")


@pytest.fixture(autouse=True)
def empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_asks_for_an_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    app = AppTest.from_file(APP).run(timeout=30)
    assert "GOOGLE_API_KEY" in app.error[0].value


def test_asks_for_documents(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert "doc folder" in app.info[0].value


def test_lists_documents(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    (tmp_path / "doc").mkdir()
    (tmp_path / "doc" / "facts.txt").write_text("hello")
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert app.selectbox[0].options == ["facts.txt"]
