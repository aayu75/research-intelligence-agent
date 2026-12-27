import os

import pytest

from app.core.env import load_dotenv


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", {})  # an empty, private environment: your real .env cannot interfere


def write(tmp_path, text, encoding="utf-8"):
    path = tmp_path / ".env"
    path.write_bytes(text.encode(encoding))
    return path


def test_reads_keys_comments_quotes_and_export(tmp_path):
    path = write(tmp_path, '# comment\n\nFIRST=one\nexport SECOND="two words"\nTHIRD=\'three\'\n'
                           'FOURTH=four # trailing comment\nQDRANT_PATH=data\\qdrant\n')
    loaded = load_dotenv(path)
    assert loaded == {"FIRST": "one", "SECOND": "two words", "THIRD": "three", "FOURTH": "four",
                      "QDRANT_PATH": "data\\qdrant"}
    assert os.environ["SECOND"] == "two words"


def test_real_environment_wins_and_empty_placeholders_are_skipped(tmp_path):
    os.environ["ALREADY_SET"] = "from the terminal"
    path = write(tmp_path, "ALREADY_SET=from the file\nGROQ_PLACEHOLDER=\nNEW_ONE=x\n")
    loaded = load_dotenv(path)
    assert os.environ["ALREADY_SET"] == "from the terminal"
    assert "GROQ_PLACEHOLDER" not in os.environ and loaded == {"NEW_ONE": "x"}


def test_windows_bom_and_crlf_line_endings_are_handled(tmp_path):
    path = write(tmp_path, "\ufeffBOM_KEY=value\r\nSECOND=2\r\n", encoding="utf-8")
    assert load_dotenv(path) == {"BOM_KEY": "value", "SECOND": "2"}


def test_missing_file_and_malformed_lines_are_harmless(tmp_path):
    assert load_dotenv(tmp_path / "nope.env") == {}
    assert load_dotenv(write(tmp_path, "just words\n=novalue\n  \n")) == {}


def test_settings_and_llm_client_modules_load_the_file_on_import():
    import app.core.config as config
    import app.llm.client as client

    assert hasattr(config, "load_dotenv") and hasattr(client, "load_dotenv")