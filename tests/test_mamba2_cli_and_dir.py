"""CPU unit tests for directory ingestion and CLI argument handling in rightlora.mamba2."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rightlora.mamba2 import _build_cli_parser, collect_directory_text


def test_collect_directory_text_filters_ignored_and_extensions() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
        (root / "notes.md").write_text("# Notes\n", encoding="utf-8")
        (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (root / ".git").mkdir()
        (root / ".git" / "config.py").write_text("ignored = True\n", encoding="utf-8")
        (root / "__pycache__").mkdir()
        (root / "__pycache__" / "cache.py").write_text("ignored = True\n", encoding="utf-8")

        text, files = collect_directory_text(root, extensions=(".py", ".md"))
        rel_names = [f.relative_to(root).as_posix() for f in files]
        assert rel_names == ["a.py", "notes.md"], f"Unexpected files: {rel_names}"
        assert "# File: a.py" in text
        assert "# File: notes.md" in text
        assert "ignored = True" not in text


def test_cli_parser_supports_file_dir_and_load() -> None:
    p = _build_cli_parser()
    a1 = p.parse_args(["--dir", "./src", "--ext", ".py,.md", "--save", "a.pt"])
    assert a1.directory == "./src"
    assert a1.ext == ".py,.md"
    assert a1.save == "a.pt"

    a2 = p.parse_args(["--load", "a.pt", "--prompt", "def ", "--compare-frozen"])
    assert a2.load == "a.pt"
    assert a2.compare_frozen is True


if __name__ == "__main__":
    test_collect_directory_text_filters_ignored_and_extensions()
    test_cli_parser_supports_file_dir_and_load()
    print("test_mamba2_cli_and_dir.py: ALL PASS")
