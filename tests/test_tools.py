"""Tests for pp/tools.py: calculator, sandbox runner, file search/read, web."""
import json
import pathlib
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from pp.tools import (
    extract_code_block, find_file_refs, is_file_search_request,
    read_file_tool, run_python, run_tools, search_files, try_calculator,
)
from pp.summarize import split_sentences  # noqa: F401  (import sanity)


def test_calculator_arithmetic_and_stats():
    assert "5542" in try_calculator("calculate 123*45+7")
    assert "2.5" in try_calculator("what is 10 / 4?")
    assert try_calculator("calculate sqrt(144) + pow(2, 3)") .endswith("20")
    assert "20" in try_calculator("what is the average of 10, 20, 30?")
    assert "60" in try_calculator("what is the sum of 10, 20 and 30?")
    # Not arithmetic -> no direct answer (LLM handles it)
    assert try_calculator("What is the capital of France?") is None
    assert try_calculator("calculate open('/etc/passwd')") is None
    assert try_calculator("Write a poem about the sea") is None


def test_sandbox_runner_ok_and_blocked():
    ok = run_python("print(6*7)")
    assert ok.ok and "42" in ok.text

    blocked = run_python("import os\nprint(os.getcwd())")
    assert not blocked.ok and "not allowed" in blocked.error

    blocked_call = run_python("print(open('x').read())")
    assert not blocked_call.ok and "not allowed" in blocked_call.error

    syntax = run_python("def broken(:\n    pass")
    assert not syntax.ok and "syntax error" in syntax.error

    slow = run_python("while True:\n    pass", timeout=1.0)
    assert not slow.ok and "timed out" in slow.error


def test_extract_code_block_and_file_refs():
    code, lang = extract_code_block("run this:\n```python\nprint(1)\n```")
    assert lang == "python" and code == "print(1)"
    assert find_file_refs("summarize data/report.pdf and notes.txt please") == [
        "data/report.pdf", "notes.txt"]
    assert is_file_search_request("search my files for the invoice spec")
    assert not is_file_search_request("What is the capital of France?")


def _make_docx(path: pathlib.Path, text: str):
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)


def test_file_reader_docx_txt_and_traversal(tmp_path):
    _make_docx(tmp_path / "quarterly.docx", "Revenue grew 42 percent in Q3.")
    res = read_file_tool("quarterly.docx", [tmp_path])
    assert res.ok and "Revenue grew 42 percent" in res.text

    (tmp_path / "notes.txt").write_text("Metro Phase 2 costs 61843 crore.", encoding="utf-8")
    res = read_file_tool("notes.txt", [tmp_path])
    assert res.ok and "61843" in res.text

    outside = read_file_tool("../outside.txt", [tmp_path])
    assert not outside.ok and "outside" in outside.error

    missing = read_file_tool("nope.pdf", [tmp_path])
    assert not missing.ok and "not found" in missing.error


def test_file_search_ranks_relevant_snippets(tmp_path):
    (tmp_path / "metro.txt").write_text(
        "The metro project budget is 61843 crore across three corridors.\n\n"
        "Cooking pasta needs boiling salted water for ten minutes.", encoding="utf-8")
    (tmp_path / "food.txt").write_text("Pasta recipe with tomato sauce and basil.", encoding="utf-8")
    hits = search_files("metro project budget", [tmp_path])
    assert hits and "metro.txt" in hits[0].text and "61843" in hits[0].text


def test_run_tools_calculator_short_circuit():
    out = run_tools("calculate 123*45+7")
    assert out.direct_answer is not None and "5542" in out.direct_answer
    assert out.tools_used == ["calculator"]


def test_run_tools_python_execution_context(tmp_path):
    prompt = "Run this python code:\n```python\nprint(sum(range(1, 101)))\n```"
    out = run_tools(prompt)
    assert "python" in out.tools_used
    assert "5050" in out.context


def test_web_search_parses_rss(monkeypatch):
    import pp.news as news

    rss = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item><title>Chennai metro opens - Example News</title><link>http://x/1</link>
      <pubDate>Sat, 19 Dec 2026 08:00:00 GMT</pubDate><source>Example News</source></item>
      <item><title>Second headline</title><link>http://x/2</link>
      <pubDate>Sat, 19 Dec 2026 09:00:00 GMT</pubDate><source>Other</source></item>
    </channel></rss>"""

    class FakeResp:
        def read(self):
            return rss

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(news.urllib.request, "urlopen", lambda req, timeout=None: FakeResp())
    snap = news.fetch_headlines("Chennai", limit=10)
    assert snap["query"] == "Chennai"
    assert [i["title"] for i in snap["items"]][0].startswith("Chennai metro opens")
