"""日志工具的离线测试，不调用 API。"""

from pathlib import Path

from triage import tools
from triage.tools import get_log_lines, get_log_tail, run_tool, search_log

LOG = "line one\nERROR: boom\nline three\nerror again\nlast line"
SAMPLE = (Path(__file__).parent.parent / "samples/logs/pytest_assertion.log").read_text()


def test_tail_returns_last_lines_with_numbers():
    assert get_log_tail(LOG, 2) == "Last 2 of 5 lines:\n4: error again\n5: last line"


def test_tail_more_than_log_returns_whole_log():
    assert get_log_tail(LOG, 100).startswith("Last 5 of 5 lines:\n1: line one")


def test_tail_empty_log():
    assert get_log_tail("", 5) == "(the log is empty)"


def test_tail_caps_output(monkeypatch):
    monkeypatch.setattr(tools, "MAX_OUTPUT_LINES", 2)
    out = get_log_tail(LOG, 10)
    assert "capped at 2" in out and out.count("\n") == 2


def test_search_is_case_insensitive_by_default():
    out = search_log(LOG, "error", ignore_case=True)
    assert out == "2 matching lines for 'error':\n2: ERROR: boom\n4: error again"


def test_search_case_sensitive():
    assert "1 matching lines" in search_log(LOG, "error", ignore_case=False)


def test_search_no_match():
    assert search_log(LOG, "segfault") == "No lines match 'segfault'."


def test_search_finds_assertion_in_sample():
    assert "AssertionError: assert -40.0 == 0.0" in search_log(SAMPLE, r"AssertionError", True)


def test_get_lines_range():
    assert get_log_lines(LOG, 2, 3) == "Lines 2-3 of 5:\n2: ERROR: boom\n3: line three"


def test_get_lines_end_past_log_is_clipped():
    assert get_log_lines(LOG, 4, 99).startswith("Lines 4-5 of 5:")


def test_run_tool_reports_errors_instead_of_raising():
    assert run_tool("get_log_tail", {"n_lines": 0}, LOG)[1] is True
    assert run_tool("search_log", {"pattern": "(", "ignore_case": True}, LOG)[1] is True
    assert run_tool("get_log_lines", {"start_line": 9, "end_line": 10}, LOG)[1] is True
    assert run_tool("nope", {}, LOG) == ("Unknown tool: nope", True)
    assert run_tool("get_log_tail", {"wrong": 1}, LOG)[1] is True


def test_run_tool_success():
    out, is_error = run_tool("get_log_tail", {"n_lines": 1}, LOG)
    assert (out, is_error) == ("Last 1 of 5 lines:\n5: last line", False)


def test_every_tool_definition_has_a_function():
    assert {t["name"] for t in tools.TOOLS} == set(tools._FUNCTIONS)
