"""agent 能调用的日志工具。

模型不再一次看完整段日志，而是用这些工具按需查看：
  - get_log_tail(n_lines)       看最后 n 行（大多数 CI 错误在结尾）
  - search_log(pattern)         用正则搜索，返回匹配行和行号
  - get_log_lines(start, end)   看某个行号范围，用来查看匹配行的上下文

日志本身由我们的代码保存，模型只传参数，不传日志内容。
每个工具的输出都带行号（1 开始），方便模型接着用 get_log_lines 查看上下文。
"""

import re

# 每次调用最多返回的行数，防止一次工具结果塞满上下文。
# 超出时会明确告诉模型被省略了多少，让它缩小范围再查。
MAX_OUTPUT_LINES = 200


class ToolError(Exception):
    """参数不合法等可以告诉模型的错误。agent 会把它作为 is_error 的 tool_result 返回。"""


def _format(lines: list[str], first_line_no: int) -> str:
    return "\n".join(f"{first_line_no + i}: {line}" for i, line in enumerate(lines))


def get_log_tail(log_text: str, n_lines: int) -> str:
    if n_lines < 1:
        raise ToolError("n_lines must be at least 1.")
    lines = log_text.splitlines()
    n = min(n_lines, MAX_OUTPUT_LINES, len(lines))
    if n == 0:
        return "(the log is empty)"
    header = f"Last {n} of {len(lines)} lines"
    if n_lines > MAX_OUTPUT_LINES and len(lines) > MAX_OUTPUT_LINES:
        header += f" (capped at {MAX_OUTPUT_LINES})"
    return header + ":\n" + _format(lines[-n:], len(lines) - n + 1)


def search_log(log_text: str, pattern: str, ignore_case: bool = True) -> str:
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        raise ToolError(f"Invalid regex {pattern!r}: {e}") from e

    matches = [(i, line) for i, line in enumerate(log_text.splitlines(), start=1) if regex.search(line)]
    if not matches:
        return f"No lines match {pattern!r}."

    shown = matches[:MAX_OUTPUT_LINES]
    out = [f"{len(matches)} matching lines for {pattern!r}:"]
    out += [f"{i}: {line}" for i, line in shown]
    if len(matches) > len(shown):
        out.append(f"... {len(matches) - len(shown)} more matches not shown. Use a more specific pattern.")
    return "\n".join(out)


def get_log_lines(log_text: str, start_line: int, end_line: int) -> str:
    lines = log_text.splitlines()
    if start_line < 1 or end_line < start_line:
        raise ToolError("Need 1 <= start_line <= end_line.")
    if start_line > len(lines):
        raise ToolError(f"start_line {start_line} is past the end of the log ({len(lines)} lines).")
    end = min(end_line, len(lines), start_line + MAX_OUTPUT_LINES - 1)
    header = f"Lines {start_line}-{end} of {len(lines)}"
    if end < min(end_line, len(lines)):
        header += f" (capped at {MAX_OUTPUT_LINES} lines; request the rest separately)"
    return header + ":\n" + _format(lines[start_line - 1 : end], start_line)


# 给模型看的工具定义。strict=True 保证模型传来的参数一定符合 schema。
TOOLS: list[dict] = [
    {
        "name": "get_log_tail",
        "description": (
            "Return the last N lines of the CI log, with line numbers. "
            "Start here: most CI failures print their error near the end of the log."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "n_lines": {
                    "type": "integer",
                    "description": f"How many lines to return from the end (max {MAX_OUTPUT_LINES}).",
                },
            },
            "required": ["n_lines"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_log",
        "description": (
            "Search the CI log with a Python regular expression and return every matching line "
            "with its line number. Use it to find errors that are not at the end, for example "
            "'error|failed|exception|timeout'."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression."},
                "ignore_case": {"type": "boolean", "description": "Case-insensitive match. Use true unless case matters."},
            },
            "required": ["pattern", "ignore_case"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_log_lines",
        "description": (
            "Return a range of lines from the CI log (1-based, inclusive). "
            "Use it to read the context around a line found with search_log."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "start_line": {"type": "integer", "description": "First line number, starting at 1."},
                "end_line": {"type": "integer", "description": "Last line number, inclusive."},
            },
            "required": ["start_line", "end_line"],
            "additionalProperties": False,
        },
    },
]

_FUNCTIONS = {
    "get_log_tail": get_log_tail,
    "search_log": search_log,
    "get_log_lines": get_log_lines,
}


def run_tool(name: str, tool_input: dict, log_text: str) -> tuple[str, bool]:
    """执行模型请求的工具。返回 (输出文本, 是否出错)，agent 循环直接拿去组 tool_result。"""
    func = _FUNCTIONS.get(name)
    if func is None:
        return f"Unknown tool: {name}", True
    try:
        return func(log_text, **tool_input), False
    except ToolError as e:
        return str(e), True
    except TypeError as e:  # 参数名不对或缺参数
        return f"Bad arguments for {name}: {e}", True
