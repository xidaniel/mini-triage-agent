"""第 2 周（你来写）：agent 能调用的工具。

思路：classify.py 一次性把整段日志塞给模型。真实的 CI 日志可能有几万行，
更好的做法是让模型自己决定要看哪部分，这就需要工具。

可以从这几个工具开始（名字和参数你可以自己改）：
  - get_log_tail(n_lines)          看日志最后 n 行
  - search_log(pattern)            在日志里搜关键字，返回匹配行和行号
  - get_log_lines(start, end)      看某个行号范围
  - (之后) find_similar_failures()  查历史上相似的失败，做 RAG 时再加

每个工具需要两部分：
  1. 一个 Python 函数，真正执行操作
  2. 一个给模型看的定义：name、description、input_schema (JSON Schema)

参考文档: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
"""

# TODO(Cherry): 写工具函数，例如
# def get_log_tail(log_text: str, n_lines: int) -> str:
#     ...

# TODO(Cherry): 写给模型看的工具定义列表
TOOLS: list[dict] = []
