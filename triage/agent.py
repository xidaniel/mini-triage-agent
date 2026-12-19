"""第 2 周（你来写）：agent 循环。

和 classify.py 的区别：模型不再一次看完日志，而是反复
"思考 -> 调用工具 -> 看结果"，直到它有把握给出分类。

循环的骨架大概是这样（伪代码）：

    messages = [{"role": "user", "content": "请分析这个失败的 CI job ..."}]
    for step in range(MAX_STEPS):              # 一定要有上限，防止无限循环
        response = client.messages.create(model=..., tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            break                              # 模型给出最终答案了
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                output = run_tool(block.name, block.input)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
        messages.append({"role": "user", "content": tool_results})   # 所有结果放在同一条消息里

面试常问、值得你想清楚的问题：
  - MAX_STEPS 设多少？超过了怎么办？
  - 工具报错时怎么告诉模型？(提示: tool_result 里的 is_error)
  - 最后怎么拿到结构化的 TriageResult？
"""

MAX_STEPS = 10


def run_agent(log_text: str):
    # TODO(Cherry): 实现上面的循环，返回 TriageResult
    raise NotImplementedError("第 2 周的任务: 实现 agent 循环")
