# mini-triage-agent

一个小型的 CI 失败分诊（triage）agent：读一段失败的 CI 日志，判断失败原因属于哪一类，引用日志里的证据，并给出下一步建议。

这是一个学习项目，按周推进：

| 周 | 内容 | 谁来写 | 状态 |
|---|---|---|---|
| 1 | 项目骨架 + 最小例子：读一条日志，调一次模型，输出结构化分类 | 已搭好 | ✅ |
| 2a | 日志工具（`triage/tools.py`）：看结尾、正则搜索、按行号查看 | 已完成 | ✅ |
| 2b | agent 循环（`triage/agent.py`）：用工具查日志，调用 `submit_triage` 提交结论 | 已完成 | ✅ |
| 3 | 评估（`evals/run_eval.py`）：对比单次调用和 agent 的准确率、token 成本和耗时 | 已完成 | ✅ |
| 3b | 难样本扩到 20 条（`samples/generate_hard_samples.py`） | 已完成 | ✅ |
| 3c | 模型和 effort 对比（`--models` / `--efforts` / `--sweep`），按模型分别计价 | 已完成 | ✅ |
| 之后 | 检索相似历史失败（RAG）、威胁模型、自动开 PR 等 | Cherry | 待定 |

## 目录结构

```
.devcontainer/        Codespaces 环境配置（Python 3.12，自动装依赖）
triage/
  schema.py           分类类别和结果的数据结构
  classify.py         第 1 周：单次模型调用的分类器
  __main__.py         命令行入口
  tools.py            第 2 周：agent 的日志工具
  agent.py            第 2 周：agent 循环
evals/
  dataset.jsonl       带标准答案的样本
  run_eval.py         第 3 周：对比两种方式的准确率和成本
samples/logs/         20 条示例 CI 失败日志，其中 14 条难样本（超长日志、误导性结尾等）
  generate_hard_samples.py  生成难样本的脚本，每条的难点写在 note 里
tests/                不调用 API 的小测试
```

## 在 Codespaces 里跑起来（iPad 也可以）

1. **拿一个 Claude API key**：在 [Claude Console](https://platform.claude.com/settings/keys) 创建。API 按用量计费，和 claude.ai 订阅是分开的。
2. **把 key 存成 Codespaces secret**：GitHub → 右上角头像 → Settings → Codespaces → Secrets → New secret。
   - Name 填 `ANTHROPIC_API_KEY`，Value 粘贴 key
   - Repository access 里选上这个仓库
3. **创建 codespace**：仓库页面 → Code → Codespaces → Create codespace on main。第一次启动会自动 `pip install`，等一两分钟。
   - 如果 codespace 已经开着才加的 secret，需要重启它（Codespaces 菜单 → Rebuild / Restart）才能读到。
4. **跑测试**（不花钱，不调用 API）：
   ```bash
   pytest
   ```
5. **跑最小例子**（会调用一次 API）：
   ```bash
   python -m triage samples/logs/pytest_assertion.log
   ```
   应该看到类似这样的 JSON：
   ```json
   {
     "category": "test_failure",
     "confidence": 0.95,
     "summary": "apply_discount 在折扣超过 100% 时返回负数总价",
     "evidence": ["E       AssertionError: assert -40.0 == 0.0"],
     "suggested_next_step": "在 apply_discount 里把总价下限设为 0"
   }
   ```
   再试试另外两条日志，看分类对不对。
6. **跑 agent 版本**（会调用几次 API）：
   ```bash
   python -m triage --agent samples/logs/pytest_assertion.log
   ```
   会打印每一步调用了哪个工具，最后输出轮数、token 用量和分类结果。
7. **跑 eval**（20 条样本 × 两种方式，大约 60 到 80 次 API 调用，一次 1 到 2 美元左右）：
   ```bash
   python -m evals.run_eval
   ```
   最后打印一张对比表：准确率、token、估算成本、平均耗时，并列出分错的样本。结果存在 `evals/results/`。
8. **对比更便宜的模型**：
   ```bash
   python -m evals.run_eval --sweep                                 # 预设对比，约 3 到 5 美元
   python -m evals.run_eval --mode agent --models sonnet,haiku --efforts low   # 自选组合
   ```
   `--sweep` 会跑 agent 在 Opus / Sonnet / Haiku × low / medium 上的 6 种组合，外加单次调用的 Sonnet 和 Haiku。

## 设计说明（面试时可以讲）

- **结构化输出**：`classify.py` 用 Pydantic 定义 `TriageResult`，模型的输出一定符合这个格式，不用自己解析 JSON。
- **为什么第 1 周不是 agent**：单次调用简单、便宜、好评估，是 baseline。之后的 agent 要证明自己比 baseline 好（准确率更高，或能处理长日志），这正是第 3 周 eval 要回答的问题。
- **effort 和模型用 eval 来选**：准确率满分之后，问题就变成在不掉准确率的前提下，最便宜的组合是什么。`--sweep` 用同一批样本给出答案。
- **不截断日志**：截断可能刚好丢掉关键错误行。长日志的正确处理方式是第 2 周让 agent 用工具按需查看。
