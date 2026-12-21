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
| 3d | 最大步数、整体超时、结构化输出重试（`triage/retry.py`） | 已完成 | ✅ |
| 4a | 上下文压缩 1：清理旧的工具结果（`--context clear_tool_results`） | 已完成 | ✅ |
| 4b | 上下文压缩 2：超过阈值自动摘要（`--context summarize`） | 已完成 | ✅ |
| 4c | 上下文压缩 3：结构化笔记 | | 下一步 |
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
  context.py          上下文管理策略（清理旧的工具结果、自动摘要）
  retry.py            整体截止时间和重试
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
9. **对比上下文策略**：
   ```bash
   python -m evals.run_eval --mode agent --models haiku --efforts low --context none,clear_tool_results,summarize
   ```
   对比表的 `cleared` 一列是清理掉的输入 token，`compact` 一列是做了几次摘要。

## 实验结果（2026-12-19，20 条样本）

`python -m evals.run_eval --sweep` 的结果，加上之前跑的 Opus 单次调用：

| 配置 | 准确率 | 输入 token | 输出 token | 成本 $ | 平均耗时 s |
|---|---|---|---|---|---|
| classify / opus / low | 20/20 | 472,823 | 7,682 | 2.0449 | 5.35 |
| classify / sonnet / low | 20/20 | 472,823 | 6,510 | 1.0107 | 3.26 |
| classify / haiku / low | 20/20 | 472,823 | 7,029 | 0.1906 | 1.97 |
| agent / opus / low | 20/20 | 132,412 | 9,653 | 0.7227 | 6.29 |
| agent / opus / medium | 20/20 | 168,281 | 12,475 | 0.9226 | 7.65 |
| agent / sonnet / low | 20/20 | 118,371 | 8,770 | 0.3244 | 4.97 |
| agent / sonnet / medium | 20/20 | 136,026 | 9,375 | 0.3658 | 5.05 |
| **agent / haiku / low** | **20/20** | 163,218 | 12,850 | **0.0227** | 3.60 |
| agent / haiku / medium | 20/20 | 182,421 | 15,331 | 0.0259 | 4.79 |

**结论**

1. **准确率区分不出差别**：9 种配置全部 20/20。这批样本对现在的模型来说还是太简单，下一步要用真实日志或更难的样本继续拉开差距。
2. **agent 比单次调用省 token**：同一个模型，agent 只用了单次调用 25% 到 40% 的输入 token，因为它只查看需要的部分，不读全文。
3. **最便宜的组合是 agent + Haiku + low effort**：20 条日志一共 $0.023，平均每条约 0.1 美分，是 Opus agent 的 1/40，耗时也最短之一。
4. **同样是 Haiku，单次调用贵了 8 倍**：Haiku 单次请求超过 10 万输入 token 时，价格变成 5 倍（$0.50 / $2.50 每百万 token）。两条超长日志（约 2900 行和 4200 行）一次塞进去就超过了这个线；agent 每次请求只带一小段日志，从不超线。这说明成本不只看总 token，还要看每次请求的大小。
5. **effort 调高没有收益**：medium 比 low 多用 10% 到 30% 的 token，准确率没变，耗时更长。

**建议**：默认用 agent + Haiku + low effort，Opus 留给 Haiku 置信度低的情况（可以作为下一步：按 `confidence` 自动升级模型）。不过样本只有 20 条，而且是构造的，换默认配置之前最好先在真实日志上验证一遍。

## 设计说明（面试时可以讲）

- **清理旧的工具结果用服务端 context editing**：我们用的模型有 preserved thinking，每个 thinking 块绑定了它产生时的完整历史。在客户端删改旧消息会让后面的 thinking 块全部失效（可能返回 400），也会打掉 prompt cache。服务端清理不改我们发出去的 messages，只改送给模型的副本，所以不算修改历史。
- **摘要替换整个历史**：超过阈值时单独调一次模型写摘要，新历史只有一条消息（任务 + 摘要 + 最近一轮工具结果的原文）。不采用"摘要 + 保留最近几轮原消息"，因为保留下来的那几轮里的 thinking 块是在完整历史下产生的，接在摘要后面会失效。

- **两层重试**：传输层（限流、5xx、网络错误）在截止时间内指数退避重试；输出层（被 max_tokens 截断、本地校验失败）重新调用模型，截断时 max_tokens 翻倍。模型拒绝不重试。
- **整体超时而不是每次请求的超时**：SDK 默认超时是每次尝试的，加上重试可能等好几倍时间。`retry.py` 给每次尝试只分配剩余时间，并关掉 SDK 自己的重试，所以 `--timeout 30` 就是最多 30 秒。
- **schema 约束分两处**：strict 模式不支持 `0 <= confidence <= 1` 这类数值约束，发给 API 前去掉，结果回来后由 Pydantic 在本地校验，不合格就重试或让 agent 重新提交。

- **结构化输出**：`classify.py` 用 Pydantic 定义 `TriageResult`，模型的输出一定符合这个格式，不用自己解析 JSON。
- **为什么第 1 周不是 agent**：单次调用简单、便宜、好评估，是 baseline。之后的 agent 要证明自己比 baseline 好（准确率更高，或能处理长日志），这正是第 3 周 eval 要回答的问题。
- **effort 和模型用 eval 来选**：准确率满分之后，问题就变成在不掉准确率的前提下，最便宜的组合是什么。`--sweep` 用同一批样本给出答案。
- **不截断日志**：截断可能刚好丢掉关键错误行。长日志的正确处理方式是第 2 周让 agent 用工具按需查看。
