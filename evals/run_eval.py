"""第 3 周（你来写）：评估分类准确率。

evals/dataset.jsonl 每行是一条带标准答案的样本:
    {"log": "samples/logs/xxx.log", "expected": "test_failure"}

要做的事：
  1. 读 dataset.jsonl
  2. 对每条样本调用 classify_log (之后换成 run_agent，对比两者)
  3. 统计准确率，并打印分错的样本，方便你看模型错在哪
  4. (进阶) 每个类别的 precision / recall，混淆矩阵

运行: python -m evals.run_eval
注意: 每跑一次都会调用 API、产生费用，样本多了先用小集合调试。
"""

import json
from pathlib import Path

DATASET = Path(__file__).parent / "dataset.jsonl"


def load_dataset() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]


def main():
    samples = load_dataset()
    print(f"共 {len(samples)} 条样本")
    # TODO(Cherry): 对每条样本跑分类，和 expected 对比，算准确率
    raise NotImplementedError("第 3 周的任务: 实现 eval")


if __name__ == "__main__":
    main()
