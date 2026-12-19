"""分类结果的数据结构。模型的输出会被校验成 TriageResult。"""

from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    """CI 失败的类别。之后做 eval 时，你可以按需增删类别。"""

    TEST_FAILURE = "test_failure"        # 代码改动导致测试失败（断言错误等）
    BUILD_ERROR = "build_error"          # 编译 / 语法 / 类型检查失败
    DEPENDENCY = "dependency"            # 依赖安装失败、版本冲突
    INFRA = "infra"                      # 网络、runner、磁盘、超时等环境问题
    FLAKY = "flaky"                      # 随机失败，重跑可能会过
    UNKNOWN = "unknown"


class TriageResult(BaseModel):
    category: Category
    confidence: float = Field(description="0 到 1 之间，模型对分类的把握")
    summary: str = Field(description="一句话说明失败原因")
    evidence: list[str] = Field(description="日志里支持这个判断的关键行，原样引用")
    suggested_next_step: str = Field(description="建议工程师下一步做什么")
