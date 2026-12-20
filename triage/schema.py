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
    confidence: float = Field(ge=0, le=1, description="0 到 1 之间，模型对分类的把握")
    summary: str = Field(description="一句话说明失败原因")
    evidence: list[str] = Field(description="日志里支持这个判断的关键行，原样引用")
    suggested_next_step: str = Field(description="建议工程师下一步做什么")


# strict 模式（结构化输出和 strict 工具）的 schema 不支持数值和长度约束，比如 confidence 的 0 到 1。
# 发给 API 前去掉这些约束，结果回来后由 TriageResult.model_validate 在本地校验，不合格就重试。
_UNSUPPORTED_KEYS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength"}


def _strip_unsupported(node):
    if isinstance(node, dict):
        return {k: _strip_unsupported(v) for k, v in node.items() if k not in _UNSUPPORTED_KEYS}
    if isinstance(node, list):
        return [_strip_unsupported(v) for v in node]
    return node


def strict_json_schema() -> dict:
    """TriageResult 的 JSON schema，去掉 strict 模式不支持的约束。"""
    schema = _strip_unsupported(TriageResult.model_json_schema())
    schema["additionalProperties"] = False
    return schema
