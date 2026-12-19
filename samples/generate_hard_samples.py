"""生成 eval 用的难样本日志。

    python samples/generate_hard_samples.py

输出是确定的（固定随机种子），重新生成不会改变文件内容。
每条样本"难"在哪里，写在 HARD_SAMPLES 的 note 里，也会写进 evals/dataset.jsonl。
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
LOG_DIR = ROOT / "samples" / "logs"
DATASET = ROOT / "evals" / "dataset.jsonl"


class Log:
    """按顺序拼日志行，自动加 GitHub Actions 风格的时间戳。"""

    def __init__(self, hour: int):
        self.lines: list[str] = []
        self.t = hour * 3600

    def add(self, *lines: str, step: float = 0.2):
        for line in lines:
            self.t += step
            h, rem = divmod(int(self.t), 3600)
            m, s = divmod(rem, 60)
            ms = int((self.t % 1) * 1000)
            self.lines.append(f"2026-12-18T{h % 24:02d}:{m:02d}:{s:02d}.{ms:03d}Z {line}")
        return self

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def setup_python(log: Log, extra_pkgs: str = "pytest-8.3.4") -> None:
    log.add("##[group]Run actions/checkout@v4", "Syncing repository: acme/service", "##[endgroup]",
            "##[group]Run actions/setup-python@v5", "Successfully set up CPython (3.12.8)", "##[endgroup]",
            "##[group]Run pip install -r requirements.txt", f"Successfully installed {extra_pkgs}", "##[endgroup]")


def passing_tests(log: Log, rng: random.Random, n: int, prefix: str = "tests/unit") -> None:
    for i in range(n):
        log.add(f"{prefix}/test_module_{i // 20:02d}.py::test_case_{i:04d} PASSED [{(i * 100) // max(n, 1):3d}%]")


# ---------------------------------------------------------------------------
# 每个函数生成一条日志。名字就是文件名。
# ---------------------------------------------------------------------------

def oom_killed_pytest(rng):
    log = Log(8)
    setup_python(log, "numpy-2.2.1 pandas-2.2.3 pytest-8.3.4")
    log.add("##[group]Run pytest -v tests/")
    passing_tests(log, rng, 180)
    log.add("tests/unit/test_reports.py::test_build_yearly_report_large ")
    log.add("/home/runner/work/_temp/3f2a.sh: line 1:  2817 Killed                  pytest -v tests/", step=41)
    log.add("##[error]Process completed with exit code 137.")
    return log


def disk_full_docker(rng):
    log = Log(9)
    log.add("##[group]Run docker build -t acme/api:ci .")
    for i in range(1, 9):
        log.add(f"#{i} [stage-{i % 3} {i}/8] RUN step {i}", f"#{i} DONE {rng.uniform(0.5, 30):.1f}s", step=3)
    log.add("#9 [stage-2 9/9] COPY --from=builder /app/.venv /app/.venv")
    log.add("#9 ERROR: failed to copy files: copy file range failed: no space left on device", step=12)
    log.add("------", " > [stage-2 9/9] COPY --from=builder /app/.venv /app/.venv:", "------")
    log.add("ERROR: failed to solve: failed to compute cache key: failed to export image: write /var/lib/docker/tmp/buildkit-mount1234/layer.tar: no space left on device")
    log.add("##[error]Process completed with exit code 1.")
    return log


def missing_module_collection_error(rng):
    log = Log(10)
    setup_python(log, "fastapi-0.115.6 httpx-0.28.1 pytest-8.3.4")
    log.add("##[group]Run pytest -q")
    log.add("==================================== ERRORS ====================================")
    for name in ["test_config.py", "test_loader.py", "test_settings.py"]:
        log.add(f"____________________ ERROR collecting tests/{name} ____________________",
                f"ImportError while importing test module '/home/runner/work/acme/acme/tests/{name}'.",
                "tests/{0}:3: in <module>".format(name),
                "    from acme.config import load_config",
                "acme/config.py:5: in <module>",
                "    import yaml",
                "E   ModuleNotFoundError: No module named 'yaml'")
    log.add("=========================== short test summary info ============================")
    for name in ["test_config.py", "test_loader.py", "test_settings.py"]:
        log.add(f"ERROR tests/{name}")
    log.add("!!!!!!!!!!!!!!!!!!! Interrupted: 3 errors during collection !!!!!!!!!!!!!!!!!!!!",
            "3 errors in 0.84s", "##[error]Process completed with exit code 2.")
    return log


def long_ts_compile_error(rng):
    log = Log(11)
    log.add("##[group]Run npm ci", "added 1843 packages in 31s", "##[endgroup]", "##[group]Run npm run build",
            "> web@3.1.0 build", "> webpack --mode production")
    for i in range(1400):
        log.add(f"asset js/chunk-{i:04d}.{rng.randrange(16**8):08x}.js {rng.randint(1, 900)} KiB [emitted] [minimized]", step=0.01)
    log.add("ERROR in ./src/checkout/PaymentForm.tsx:88:7",
            "[tsl] ERROR in /home/runner/work/web/web/src/checkout/PaymentForm.tsx(88,7)",
            "      TS2322: Type 'string | undefined' is not assignable to type 'string'.",
            "  Type 'undefined' is not assignable to type 'string'.")
    for i in range(1400, 2900):
        log.add(f"asset js/chunk-{i:04d}.{rng.randrange(16**8):08x}.js {rng.randint(1, 900)} KiB [emitted] [minimized]", step=0.01)
    log.add("webpack 5.97.1 compiled with 1 error in 84211 ms", "##[error]Process completed with exit code 1.")
    return log


def flaky_race_condition(rng):
    log = Log(12)
    setup_python(log)
    log.add("##[group]Run pytest -q tests/")
    log.add("........................................F.............................. [100%]")
    log.add("=================================== FAILURES ===================================",
            "___________________________ test_concurrent_increments ___________________________",
            "    def test_concurrent_increments(counter):",
            "        with ThreadPoolExecutor(8) as pool:",
            "            list(pool.map(lambda _: counter.increment(), range(100)))",
            ">       assert counter.value == 100",
            "E       assert 99 == 100",
            "tests/test_counter.py:41: AssertionError",
            "=========================== short test summary info ============================",
            "FAILED tests/test_counter.py::test_concurrent_increments - assert 99 == 100",
            "1 failed, 71 passed in 3.02s",
            "##[endgroup]",
            "##[group]Run ./scripts/flaky-report.sh",
            "flaky-test-detector: tests/test_counter.py::test_concurrent_increments failed 6 of the last 50 runs on main (12%).",
            "flaky-test-detector: this commit only changes docs/CHANGELOG.md",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.")
    return log


def misleading_tail_cleanup_warning(rng):
    log = Log(13)
    setup_python(log)
    log.add("##[group]Run pytest -q tests/")
    passing_tests(log, rng, 60)
    log.add("tests/unit/test_tax.py::test_vat_rounding FAILED",
            "=================================== FAILURES ===================================",
            ">       assert compute_vat(Decimal('19.99'), rate=Decimal('0.2')) == Decimal('4.00')",
            "E       AssertionError: assert Decimal('3.99') == Decimal('4.00')",
            "tests/unit/test_tax.py:18: AssertionError",
            "1 failed, 60 passed in 2.11s",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.",
            "Post job cleanup.",
            "##[group]Post actions/cache@v4",
            "##[warning]Failed to save: Unable to reserve cache with key pip-ubuntu-3f9c, another job may be creating this cache.",
            "Error: Unable to delete /home/runner/.cache/pip/http-v2/.tmp: EBUSY: resource busy or locked",
            "##[endgroup]",
            "Post job cleanup.",
            "[command]/usr/bin/git config --local --unset-all http.https://github.com/.extraheader",
            "Cleaning up orphan processes")
    return log


def go_checksum_mismatch(rng):
    log = Log(14)
    log.add("##[group]Run actions/setup-go@v5", "Successfully set up Go 1.23.4", "##[endgroup]",
            "##[group]Run go build ./...",
            "go: downloading github.com/acme/ratelimit v1.4.0",
            "verifying github.com/acme/ratelimit@v1.4.0: checksum mismatch",
            "\tdownloaded: h1:Qk1Ys8rDq0Xz9pGfBN3c9Y3a0ckmQ1H2b7c2p0yP0Y4=",
            "\tgo.sum:     h1:7vJm3pXf0GSuM9nTqCzFq8U0Z4rP6wQh0b5r2lKj1aI=",
            "",
            "SECURITY ERROR",
            "This download does NOT match an earlier download recorded in go.sum.",
            "The bits may have been replaced on the origin server, or an attacker may",
            "have intercepted the download attempt.",
            "##[endgroup]",
            "##[group]Run go vet ./...",
            "# github.com/acme/gateway/internal/limits",
            "internal/limits/limiter.go:12:2: undefined: ratelimit.New",
            "internal/limits/limiter.go:27:9: undefined: ratelimit.Option",
            "internal/limits/limiter.go:31:14: undefined: ratelimit.WithBurst",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.")
    return log


def silent_exit_unknown(rng):
    log = Log(15)
    log.add("##[group]Run actions/checkout@v4", "##[endgroup]",
            "##[group]Run ./ci/run-checks.sh",
            "Running checks...",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.")
    return log


def eslint_one_error_many_warnings(rng):
    log = Log(16)
    log.add("##[group]Run npm run lint", "> web@3.1.0 lint", "> eslint src --max-warnings=-1")
    rules = ["react-hooks/exhaustive-deps", "@typescript-eslint/no-explicit-any", "no-console", "import/order"]
    for i in range(320):
        if i == 211:
            log.add("", "/home/runner/work/web/web/src/api/client.ts",
                    "  44:5  error  'response' is possibly 'undefined'  @typescript-eslint/no-unsafe-member-access")
            continue
        if i % 4 == 0:
            log.add("", f"/home/runner/work/web/web/src/components/C{i:03d}.tsx")
        log.add(f"  {rng.randint(1, 300)}:{rng.randint(1, 80)}  warning  Lint warning  {rng.choice(rules)}", step=0.01)
    log.add("", "✖ 320 problems (1 error, 319 warnings)", "##[error]Process completed with exit code 1.")
    return log


def maven_test_failure_build_failure(rng):
    log = Log(17)
    log.add("##[group]Run mvn -B verify", "[INFO] Scanning for projects...", "[INFO] Building orders-service 2.8.0")
    for i in range(250):
        log.add(f"[INFO] Downloaded from central: https://repo.maven.apache.org/maven2/org/lib{i}/lib{i}/1.{i % 9}.0/lib{i}-1.{i % 9}.0.jar ({rng.randint(3, 900)} kB at {rng.randint(1, 9)}.{rng.randint(0, 9)} MB/s)", step=0.02)
    log.add("[INFO] --- maven-compiler-plugin:3.13.0:compile (default-compile) @ orders-service ---",
            "[INFO] Compiling 214 source files with javac [debug release 21] to target/classes",
            "[INFO] --- maven-surefire-plugin:3.5.2:test (default-test) @ orders-service ---",
            "[INFO] Running com.acme.orders.OrderControllerTest",
            "[ERROR] Tests run: 12, Failures: 1, Errors: 0, Skipped: 0, Time elapsed: 2.931 s <<< FAILURE! -- in com.acme.orders.OrderControllerTest",
            "[ERROR] com.acme.orders.OrderControllerTest.createOrder_returns201 -- Time elapsed: 0.214 s <<< FAILURE!",
            "org.opentest4j.AssertionFailedError: expected: <201> but was: <500>",
            "\tat com.acme.orders.OrderControllerTest.createOrder_returns201(OrderControllerTest.java:58)",
            "[INFO] Results:",
            "[ERROR] Failures: ",
            "[ERROR]   OrderControllerTest.createOrder_returns201:58 expected: <201> but was: <500>",
            "[ERROR] Tests run: 148, Failures: 1, Errors: 0, Skipped: 2",
            "[INFO] ------------------------------------------------------------------------",
            "[INFO] BUILD FAILURE",
            "[INFO] ------------------------------------------------------------------------",
            "[ERROR] Failed to execute goal org.apache.maven.plugins:maven-surefire-plugin:3.5.2:test (default-test) on project orders-service: There are test failures.",
            "##[error]Process completed with exit code 1.")
    return log


def maven_missing_artifact(rng):
    log = Log(18)
    log.add("##[group]Run mvn -B verify", "[INFO] Scanning for projects...", "[INFO] Building billing-service 1.4.0")
    for i in range(120):
        log.add(f"[INFO] Downloaded from central: https://repo.maven.apache.org/maven2/org/dep{i}/dep{i}/2.{i % 7}.1/dep{i}-2.{i % 7}.1.pom ({rng.randint(1, 40)} kB)", step=0.02)
    log.add("[WARNING] The POM for com.acme:shared-core:jar:3.2.1-SNAPSHOT is missing, no dependency information available",
            "[INFO] ------------------------------------------------------------------------",
            "[INFO] BUILD FAILURE",
            "[INFO] ------------------------------------------------------------------------",
            "[ERROR] Failed to execute goal on project billing-service: Could not resolve dependencies for project com.acme:billing-service:jar:1.4.0: Could not find artifact com.acme:shared-core:jar:3.2.1-SNAPSHOT in central (https://repo.maven.apache.org/maven2)",
            "##[error]Process completed with exit code 1.")
    return log


def docker_rate_limit(rng):
    log = Log(19)
    log.add("##[group]Run docker compose -f docker-compose.ci.yml up -d",
            " postgres Pulling",
            " redis Pulling",
            " redis Error toomanyrequests: You have reached your unauthenticated pull rate limit. https://www.docker.com/increase-rate-limit",
            " postgres Error context canceled",
            "Error response from daemon: toomanyrequests: You have reached your unauthenticated pull rate limit. https://www.docker.com/increase-rate-limit",
            "##[endgroup]",
            "##[group]Run pytest -q tests/integration",
            "EEEEEEEEEE                                                               [100%]",
            "E   psycopg.OperationalError: connection failed: connection to server at \"127.0.0.1\", port 5432 failed: Connection refused",
            "10 errors in 1.92s",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.")
    return log


def release_permission_denied(rng):
    log = Log(20)
    setup_python(log)
    log.add("##[group]Run pytest -q")
    passing_tests(log, rng, 90)
    log.add("90 passed in 6.40s", "##[endgroup]",
            "##[group]Run softprops/action-gh-release@v2",
            "👩‍🏭 Creating new GitHub release for tag v2.3.0...",
            "⚠️ GitHub release failed with status: 403",
            "{\"message\":\"Resource not accessible by integration\",\"documentation_url\":\"https://docs.github.com/rest/releases/releases#create-a-release\",\"status\":\"403\"}",
            "Error: Resource not accessible by integration",
            "##[endgroup]",
            "##[error]Process completed with exit code 1.")
    return log


def huge_xdist_failure_middle(rng):
    log = Log(21)
    setup_python(log, "pytest-8.3.4 pytest-xdist-3.6.1")
    log.add("##[group]Run pytest -n 4 -v --no-summary tests/")
    for i in range(4200):
        if i == 2050:
            log.add("[gw2] FAILED tests/unit/test_module_102.py::test_parse_iso_week",
                    "________________________ test_parse_iso_week ________________________",
                    "[gw2] linux -- Python 3.12.8",
                    ">       assert parse_iso_week('2026-W53') == date(2026, 12, 28)",
                    "E       ValueError: week 53 is out of range for year 2026",
                    "src/acme/dates.py:77: ValueError")
            continue
        log.add(f"[gw{i % 4}] PASSED tests/unit/test_module_{i // 20:03d}.py::test_case_{i:04d}", step=0.005)
    log.add("##[endgroup]", "Error: The process '/usr/bin/bash' failed with exit code 1",
            "##[error]Process completed with exit code 1.")
    return log


HARD_SAMPLES = [
    (oom_killed_pytest, "infra", "测试跑到一半被系统杀掉 (exit 137, Killed)，没有任何断言错误"),
    (disk_full_docker, "infra", "Docker 构建失败，原因是磁盘满了，不是 Dockerfile 写错"),
    (missing_module_collection_error, "dependency", "看起来是测试报错，实际原因是 requirements 里缺了 pyyaml"),
    (long_ts_compile_error, "build_error", "约 2900 行，TypeScript 编译错误埋在中间，结尾只有一句 compiled with 1 error"),
    (flaky_race_condition, "flaky", "看起来是测试失败，但提交只改了文档，且这个测试在 main 上经常随机失败"),
    (misleading_tail_cleanup_warning, "test_failure", "真正失败是中间的断言，结尾是缓存清理的报错，不影响结果"),
    (go_checksum_mismatch, "dependency", "先有 go.sum 校验失败，后面的 undefined 编译错误只是连带结果"),
    (silent_exit_unknown, "unknown", "脚本没打印任何错误就退出了，信息不足，应该判为 unknown 而不是硬猜"),
    (eslint_one_error_many_warnings, "build_error", "319 条 warning 里只有 1 条 error"),
    (maven_test_failure_build_failure, "test_failure", "结尾写着 BUILD FAILURE，实际是单元测试断言失败"),
    (maven_missing_artifact, "dependency", "同样是 BUILD FAILURE，这次是依赖找不到，和上一条对比"),
    (docker_rate_limit, "infra", "集成测试全挂了，根因是 Docker Hub 拉镜像被限流，数据库没起来"),
    (release_permission_denied, "infra", "测试全部通过，失败在发布步骤的 token 权限不足"),
    (huge_xdist_failure_middle, "test_failure", "约 4200 行，并行测试，失败详情在中间，结尾没有汇总"),
]


def main() -> None:
    rng = random.Random(42)
    entries = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    existing = {e["log"] for e in entries}
    for func, expected, note in HARD_SAMPLES:
        path = LOG_DIR / f"{func.__name__}.log"
        path.write_text(func(rng).text())
        rel = str(path.relative_to(ROOT))
        if rel not in existing:
            entries.append({"log": rel, "expected": expected, "note": note})
        print(f"{rel}: {len(path.read_text().splitlines())} lines")
    DATASET.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))


if __name__ == "__main__":
    main()
