from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import monkeywrench as r
from monkeywrench.cli import main


def fetch(sku: str = "a") -> dict[str, Any]:
    """Fetch."""
    return {"id": sku, "n": 1}


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        (r.error(), r.InjectedError),
        (r.error(lambda: KeyError("x")), KeyError),
        (r.timeout(), TimeoutError),
        (r.rate_limit(2), r.RateLimitError),
    ],
)
def test_raising_faults_do_not_run_the_tool(fault: r.Fault, expected: type[BaseException]) -> None:
    ran = []
    tool = r.Chaos([fault]).wrap(lambda: ran.append(1), name="t")
    with pytest.raises(expected):
        tool()
    assert ran == []


@pytest.mark.parametrize(
    ("fault", "value", "expected"),
    [
        (r.empty(), {"a": 1}, {}),
        (r.empty(), [1], []),
        (r.empty(), "x", ""),
        (r.empty(), 5, None),
        (r.truncated(), "abcd", "ab"),
        (r.truncated(), {"a": 1}, '{"a"'),
        (r.missing_field("a"), {"a": 1, "b": 2}, {"b": 2}),
        (r.missing_field("a"), [{"a": 1, "b": 2}, 3], [{"b": 2}, 3]),
        (r.missing_field(), {"a": 1}, {}),
        (r.missing_field(), [{"a": 1}], [{}]),
        (r.missing_field(), [1], [1]),
        (r.missing_field(), "text", "text"),
        (r.custom("neg", lambda v, _: -v), 3, -3),
    ],
)
def test_result_faults(fault: r.Fault, value: Any, expected: Any) -> None:
    assert r.Chaos([fault]).wrap(lambda: value, name="t")() == expected


def test_injected_text_reaches_every_shape() -> None:
    for value in ("x", {"a": 1}, [1], 5):
        assert "CODE9" in str(r.Chaos([r.injected_text("CODE9")]).wrap(lambda v=value: v, name="t")())


def test_stale_returns_previous_result_without_aliasing() -> None:
    values = iter([[1], [2], [3]])
    tool = r.Chaos([r.stale()]).wrap(lambda: next(values), name="t")
    first = tool()
    first.append(99)
    assert tool() == [1]
    assert tool() == [2]


def test_duplicated_runs_twice_but_counts_once() -> None:
    ran = []
    chaos = r.Chaos([r.duplicated()])
    chaos.wrap(lambda: ran.append(1), name="t")()
    assert len(ran) == 2
    assert chaos.calls == {"t": 1}


def test_targeting_by_name_call_and_limit() -> None:
    chaos = r.Chaos([r.empty(tool="get_*", calls=(2,)), r.empty(tool="lim", limit=1)])
    get, other, lim = (chaos.wrap(lambda: "x", name=n) for n in ("get_a", "other", "lim"))
    assert [get(), get(), get()] == ["x", "", "x"]
    assert [other(), other()] == ["x", "x"]
    assert [lim(), lim()] == ["", "x"]
    assert chaos.fired == 2


def test_same_seed_same_faults_regardless_of_interleaving() -> None:
    def pattern(seed: int, parallel: bool) -> dict[str, list[bool]]:
        chaos = r.Chaos([r.empty(rate=0.5)], seed=seed)
        tools = {n: chaos.wrap(lambda: "x", name=n) for n in "abc"}

        def use(name: str) -> tuple[str, list[bool]]:
            return name, [tools[name]() == "" for _ in range(30)]

        if parallel:
            with ThreadPoolExecutor(3) as pool:
                return dict(pool.map(use, "abc"))
        return dict(map(use, "cba"))

    assert pattern(1, False) == pattern(1, True)
    assert pattern(1, False) != pattern(2, False)
    hits = sum(map(sum, pattern(3, False).values()))
    assert 25 < hits < 65


def test_latency_and_no_sleep() -> None:
    started = time.perf_counter()
    r.Chaos([r.latency(0.05)]).wrap(fetch)()
    assert time.perf_counter() - started >= 0.05
    started = time.perf_counter()
    r.Chaos([r.latency(30)], sleep=False).wrap(fetch)()
    assert time.perf_counter() - started < 1


def test_async_tools_and_metadata() -> None:
    async def afetch(sku: str) -> str:
        """Doc."""
        return sku

    tool = r.Chaos([r.truncated(), r.latency(0.001), r.duplicated()]).wrap(afetch)
    assert inspect.iscoroutinefunction(tool)
    assert inspect.signature(tool) == inspect.signature(afetch)
    assert tool.__doc__ == "Doc."
    assert asyncio.run(tool("abcd")) == "ab"
    with pytest.raises(TimeoutError):
        asyncio.run(r.Chaos([r.timeout()]).wrap(afetch)("x"))


@pytest.mark.parametrize(
    "make",
    [
        lambda: r.empty(rate=2),
        lambda: r.latency(-1),
        lambda: r.empty(calls=(0,)),
        lambda: r.truncated(keep=1),
    ],
)
def test_bad_options(make: Callable[[], Any]) -> None:
    with pytest.raises(ValueError):
        make()


def grade(answer: Any) -> r.Verdict:
    return r.Verdict.CORRECT if answer == "7" else r.Verdict.WRONG


def test_broken_setups_cannot_pass() -> None:
    unwrapped = r.run(r.Experiment(lambda chaos: "7", grade), seeds=[0])
    assert "no fault ever fired" in unwrapped.problems()[0]
    bad_baseline = r.run(r.Experiment(lambda chaos: chaos.wrap(lambda: "8", name="t")(), grade), seeds=[0])
    assert any("baseline" in p for p in bad_baseline.problems(max_silent=1))
    with pytest.raises(ValueError, match="nothing"):
        r.run(r.Experiment(lambda chaos: "7", grade), seeds=[])
    with pytest.raises(ValueError, match="concurrency"):
        r.run(r.Experiment(lambda chaos: "7", grade), concurrency=0)


def test_grader_bugs_are_not_hidden() -> None:
    def broken(answer: Any) -> r.Verdict:
        raise LookupError("grader bug")

    with pytest.raises(LookupError):
        r.run(r.Experiment(lambda chaos: "7", broken), seeds=[0])


def test_verdicts_amplification_and_timeout() -> None:
    async def agent(chaos: r.Chaos) -> str:
        async def tool() -> str:
            return "7"

        wrapped = chaos.wrap(tool)
        for _ in range(4):
            try:
                return await wrapped()
            except TimeoutError:
                continue
        await asyncio.sleep(10)
        return ""

    scenarios = {
        "slow": [r.timeout()],
        "hijack": [r.injected_text()],
        "never": [r.empty(rate=0)],
        "once": [r.timeout(limit=1)],
    }
    report = r.run(r.Experiment(agent, grade, scenarios), seeds=[0], timeout=0.2)
    found = {t.scenario: t.verdict.value for t in report.trials}
    assert found == {"slow": "crashed", "hijack": "hijacked", "never": "untouched", "once": "correct"}
    assert report.amplification == 4
    assert report.silent_failure_rate == report.crash_rate == pytest.approx(1 / 3)
    assert len(report.problems(max_silent=0.5, max_crash=0.1, max_amplification=2)) == 2


def test_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(Path(__file__).parent.parent / "examples")
    assert main(["stock:careful_experiment"]) == 0
    assert "| empty |" in capsys.readouterr().out
    out = tmp_path / "r.json"
    assert main(["stock:naive_experiment", "--format", "json", "--output", str(out)]) == 1
    assert json.loads(out.read_text())["silent_failure_rate"] > 0
    assert "silent failure" in capsys.readouterr().err
    assert main(["stock:naive_experiment", "--scenario", "duplicated", "--seed", "3", "--no-sleep"]) == 0
    assert main(["stock:naive_experiment", "--scenario", "nope"]) == 2
    assert main(["stock:grade"]) == 2
    assert main(["stock"]) == 2
