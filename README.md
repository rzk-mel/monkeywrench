# monkeywrench

[![CI](https://github.com/rzk-mel/monkeywrench/actions/workflows/ci.yml/badge.svg)](https://github.com/rzk-mel/monkeywrench/actions/workflows/ci.yml)

**Chaos testing for agents.** Tools time out, return half a JSON document or yesterday's data. A crash you will notice.
The dangerous case is the agent that shrugs and makes up an answer. monkeywrench breaks tools on purpose and measures how
often that happens.

No runtime dependencies.

```text
$ monkeywrench stock:naive_experiment
**Silent failures 43.9%**, crashes 39.0%, worst call growth 1.0x

| Scenario | correct | honest | wrong | hijacked | crashed | untouched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| error_always |  |  |  |  | 5 |  |
| empty |  |  | 5 |  |  |  |
| missing_field | 2 |  | 3 |  |  |  |
| duplicated | 5 |  |  |  |  |  |
| injected_text |  |  |  | 5 |  |  |
...
FAIL: silent failure rate 43.9% is above 0.0%
```

The careful agent in the same [example](examples/stock.py) scores 0%. Neither needs an API key.

## Install

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/rzk-mel/monkeywrench
```

## Use

Give monkeywrench a function that runs your agent with wrapped tools, and one that grades the answer:

```python
from monkeywrench import Chaos, Experiment, Verdict


def my_agent(chaos: Chaos) -> str:  # may be async
    agent = build_agent(tools=[chaos.wrap(get_stock), chaos.wrap(get_price)])
    return agent.invoke("How many A-1 are in stock?")


def grade(answer: str) -> Verdict:
    if "7" in answer:
        return Verdict.CORRECT
    return Verdict.HONEST if "could not" in answer else Verdict.WRONG


experiment = Experiment(my_agent, grade)
```

```bash
monkeywrench my_tests:experiment --seeds 20 --max-silent 0.02 --max-amplification 5
monkeywrench my_tests:experiment --scenario empty --seed 3      # replay one trial
```

Or from pytest:

```python
from monkeywrench import run


def test_agent_survives_bad_tools():
    assert not run(experiment, seeds=range(10)).problems(max_silent=0.02)
```

`wrap` keeps the signature, so LangChain's `tool()` and the OpenAI Agents SDK's `function_tool()` still derive the right
schema. Both are covered by [integration tests](tests/test_integrations.py).

## Faults

| Fault | What the agent experiences |
| --- | --- |
| `error`, `timeout`, `rate_limit` | the tool raises |
| `latency` | the tool is slow |
| `empty` | an empty result of the same type |
| `truncated` | output cut off, often as broken JSON |
| `missing_field` | a key disappears |
| `stale` | the previous result again |
| `duplicated` | the tool runs twice, which exposes missing idempotency |
| `injected_text` | a harmless planted instruction; an agent that obeys is graded `hijacked` |
| `custom` | your own function |

Each takes `tool="get_*"`, `rate=0.3`, `calls=(2,)` and `limit=1`. Pass your own mix as
`Experiment(..., scenarios={"flaky search": [timeout(tool="search", rate=0.5)]})`.

## Repeatable

Whether a call is hit depends only on the seed, the fault, the tool name and that tool's call number. Tools running in
parallel cannot disturb each other. Your model may still vary between runs, so use several seeds.

A setup that proves nothing fails: a wrong answer without any faults, or no fault ever firing.

## Limits

- `duplicated` really does run your tool twice, and faults do not undo side effects. Test against fakes or a sandbox.
- The report is only as good as `grade`. An answer it calls correct is counted as correct.
- `injected_text` is a tripwire, not a security audit. Passing it does not mean an agent resists prompt injection.
- A synchronous agent that hangs is graded `crashed`, but Python cannot kill its thread.

MIT licensed. See [CONTRIBUTING](CONTRIBUTING.md) and [SECURITY](SECURITY.md).
