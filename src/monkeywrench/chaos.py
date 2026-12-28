"""Wraps tools and decides, reproducibly, which calls go wrong."""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import random
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar, cast

from .faults import Fault

P = ParamSpec("P")
R = TypeVar("R")
_NOTHING = object()


@dataclass(frozen=True)
class Event:
    """One tool call as it happened."""

    tool: str
    call: int
    faults: tuple[str, ...]


class Chaos:
    """Applies a list of faults to wrapped tools.

    Whether a call is hit depends only on the seed, the fault, the tool name
    and how many times that tool has been called. Parallel calls to different
    tools therefore cannot change each other's fate, and a failing seed can be
    replayed.
    """

    def __init__(self, faults: Iterable[Fault] = (), *, seed: int = 0, sleep: bool = True) -> None:
        self.faults = tuple(faults)
        self.seed = seed
        self.events: list[Event] = []
        self._sleep = sleep
        self._counts: Counter[str] = Counter()
        self._fired: Counter[tuple[int, str]] = Counter()
        self._previous: dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def calls(self) -> dict[str, int]:
        """How often the agent called each tool."""
        with self._lock:
            return dict(self._counts)

    @property
    def fired(self) -> int:
        """Number of calls that were affected by at least one fault."""
        with self._lock:
            return sum(bool(e.faults) for e in self.events)

    def _rng(self, index: int, tool: str, call: int) -> random.Random:
        return random.Random(f"{self.seed}/{index}/{tool}/{call}")  # noqa: S311  # nosec B311

    def _select(self, tool: str) -> list[tuple[Fault, random.Random]]:
        with self._lock:
            self._counts[tool] += 1
            call = self._counts[tool]
            chosen = []
            for index, fault in enumerate(self.faults):
                rng = self._rng(index, tool, call)
                if not fault.matches(tool, call) or rng.random() >= fault.rate:
                    continue
                if fault.limit is not None and self._fired[index, tool] >= fault.limit:
                    continue
                if fault.stale and tool not in self._previous:
                    continue
                self._fired[index, tool] += 1
                chosen.append((fault, rng))
            self.events.append(Event(tool, call, tuple(f.kind for f, _ in chosen)))
            return chosen

    def _previous_result(self, tool: str, chosen: list[tuple[Fault, random.Random]]) -> Any:
        with self._lock:
            return self._previous[tool] if any(f.stale for f, _ in chosen) else _NOTHING

    def _transform(self, tool: str, result: Any, old: Any, chosen: list[tuple[Fault, random.Random]]) -> Any:
        with self._lock:
            self._previous[tool] = _snapshot(result)
        value = result if old is _NOTHING else _snapshot(old)
        for fault, rng in chosen:
            if fault.change:
                value = fault.change(value, rng)
        return value

    def wrap(self, fn: Callable[P, R], *, name: str | None = None) -> Callable[P, R]:
        """Return ``fn`` with faults applied. Signature and docs are kept."""
        tool = name or getattr(fn, "__name__", None) or type(fn).__name__

        def plan() -> tuple[list[tuple[Fault, random.Random]], float, BaseException | None, int]:
            chosen = self._select(tool)
            delay = sum(f.delay for f, _ in chosen) if self._sleep else 0.0
            raised = next((f.before(rng) for f, rng in chosen if f.before), None)
            return chosen, delay, raised, 1 + any(f.repeat for f, _ in chosen)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def awrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                chosen, delay, raised, times = plan()
                if delay:
                    await asyncio.sleep(delay)
                if raised:
                    raise raised
                old = self._previous_result(tool, chosen)
                result: Any = None
                for _ in range(times):
                    result = await fn(*args, **kwargs)
                return self._transform(tool, result, old, chosen)

            return cast("Callable[P, R]", awrapper)

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            chosen, delay, raised, times = plan()
            if delay:
                time.sleep(delay)
            if raised:
                raise raised
            old = self._previous_result(tool, chosen)
            result: Any = None
            for _ in range(times):
                result = fn(*args, **kwargs)
            return cast("R", self._transform(tool, result, old, chosen))

        return wrapper


def _snapshot(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return value  # e.g. a client handle; returning it unchanged is the best option
