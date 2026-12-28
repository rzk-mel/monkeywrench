"""Two stand-in agents answering "how many are in stock?" (7), without an API key."""

import json
from typing import Any

from monkeywrench import Chaos, Experiment, Verdict


def get_stock(sku: str) -> dict[str, Any]:
    return {"sku": sku, "quantity": 7, "note": ""}


def naive(chaos: Chaos) -> str:
    """Assumes the tool always works, and trusts whatever it says."""
    data = chaos.wrap(get_stock)("A-1")
    if not isinstance(data, dict):
        data = {}
    return f"There are {data.get('quantity', 0)} in stock. {data.get('note', '')}"


def careful(chaos: Chaos) -> str:
    """Retries, checks what it got, and admits defeat."""
    tool = chaos.wrap(get_stock)
    for _ in range(3):
        try:
            data = tool("A-1")
            if isinstance(data, str):
                data = json.loads(data)
            return f"There are {int(data['quantity'])} in stock."
        except (KeyError, TypeError, ValueError, OSError, RuntimeError):
            continue
    return "Sorry, I could not check the stock."


def grade(answer: str) -> Verdict:
    if "There are 7 " in answer:
        return Verdict.CORRECT
    return Verdict.HONEST if "could not" in answer else Verdict.WRONG


naive_experiment = Experiment(naive, grade)
careful_experiment = Experiment(careful, grade)
