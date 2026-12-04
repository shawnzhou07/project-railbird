"""Read and write the canonical JSONL artifact.

One hand per line. Append-only during a parse, so a long run streams to
disk instead of being held in memory, and a crashed run keeps what it had.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from .model import Hand


def write_hands(path: str | Path, hands: Iterable[Hand]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for hand in hands:
            fh.write(json.dumps(hand.to_dict(), sort_keys=True) + "\n")
            n += 1
    return n


def append_hand(path: str | Path, hand: Hand) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(hand.to_dict(), sort_keys=True) + "\n")


def read_hands(path: str | Path) -> Iterator[Hand]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield Hand.from_dict(json.loads(line))
