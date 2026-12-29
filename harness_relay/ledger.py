"""Append-only JSONL task ledger: every routing decision and outcome.

The ledger is the raw material for iterating the routing algorithm --
``stats`` aggregates win rate / latency / cost per harness from it.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict


class Ledger:
    def __init__(self, path: str | None):
        self.path = path

    def append(self, event: dict) -> dict:
        event = {"ts": time.time(), **event}
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)),
                        exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def events(self) -> list[dict]:
        if not self.path or not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def stats(self) -> dict:
        """Per-harness win rate, mean latency, calls, mock share."""
        agg: dict = defaultdict(lambda: {"calls": 0, "wins": 0,
                                         "latency": 0.0, "cost": 0.0,
                                         "mock_calls": 0})
        for event in self.events():
            if event.get("kind") != "call":
                continue
            row = agg[event["harness"]]
            row["calls"] += 1
            row["wins"] += 1 if event.get("ok") else 0
            row["latency"] += event.get("latency_s", 0.0)
            row["cost"] += event.get("cost", 0.0)
            row["mock_calls"] += 1 if event.get("mock") else 0
        return {name: {"calls": r["calls"],
                       "win_rate": (r["wins"] / r["calls"]
                                    if r["calls"] else None),
                       "mean_latency_s": (r["latency"] / r["calls"]
                                          if r["calls"] else None),
                       "total_cost": r["cost"],
                       "mock_calls": r["mock_calls"]}
                for name, r in sorted(agg.items())}
