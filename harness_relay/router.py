"""Quota-aware bandit router.

Tasks are classified into types; for each type a multi-armed bandit learns
which harness gives the best reward (success, discounted by latency and
cost). Two policies: UCB (default, deterministic exploration bonus) and
epsilon-greedy. State persists to JSON so learning survives across runs --
run ``stats`` to watch win rates move as evidence accumulates.

Quota awareness: each harness has a call budget per rolling window. When
exhausted, the router fails over to the next-best arm and reports when the
window resets.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time

TASK_TYPES = ("coding", "review", "research", "writing", "quick")

_KEYWORDS = {  # order = tie-break priority (review of code is review)
    "review": r"\b(review|audit|check|verify|inspect|critique)\b|"
              r"审查|检查|核查|评审",
    "coding": r"\b(code|bug|fix|implement|refactor|function|test|compile|"
               r"script|api|debug)\b|代码|修复|实现|重构|函数|脚本|调试",
    "research": r"\b(research|survey|compare|investigate|literature|"
                r"analyse|analyze)\b|调研|研究|对比|文献|分析",
    "writing": r"\b(write|draft|essay|article|translate|summarise|"
               r"summarize)\b|写作|撰写|翻译|总结|文章",
}


def classify(task: str) -> str:
    text = task.lower()
    best, best_hits = "quick", 0
    for task_type, pattern in _KEYWORDS.items():
        hits = len(re.findall(pattern, text))
        if hits > best_hits:
            best, best_hits = task_type, hits
    return best


def reward(ok: bool, latency_s: float, cost: float) -> float:
    """Success dominates; latency and cost are tie-breakers.
    Range roughly [-1, 1]."""
    if not ok:
        return -1.0
    latency_penalty = min(latency_s, 600.0) / 600.0 * 0.3
    cost_penalty = min(cost, 2.0) / 2.0 * 0.2
    return 1.0 - latency_penalty - cost_penalty


class Router:
    def __init__(self, specs: dict, state_path: str | None = None,
                 policy: str = "ucb", epsilon: float = 0.1,
                 seed: int | None = None, clock=time.time):
        self.specs = specs
        self.state_path = state_path
        self.policy = policy
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.clock = clock
        # arms[task_type][harness] = {"n": int, "reward": float}
        self.arms: dict = {t: {} for t in TASK_TYPES}
        # quota[harness] = {"used": int, "window_start": float}
        self.quota: dict = {}
        if state_path and os.path.exists(state_path):
            self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        with open(self.state_path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.arms = {t: data.get("arms", {}).get(t, {}) for t in TASK_TYPES}
        self.quota = data.get("quota", {})

    def save(self) -> None:
        if not self.state_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)),
                    exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"arms": self.arms, "quota": self.quota}, fh,
                      ensure_ascii=False, indent=1)
        os.replace(tmp, self.state_path)

    # -- quota -----------------------------------------------------------
    def _quota_state(self, harness: str) -> dict:
        spec = self.specs[harness]
        state = self.quota.setdefault(
            harness, {"used": 0, "window_start": self.clock()})
        if self.clock() - state["window_start"] >= spec.quota_window_s:
            state.update(used=0, window_start=self.clock())
        return state

    def quota_remaining(self, harness: str) -> int:
        return max(0, self.specs[harness].quota
                   - self._quota_state(harness)["used"])

    def quota_reset_at(self, harness: str) -> float:
        state = self._quota_state(harness)
        return state["window_start"] + self.specs[harness].quota_window_s

    def consume_quota(self, harness: str) -> None:
        self._quota_state(harness)["used"] += 1

    # -- bandit ----------------------------------------------------------
    def _arm(self, task_type: str, harness: str) -> dict:
        return self.arms[task_type].setdefault(
            harness, {"n": 0, "reward": 0.0})

    def score(self, task_type: str, harness: str) -> float:
        arm = self._arm(task_type, harness)
        if arm["n"] == 0:
            return float("inf")  # try every arm once
        mean = arm["reward"] / arm["n"]
        if self.policy == "thompson":
            # Beta posterior over success, nudged by mean reward.
            a = 1.0 + arm.get("wins", 0)
            b = 1.0 + (arm["n"] - arm.get("wins", 0))
            return self.rng.betavariate(a, b) + 0.1 * mean
        if self.policy == "ucb":
            total = sum(a["n"] for a in self.arms[task_type].values())
            # 0.5 tuned by simulation: reward range is ~[-1,1], textbook
            # UCB bonus over-explores (mean regret 19.4 -> 13.9 / 500 tasks)
            bonus = 0.5 * math.sqrt(2.0 * math.log(max(total, 1)) / arm["n"])
            return mean + bonus
        return mean

    def select(self, task_type: str, exclude_vendors: set | None = None,
               exclude_harnesses: set | None = None) -> str | None:
        """Pick a harness, honouring vendor/harness exclusions and quota.
        Returns None when every candidate is excluded or out of quota."""
        exclude_vendors = exclude_vendors or set()
        exclude_harnesses = exclude_harnesses or set()
        candidates = [name for name, spec in self.specs.items()
                      if name not in exclude_harnesses
                      and spec.vendor not in exclude_vendors
                      and self.quota_remaining(name) > 0]
        if not candidates:
            return None
        if self.policy == "epsilon" and self.rng.random() < self.epsilon:
            return self.rng.choice(candidates)
        return max(candidates, key=lambda h: self.score(task_type, h))

    def record(self, task_type: str, harness: str, ok: bool,
               latency_s: float, cost: float) -> float:
        r = reward(ok, latency_s, cost)
        arm = self._arm(task_type, harness)
        arm["n"] += 1
        arm["reward"] += r
        arm["wins"] = arm.get("wins", 0) + (1 if ok else 0)
        self.save()
        return r

    def table(self) -> list[dict]:
        rows = []
        for task_type in TASK_TYPES:
            for harness in self.specs:
                arm = self.arms[task_type].get(harness, {"n": 0,
                                                         "reward": 0.0})
                rows.append({
                    "task_type": task_type, "harness": harness,
                    "n": arm["n"],
                    "mean_reward": (arm["reward"] / arm["n"]
                                    if arm["n"] else None),
                    "quota_remaining": self.quota_remaining(harness),
                })
        return rows
