"""Task pipeline: plan -> execute -> cross-vendor review -> gate.

Hard rule: the reviewer must come from a different vendor than the
executor (write/review separation). The router enforces it via vendor
exclusion; the relay double-checks and refuses same-vendor review.
On failure or rejection the task retries on a different harness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .adapters import Adapter
from .ledger import Ledger
from .router import Router, classify


@dataclass
class RelayOutcome:
    task: str
    task_type: str
    ok: bool
    output: str = ""
    executor: str = ""
    reviewer: str = ""
    attempts: int = 0
    history: list = field(default_factory=list)


class Relay:
    def __init__(self, adapters: dict[str, Adapter], router: Router,
                 ledger: Ledger, max_attempts: int = 3,
                 timeout_s: float = 600.0):
        self.adapters = adapters
        self.router = router
        self.ledger = ledger
        self.max_attempts = max_attempts
        self.timeout_s = timeout_s
        self.unavailable: set = set()  # auth-failed this session

    def _call(self, harness: str, prompt: str, task_type: str,
              role: str) -> object:
        adapter = self.adapters[harness]
        self.router.consume_quota(harness)
        result = adapter.run(prompt, task_type=task_type,
                             timeout_s=self.timeout_s)
        if getattr(result, "error_kind", "") in ("auth", "quota"):
            # Not logged in / out of quota says nothing about harness
            # quality: do not poison the bandit, exclude for this session.
            self.unavailable.add(harness)
            r = 0.0
        else:
            r = self.router.record(task_type, harness, result.ok,
                                   result.latency_s, result.cost)
        self.ledger.append({
            "kind": "call", "role": role, "task_type": task_type,
            "harness": harness, "vendor": result.vendor,
            "ok": result.ok, "latency_s": round(result.latency_s, 4),
            "cost": result.cost, "reward": round(r, 4),
            "mock": result.mock, "error": result.error,
            "error_kind": getattr(result, "error_kind", ""),
        })
        return result

    def run(self, task: str, task_type: str | None = None) -> RelayOutcome:
        task_type = task_type or classify(task)
        outcome = RelayOutcome(task=task, task_type=task_type, ok=False)
        tried: set = set()
        for attempt in range(1, self.max_attempts + 1):
            outcome.attempts = attempt
            executor = self.router.select(
                task_type, exclude_harnesses=tried | self.unavailable)
            if executor is None:
                outcome.history.append(
                    {"attempt": attempt, "error": "no harness available "
                     "(all excluded or out of quota)"})
                break
            tried.add(executor)
            plan = self._call(
                executor, f"PLAN briefly, then do it: {task}",
                task_type, role="execute")
            outcome.history.append({"attempt": attempt,
                                    "executor": executor, "ok": plan.ok})
            if not plan.ok:
                continue
            # Cross-vendor review: different vendor is mandatory.
            reviewer = self.router.select(
                "review", exclude_vendors={self.adapters[executor].vendor},
                exclude_harnesses=self.unavailable)
            if reviewer is None:
                outcome.history.append(
                    {"attempt": attempt,
                     "error": "no cross-vendor reviewer available"})
                break
            assert self.adapters[reviewer].vendor != \
                self.adapters[executor].vendor, "write/review separation"
            review = self._call(
                reviewer,
                f"REVIEW the following result for the task '{task}'. "
                f"Reply APPROVE or REJECT with reasons.\n\n{plan.output}",
                "review", role="review")
            approved = review.ok and "APPROVE" in review.output.upper() \
                and "REJECT" not in review.output.upper()
            outcome.history.append({"attempt": attempt,
                                    "reviewer": reviewer,
                                    "approved": approved})
            if approved:
                outcome.ok = True
                outcome.output = plan.output
                outcome.executor = executor
                outcome.reviewer = reviewer
                break
        self.ledger.append({"kind": "task", "task": task[:200],
                            "task_type": task_type, "ok": outcome.ok,
                            "executor": outcome.executor,
                            "reviewer": outcome.reviewer,
                            "attempts": outcome.attempts})
        return outcome
