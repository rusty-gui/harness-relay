"""Adapters: one per agent harness (Claude Code / Codex / Antigravity / DeepSeek).

Each adapter knows how to detect its CLI, build a non-interactive command,
run it with a timeout, and normalise the result. When the CLI is absent (or
``mock=True``) a deterministic mock stands in so the full pipeline runs
anywhere. Mock results are always labelled ``mock=True`` -- never presented
as real harness output.

Command templates can be overridden per harness, e.g.
``HARNESS_RELAY_CLAUDE_CMD="claude -p {prompt}"``.
"""
from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field


@dataclass
class HarnessSpec:
    name: str          # short id, e.g. "claude"
    vendor: str        # vendor family, used for write/review separation
    binary: str        # executable to look up on PATH
    template: str      # non-interactive command template, {prompt} placeholder
    cost: float = 1.0  # relative cost estimate per call (arbitrary units)
    quota: int = 100   # calls allowed per quota window
    quota_window_s: float = 5 * 3600.0  # window length in seconds
    # Mock behaviour: success probability per task type (fallback "default").
    mock_skill: dict = field(default_factory=dict)


DEFAULT_SPECS: dict[str, HarnessSpec] = {
    "claude": HarnessSpec(
        name="claude", vendor="anthropic", binary="claude",
        template="claude -p {prompt}", cost=1.0, quota=100,
        mock_skill={"coding": 0.92, "review": 0.94, "research": 0.90,
                    "writing": 0.93, "quick": 0.88, "default": 0.90}),
    "codex": HarnessSpec(
        name="codex", vendor="openai", binary="codex",
        template="codex exec --sandbox read-only --skip-git-repo-check {prompt}", cost=0.9, quota=100,
        mock_skill={"coding": 0.93, "review": 0.88, "research": 0.85,
                    "writing": 0.86, "quick": 0.92, "default": 0.89}),
    "antigravity": HarnessSpec(
        name="antigravity", vendor="google", binary="agy",
        template="agy -p {prompt}", cost=0.7, quota=60,
        mock_skill={"coding": 0.86, "review": 0.84, "research": 0.91,
                    "writing": 0.85, "quick": 0.90, "default": 0.86}),
    "gemini": HarnessSpec(
        name="gemini", vendor="google", binary="gemini",
        template="gemini --approval-mode plan -p {prompt}", cost=0.7,
        quota=60,
        mock_skill={"coding": 0.85, "review": 0.83, "research": 0.90,
                    "writing": 0.84, "quick": 0.89, "default": 0.85}),
    "deepseek": HarnessSpec(
        name="deepseek", vendor="deepseek", binary="dsh",
        template="dsh --profile headless {prompt}", cost=0.25, quota=400,
        mock_skill={"coding": 0.84, "review": 0.80, "research": 0.82,
                    "writing": 0.83, "quick": 0.95, "default": 0.84}),
}


@dataclass
class Result:
    harness: str
    vendor: str
    ok: bool
    output: str
    latency_s: float
    cost: float
    mock: bool
    error: str = ""
    error_kind: str = ""  # auth | timeout | exit | empty | mock | ""


_AUTH_PATTERNS = (
    "not logged in", "please run /login", "401 unauthorized",
    "authentication required", "authentication failed",
    "please set an auth", "api key", "missing bearer",
    "login required", "sign in",
)


def classify_error(text: str) -> str:
    low = text.lower()
    if any(p in low for p in _AUTH_PATTERNS):
        return "auth"
    return "exit"


class Adapter:
    def __init__(self, spec: HarnessSpec, mock: bool = False, seed: int = 0):
        self.spec = spec
        self.force_mock = mock
        self.seed = seed
        self._calls = 0

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def vendor(self) -> str:
        return self.spec.vendor

    def template(self) -> str:
        env = f"HARNESS_RELAY_{self.spec.name.upper()}_CMD"
        return os.environ.get(env, self.spec.template)

    def available(self) -> bool:
        return shutil.which(self.spec.binary) is not None

    def doctor(self) -> dict:
        return {"harness": self.name, "vendor": self.vendor,
                "binary": self.spec.binary, "found": self.available(),
                "path": shutil.which(self.spec.binary),
                "template": self.template(), "cost": self.spec.cost,
                "quota": self.spec.quota}

    def run(self, prompt: str, task_type: str = "quick",
            timeout_s: float = 600.0) -> Result:
        self._calls += 1
        if self.force_mock or not self.available():
            return self._run_mock(prompt, task_type)
        cmd = [part.replace("{prompt}", prompt)
               for part in shlex.split(self.template())]
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL,
                                  timeout=timeout_s)
            latency = time.monotonic() - start
            ok = proc.returncode == 0 and bool(proc.stdout.strip())
            err = "" if ok else (proc.stderr.strip()[-500:]
                                 or proc.stdout.strip()[-500:]
                                 or f"exit {proc.returncode}")
            return Result(self.name, self.vendor, ok,
                          proc.stdout.strip(), latency, self.spec.cost,
                          mock=False, error=err,
                          error_kind="" if ok else classify_error(err))
        except subprocess.TimeoutExpired:
            return Result(self.name, self.vendor, False, "",
                          time.monotonic() - start, self.spec.cost,
                          mock=False, error=f"timeout after {timeout_s}s",
                          error_kind="timeout")
        except OSError as exc:  # binary vanished between check and exec
            return Result(self.name, self.vendor, False, "",
                          time.monotonic() - start, self.spec.cost,
                          mock=False, error=str(exc), error_kind="exit")

    def _run_mock(self, prompt: str, task_type: str) -> Result:
        """Deterministic pseudo-random mock: same (seed, harness, prompt,
        call#) always gives the same outcome, so tests and demos repeat."""
        skill = self.spec.mock_skill.get(
            task_type, self.spec.mock_skill.get("default", 0.85))
        digest = hashlib.sha256(
            f"{self.seed}:{self.name}:{self._calls}:{prompt}".encode()
        ).hexdigest()
        roll = int(digest[:8], 16) / 0xFFFFFFFF
        latency = 0.05 + (int(digest[8:12], 16) / 0xFFFF) * 0.45
        ok = roll < skill
        if "REVIEW" in prompt[:40].upper():
            verdict = "APPROVE" if ok else "REJECT: needs another pass"
            output = f"[mock:{self.name}] {verdict}"
        elif ok:
            output = (f"[mock:{self.name}] completed {task_type} task: "
                      f"{prompt[:80]}")
        else:
            output = ""
        return Result(self.name, self.vendor, ok, output, latency,
                      self.spec.cost, mock=True,
                      error="" if ok else "mock failure (simulated)",
                      error_kind="" if ok else "mock")


def build_adapters(mock: bool = False, seed: int = 0,
                   specs: dict[str, HarnessSpec] | None = None
                   ) -> dict[str, Adapter]:
    specs = specs or DEFAULT_SPECS
    return {name: Adapter(spec, mock=mock, seed=seed)
            for name, spec in specs.items()}
