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
import json
import os
import urllib.error
import urllib.request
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
    kind: str = "cli"  # cli | api (OpenAI-compatible HTTP)
    base_url: str = ""       # api only, e.g. https://api.example.com/v1
    model: str = ""          # api only; overridable via <NAME>_MODEL env
    api_key_env: str = ""    # api only; NAME of env var holding the key.
                             # The key value itself is never stored/logged.
    credential: str = ""     # api only; Muse Secure Vault connection name
                             # (e.g. "custom.scnet"). When set, auth goes
                             # through a dynamic_credentials surrogate and
                             # no key ever touches env/files/logs.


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


# OpenAI-compatible API harnesses. Templates only: base URL + model name.
# Bring your own key via the named environment variable -- keys are read
# from the environment at call time and never written to code, ledger or
# state. Without a key these fall back to labelled mock, like missing CLIs.
API_SPECS: dict[str, HarnessSpec] = {
    "scnet-glm": HarnessSpec(
        name="scnet-glm", vendor="zhipu", binary="", template="",
        kind="api", base_url="https://api.scnet.cn/api/llm/v1",
        model="GLM-5.3-Flash", api_key_env="SCNET_API_KEY",
        credential="custom.scnet",
        cost=0.1, quota=1000,
        mock_skill={"coding": 0.85, "review": 0.84, "research": 0.86,
                    "writing": 0.88, "quick": 0.93, "default": 0.86}),
    "scnet-deepseek": HarnessSpec(
        name="scnet-deepseek", vendor="deepseek", binary="", template="",
        kind="api", base_url="https://api.scnet.cn/api/llm/v1",
        model="DeepSeek-V4.1-Flash", api_key_env="SCNET_API_KEY",
        credential="custom.scnet",
        cost=0.1, quota=1000,
        mock_skill={"coding": 0.86, "review": 0.82, "research": 0.84,
                    "writing": 0.85, "quick": 0.94, "default": 0.85}),
    "amd-deepseek": HarnessSpec(
        name="amd-deepseek", vendor="deepseek", binary="", template="",
        kind="api", base_url="https://developer.amd.com.cn/radeon/api/v1",
        # Placeholder model id: confirm the exact name in your AMD Token
        # Factory console, or override with AMD_DEEPSEEK_MODEL.
        model="deepseek-chat", api_key_env="AMD_API_KEY",
        cost=0.1, quota=1000,
        mock_skill={"coding": 0.86, "review": 0.82, "research": 0.84,
                    "writing": 0.85, "quick": 0.94, "default": 0.85}),
}

ALL_SPECS: dict[str, HarnessSpec] = {**DEFAULT_SPECS, **API_SPECS}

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
    error_kind: str = ""  # auth | quota | timeout | exit | empty | mock | ""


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
    def __init__(self, spec: HarnessSpec, mock: bool = False, seed: int = 0,
                 transport=None):
        self.spec = spec
        self.force_mock = mock
        self.seed = seed
        self._calls = 0
        # Injectable HTTP transport for tests:
        #   transport(url, headers, payload_dict, timeout_s)
        #     -> (status:int, body:dict|str)
        self.transport = transport

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def vendor(self) -> str:
        return self.spec.vendor

    def template(self) -> str:
        env = "HARNESS_RELAY_" + self.spec.name.upper().replace("-", "_") + "_CMD"
        return os.environ.get(env, self.spec.template)

    # -- api helpers -----------------------------------------------------
    def api_key(self) -> str:
        return os.environ.get(self.spec.api_key_env, "") if self.spec.api_key_env else ""

    def model(self) -> str:
        env = self.spec.name.upper().replace("-", "_") + "_MODEL"
        return os.environ.get(env, self.spec.model)

    def base_url(self) -> str:
        env = self.spec.name.upper().replace("-", "_") + "_BASE_URL"
        return os.environ.get(env, self.spec.base_url).rstrip("/")

    def available(self) -> bool:
        if self.spec.kind == "api":
            if self.api_key():
                return True
            if self.spec.credential:
                try:
                    self._surrogate_entry()
                    return True
                except Exception:
                    return False
            return False
        return shutil.which(self.spec.binary) is not None

    def _surrogate_entry(self):
        """Fetch the hsurr: surrogate entry for the Secure Vault credential.

        Only the surrogate (never the real key) enters this process.
        """
        import sys
        path = "/opt/muse/skills/custom-connector-setup/bin"
        if path not in sys.path:
            sys.path.insert(0, path)
        from dynamic_credentials import dynamic_credential_entry
        return dynamic_credential_entry(self.spec.credential)

    def doctor(self) -> dict:
        info = {"harness": self.name, "vendor": self.vendor,
                "kind": self.spec.kind,
                "binary": self.spec.binary, "found": self.available(),
                "path": shutil.which(self.spec.binary) if self.spec.binary else None,
                "template": self.template(), "cost": self.spec.cost,
                "quota": self.spec.quota}
        if self.spec.kind == "api":
            # Only whether a key is set -- never the value.
            info.update(base_url=self.base_url(), model=self.model(),
                        api_key_env=self.spec.api_key_env,
                        api_key_set=bool(self.api_key()))
        return info

    def run(self, prompt: str, task_type: str = "quick",
            timeout_s: float = 600.0) -> Result:
        self._calls += 1
        if self.force_mock or not self.available():
            return self._run_mock(prompt, task_type)
        if self.spec.kind == "api":
            return self._run_api(prompt, timeout_s)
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


    def _http_transport(self, url, headers, payload, timeout_s):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def _surrogate_transport(self, url, headers, payload, timeout_s):
        """POST with a Secure Vault surrogate instead of a raw key.

        SCNet's nginx intermittently 403s (WAF); a curl User-Agent plus
        bounded backoff retries made live calls reliable in testing.
        """
        import sys
        import urllib.parse
        path = "/opt/muse/skills/custom-connector-setup/bin"
        if path not in sys.path:
            sys.path.insert(0, path)
        from dynamic_credentials import add_surrogate_to_request

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args):
                raise RuntimeError("redirect refused, verify the endpoint")

        host = urllib.parse.urlparse(url).hostname or ""
        last = (0, "")
        for attempt in range(4):
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers={**headers, "Content-Type": "application/json",
                         "Accept": "application/json",
                         "User-Agent": "curl/8.5.0"},
                method="POST")
            add_surrogate_to_request(req, self.spec.credential,
                                     allowed_hosts=[host])
            try:
                with urllib.request.build_opener(NoRedirect()).open(
                        req, timeout=timeout_s) as resp:
                    return resp.status, resp.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                last = (exc.code, exc.read().decode("utf-8", "replace"))
                if exc.code != 403 or attempt == 3:
                    return last
                time.sleep(5 * (attempt + 1))
        return last

    def _run_api(self, prompt: str, timeout_s: float) -> Result:
        """OpenAI-compatible POST {base_url}/chat/completions."""
        key = self.api_key()
        url = self.base_url() + "/chat/completions"
        payload = {"model": self.model(),
                   "messages": [{"role": "user", "content": prompt}],
                   # Reasoning models spend tokens thinking first; too
                   # small a cap yields empty completions (observed live).
                   "max_tokens": 2048}
        if self.transport is not None:
            transport = self.transport
        elif not key and self.spec.credential:
            transport = self._surrogate_transport
        else:
            transport = self._http_transport
        start = time.monotonic()
        try:
            status, body = transport(
                url, {"Authorization": f"Bearer {key}"} if key else {},
                payload, timeout_s)
        except Exception as exc:  # DNS / TLS / timeout / connection reset
            kind = "timeout" if "timed out" in str(exc).lower() else "exit"
            return Result(self.name, self.vendor, False, "",
                          time.monotonic() - start, self.spec.cost,
                          mock=False, error=self._redact(str(exc), key),
                          error_kind=kind)
        latency = time.monotonic() - start
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                body = {"raw": body}
        if status in (401, 403):
            return Result(self.name, self.vendor, False, "", latency,
                          self.spec.cost, mock=False,
                          error=f"HTTP {status}: authentication failed "
                                f"(check {self.spec.api_key_env})",
                          error_kind="auth")
        if status in (402, 429):
            return Result(self.name, self.vendor, False, "", latency,
                          self.spec.cost, mock=False,
                          error=f"HTTP {status}: quota / balance / rate limit",
                          error_kind="quota")
        if status != 200:
            detail = self._redact(json.dumps(body)[:300], key)
            return Result(self.name, self.vendor, False, "", latency,
                          self.spec.cost, mock=False,
                          error=f"HTTP {status}: {detail}",
                          error_kind="exit")
        try:
            output = body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            return Result(self.name, self.vendor, False, "", latency,
                          self.spec.cost, mock=False,
                          error="unexpected response shape (no choices)",
                          error_kind="empty")
        return Result(self.name, self.vendor, bool(output), output, latency,
                      self.spec.cost, mock=False,
                      error="" if output else "empty completion",
                      error_kind="" if output else "empty")

    @staticmethod
    def _redact(text: str, key: str) -> str:
        return text.replace(key, "***") if key else text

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
                   specs: dict[str, HarnessSpec] | None = None,
                   transport=None) -> dict[str, Adapter]:
    specs = specs or ALL_SPECS
    return {name: Adapter(spec, mock=mock, seed=seed, transport=transport)
            for name, spec in specs.items()}
