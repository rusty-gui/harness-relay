# harness-relay

**Quota-aware routing across AI agent harnesses.** One interface over
Claude Code, Codex, Antigravity (`agy`), Gemini CLI, DeepSeek Harness (`dsh`),
plus any OpenAI-compatible API endpoint — and a bandit
algorithm that *learns* which harness is most reliable / cheapest for each
task type, enforces cross-vendor write/review separation, and fails over
automatically when a harness runs out of quota.

> 中文简介：把 Claude Code / Codex / Antigravity / DeepSeek 等 agent
> harness 统一成一个接口的额度感知路由器。按任务类型用 bandit
> 算法学习哪个 harness 最划算、最可靠；写与审强制不同厂商；
> 额度耗尽自动故障转移。Python 标准库实现，零重依赖，mock 模式
> 无需任何 CLI 即可跑通全流程。

## Why

If you pay for several agent subscriptions, each with its own quota window,
the practical questions are: *which harness should get this task? what
happens when it runs out? who reviews the work — ideally not the same
vendor that wrote it?* harness-relay answers with data: every call lands in
a ledger, and routing improves as evidence accumulates.

### How it differs

- **metaswarm / omnigent** orchestrate multiple agents cooperating on one
  task (planner/worker swarms, meta-harness). harness-relay is smaller and
  orthogonal: it *routes* each task to one executor + one cross-vendor
  reviewer, optimising for quota, cost and measured reliability.
- **agentpipe / zeroshot** focus on pipelines and write/review splits.
  harness-relay adds the learning loop (bandit per task type) and quota
  windows with automatic failover on top of the split.

No code is copied from those projects; this is an independent, minimal
implementation.

## Architecture

```
                 ┌─────────────┐
   task ───────► │  classify   │  coding / review / research / writing / quick
                 └──────┬──────┘
                        ▼
                 ┌─────────────┐     quota windows      ┌──────────────┐
                 │ bandit      │ ◄────────────────────► │ router state │
                 │ router      │     (failover)         │ (JSON)       │
                 └──────┬──────┘                        └──────────────┘
              executor  │  reviewer (different vendor, enforced)
                 ┌──────▼──────┐        ┌──────────────┐
                 │  adapters   │───────►│ ledger JSONL │──► stats
                 │ claude/codex│        └──────────────┘
                 │ agy/deepseek│
                 └─────────────┘
        plan ─► execute ─► cross-vendor review ─► gate (retry: switch harness)
```

- `adapters.py` — one adapter per harness: CLI detection, non-interactive
  command template (overridable via `HARNESS_RELAY_<NAME>_CMD`), timeout,
  output normalisation. Missing CLI ⇒ deterministic mock, always labelled.
- `router.py` — task classifier + UCB / epsilon-greedy bandit per task
  type; reward = success − latency penalty − cost penalty; per-harness
  quota windows with reset times; state persisted to JSON.
- `relay.py` — plan → execute → cross-vendor review → gate; rejection or
  failure retries on a different harness.
- `ledger.py` — append-only JSONL of every routing decision and outcome;
  `stats` aggregates win rate / latency / cost per harness.

## Quick start

```bash
python -m harness_relay doctor                 # which CLIs are installed?
python -m harness_relay run --mock "fix the parser bug"   # no CLI needed
python -m harness_relay run "调研三种向量数据库并对比"      # live, mock fallback
python -m harness_relay stats                  # win rates + bandit state
python -m unittest discover -s tests -v
```

State lives in `~/.harness-relay/` (`--state-dir` to override): router
state JSON + ledger JSONL. Delete it to reset learning.

## The algorithm

For each task type, every harness is a bandit arm. After each call:

```
reward = -1                                  if failed
       = 1 - 0.3*min(latency,600)/600
             - 0.2*min(cost,2)/2             if succeeded
```

Selection is UCB by default (`mean + sqrt(2 ln N / n)`, untried arms
first), or epsilon-greedy with `--policy epsilon`. Quota is a hard filter
before scoring: an exhausted harness is skipped until its window resets,
and the reviewer pool additionally excludes the executor's vendor. Because
state persists, routing measurably shifts toward whichever harness actually
performs — check with `stats` after a few dozen tasks.

## API harnesses (OpenAI-compatible)

CLI login is not the only way in. Two presets ship as templates —
bring your own key via environment variable (see `.env.example`);
keys are read from the environment at call time and never written to
code, ledger or state:

| preset | base URL | model | key env |
|---|---|---|---|
| `scnet-glm` | `https://api.scnet.cn/api/llm/v1` | `GLM-5.3-Flash` | `SCNET_API_KEY` or Secure Vault `custom.scnet` |
| `scnet-deepseek` | `https://api.scnet.cn/api/llm/v1` | `DeepSeek-V4.1-Flash` | `SCNET_API_KEY` or Secure Vault `custom.scnet` |
| `amd-deepseek` | `https://developer.amd.com.cn/radeon/api/v1` | `deepseek-chat` (placeholder — confirm in your console) | `AMD_API_KEY` |

```bash
export SCNET_API_KEY=...        # your key, from your own console
python -m harness_relay probe   # LIVE-OK / AUTH / NO-KEY per harness
python -m harness_relay run "fix the parser bug"
```

Model and base URL are overridable (`SCNET_GLM_MODEL`,
`AMD_DEEPSEEK_BASE_URL`, …). HTTP 401/403 ⇒ `auth`, 429 ⇒ `quota`;
both exclude the harness for the session without poisoning the bandit.
No key ⇒ labelled mock fallback, exactly like a missing CLI.

## Status / honesty box

v0.4. Pipeline, router (UCB tuned by simulation / Thompson / epsilon),
quota failover and ledger implemented; 15 unit tests pass. Published at
https://github.com/rusty-gui/harness-relay. Live templates
were integration-probed against real CLIs on 2026-12-29 (claude 2.1.358,
codex-cli 0.164, agy 1.6.5, gemini 0.74.1, dsh 0.4.0-rc.2): every harness
was correctly detected and invoked non-interactively, and every one
failed with an **auth** error because none was logged in on that machine
— the relay classified them, excluded them for the session, and did not
poison the bandit. **First live harness verified 2026-12-30**: `scnet-glm`
(GLM-5.3-Flash via SCNet, key held in Muse Secure Vault and applied as a
surrogate, never in env/files) ran 24 real tasks across
coding/review/research/writing/quick: 20/24 ok, mean latency 9.8s,
win_rate 0.83, bandit arms recorded per task type (quick mean_reward
0.988 n=5, research 0.984 n=5, coding 0.656 n=6, review 0.488 n=4,
writing -0.007 n=4). The 4 failures were empty completions: reasoning
tokens exhausted a 512 max_tokens cap, since raised to 2048. SCNet nginx
intermittently 403s (WAF); a curl User-Agent plus bounded backoff retries
made calls reliable. `scnet-deepseek` on the same key returns HTTP 402
(insufficient balance: the token package covers GLM), classified `quota`.
Live progress: 1/2 harnesses. Findings baked in: stdin must be closed
(codex hangs otherwise), codex needs `--sandbox read-only
--skip-git-repo-check`, agy waits ~60s for auth (adapter timeout guards),
deepseek's official harness binary is `dsh --profile headless`.

## Roadmap

- [x] Integration-probe live templates per CLI (auth-blocked; see Status)
- [x] OpenAI-compatible API adapter (env key, auth/quota classification)
- [x] Successful live completions on 1 harness (scnet-glm, 24 tasks)
- [ ] Successful live completions on ≥2 harnesses; parse token usage
- [ ] Contextual bandit (task length / language features)
- [ ] Parallel fan-out mode (race two harnesses, keep first approved)
- [ ] MCP server front-end so any harness can call the relay
- [ ] Quota auto-discovery from harness status commands

## License

MIT
