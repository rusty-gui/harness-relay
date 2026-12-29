# harness-relay

**Quota-aware routing across AI agent harnesses.** One interface over
Claude Code, Codex, Antigravity (`agy`), Gemini CLI, DeepSeek Harness (`dsh`) — and a bandit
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

## Status / honesty box

v0.2. Pipeline, router (UCB tuned by simulation / Thompson / epsilon),
quota failover and ledger implemented; 10 unit tests pass. Live templates
were integration-probed against real CLIs on 2026-12-29 (claude 2.1.358,
codex-cli 0.164, agy 1.6.5, gemini 0.74.1, dsh 0.4.0-rc.2): every harness
was correctly detected and invoked non-interactively, and every one
failed with an **auth** error because none was logged in on that machine
— the relay classified them, excluded them for the session, and did not
poison the bandit. A successful live completion still requires logging
into at least two harnesses. Findings baked in: stdin must be closed
(codex hangs otherwise), codex needs `--sandbox read-only
--skip-git-repo-check`, agy waits ~60s for auth (adapter timeout guards),
deepseek's official harness binary is `dsh --profile headless`.

## Roadmap

- [x] Integration-probe live templates per CLI (auth-blocked; see Status)
- [ ] Successful live completions on ≥2 harnesses; parse token usage
- [ ] Contextual bandit (task length / language features)
- [ ] Parallel fan-out mode (race two harnesses, keep first approved)
- [ ] MCP server front-end so any harness can call the relay
- [ ] Quota auto-discovery from harness status commands

## License

MIT
