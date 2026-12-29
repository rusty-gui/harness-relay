"""CLI: python -m harness_relay run "task" | stats | doctor"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .adapters import ALL_SPECS, build_adapters
from .ledger import Ledger
from .relay import Relay
from .router import Router

DEFAULT_STATE_DIR = os.path.expanduser("~/.harness-relay")


def _paths(state_dir: str) -> tuple[str, str]:
    return (os.path.join(state_dir, "router-state.json"),
            os.path.join(state_dir, "ledger.jsonl"))


def cmd_doctor(args) -> int:
    adapters = build_adapters()
    for adapter in adapters.values():
        info = adapter.doctor()
        if info["kind"] == "api":
            mark = "key set (live)" if info["found"] else \
                f"NO KEY: set {info['api_key_env']} (mock fallback)"
            print(f"{info['harness']:<12} vendor={info['vendor']:<10} "
                  f"api {info['base_url']} model={info['model']} "
                  f"{mark} quota={info['quota']}")
        else:
            mark = "found" if info["found"] else "MISSING (mock fallback)"
            print(f"{info['harness']:<12} vendor={info['vendor']:<10} "
                  f"binary={info['binary']:<9} {mark:<22} "
                  f"cmd={info['template']!r} quota={info['quota']}")
    return 0


def cmd_probe(args) -> int:
    """Call every harness once with a trivial prompt; report live/auth/mock."""
    adapters = build_adapters(mock=args.mock)
    for adapter in adapters.values():
        if not args.mock and not adapter.available():
            why = (f"NO-KEY (set {adapter.spec.api_key_env})"
                   if adapter.spec.kind == "api"
                   else "MISSING (not installed)")
            print(f"{adapter.name:<12} {why}")
            continue
        r = adapter.run("Reply with exactly: ok", task_type="quick",
                        timeout_s=args.timeout)
        state = "MOCK" if r.mock else ("LIVE-OK" if r.ok else
                                       (r.error_kind or "FAIL").upper())
        print(f"{adapter.name:<12} {state:<8} {r.latency_s:6.2f}s "
              f"{(r.output or r.error)[:70]!r}")
    return 0


def cmd_run(args) -> int:
    state_path, ledger_path = _paths(args.state_dir)
    adapters = build_adapters(mock=args.mock, seed=args.seed)
    router = Router(ALL_SPECS, state_path=state_path,
                    policy=args.policy, seed=args.seed)
    relay = Relay(adapters, router, Ledger(ledger_path),
                  max_attempts=args.max_attempts,
                  timeout_s=args.timeout)
    outcome = relay.run(args.task, task_type=args.type)
    mode = "mock" if args.mock else "live-or-mock-fallback"
    print(f"[{mode}] task_type={outcome.task_type} ok={outcome.ok} "
          f"executor={outcome.executor or '-'} "
          f"reviewer={outcome.reviewer or '-'} "
          f"attempts={outcome.attempts}")
    for step in outcome.history:
        print(" ", json.dumps(step, ensure_ascii=False))
    if outcome.output:
        print(outcome.output)
    return 0 if outcome.ok else 1


def cmd_stats(args) -> int:
    state_path, ledger_path = _paths(args.state_dir)
    stats = Ledger(ledger_path).stats()
    if not stats:
        print("ledger empty -- run a task first")
    for name, row in stats.items():
        print(f"{name:<12} calls={row['calls']:<4} "
              f"win_rate={row['win_rate']:.2f} "
              f"mean_latency={row['mean_latency_s']:.3f}s "
              f"cost={row['total_cost']:.2f} "
              f"mock_calls={row['mock_calls']}")
    router = Router(ALL_SPECS, state_path=state_path)
    print("\nbandit arms (task_type / harness / n / mean_reward / quota_left):")
    for row in router.table():
        if row["n"]:
            print(f"  {row['task_type']:<9} {row['harness']:<12} "
                  f"n={row['n']:<4} mean_reward={row['mean_reward']:.3f} "
                  f"quota_left={row['quota_remaining']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness-relay", description=
        "Quota-aware router across AI agent harnesses "
        "(Claude Code / Codex / Antigravity / DeepSeek).")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR,
                        help="where router state + ledger live")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one task through the relay")
    run.add_argument("task")
    run.add_argument("--type", default=None,
                     choices=["coding", "review", "research", "writing",
                              "quick"])
    run.add_argument("--mock", action="store_true",
                     help="force mock adapters (no real CLI calls)")
    run.add_argument("--policy", default="ucb",
                     choices=["ucb", "epsilon", "thompson"])
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max-attempts", type=int, default=3)
    run.add_argument("--timeout", type=float, default=600.0,
                     help="per-call timeout seconds")
    run.set_defaults(func=cmd_run)

    stats = sub.add_parser("stats", help="win rates + bandit state")
    stats.set_defaults(func=cmd_stats)

    doctor = sub.add_parser("doctor", help="detect installed harness CLIs")
    doctor.set_defaults(func=cmd_doctor)

    probe = sub.add_parser("probe",
                           help="one trivial live call per harness")
    probe.add_argument("--mock", action="store_true")
    probe.add_argument("--timeout", type=float, default=45.0)
    probe.set_defaults(func=cmd_probe)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
