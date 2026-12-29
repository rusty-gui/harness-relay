import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from harness_relay.adapters import DEFAULT_SPECS, HarnessSpec, build_adapters
from harness_relay.ledger import Ledger
from harness_relay.relay import Relay
from harness_relay.router import Router, classify, reward


def make_relay(tmp, seed=1, specs=None):
    specs = specs or DEFAULT_SPECS
    adapters = build_adapters(mock=True, seed=seed, specs=specs)
    router = Router(specs, state_path=os.path.join(tmp, "state.json"),
                    seed=seed)
    ledger = Ledger(os.path.join(tmp, "ledger.jsonl"))
    return Relay(adapters, router, ledger), router, ledger


class TestClassify(unittest.TestCase):
    def test_types(self):
        self.assertEqual(classify("fix the bug in this function"), "coding")
        self.assertEqual(classify("审查这段代码"), "review")
        self.assertEqual(classify("调研文献并对比"), "research")
        self.assertEqual(classify("write an essay"), "writing")
        self.assertEqual(classify("hello there"), "quick")


class TestBanditLearning(unittest.TestCase):
    def test_learns_better_arm(self):
        router = Router(DEFAULT_SPECS, seed=0)
        # codex always succeeds fast/cheap, claude always fails.
        for _ in range(30):
            router.record("coding", "codex", True, 1.0, 0.9)
            router.record("coding", "claude", False, 1.0, 1.0)
            router.record("coding", "antigravity", True, 300.0, 0.7)
            router.record("coding", "deepseek", True, 300.0, 0.25)
            router.record("coding", "gemini", True, 300.0, 0.7)
        picks = [router.select("coding") for _ in range(20)]
        self.assertGreater(picks.count("codex"), 15)

    def test_reward_ordering(self):
        self.assertGreater(reward(True, 1, 0.25), reward(True, 500, 2.0))
        self.assertGreater(reward(True, 500, 2.0), reward(False, 1, 0.25))

    def test_state_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.json")
            Router(DEFAULT_SPECS, state_path=path).record(
                "quick", "deepseek", True, 1.0, 0.25)
            again = Router(DEFAULT_SPECS, state_path=path)
            row = [r for r in again.table()
                   if r["harness"] == "deepseek" and r["n"]][0]
            self.assertEqual(row["n"], 1)


class TestQuotaFailover(unittest.TestCase):
    def test_exhausted_quota_fails_over_and_resets(self):
        now = [1000.0]
        specs = dict(DEFAULT_SPECS)
        specs["claude"] = HarnessSpec(
            "claude", "anthropic", "claude", "claude -p {prompt}",
            quota=1, quota_window_s=100.0)
        router = Router(specs, clock=lambda: now[0])
        for _ in range(50):  # make claude the favourite
            router.record("coding", "claude", True, 0.1, 0.1)
            for other in ("codex", "antigravity", "deepseek", "gemini"):
                router.record("coding", other, False, 0.1, 0.1)
        self.assertEqual(router.select("coding"), "claude")
        router.consume_quota("claude")
        self.assertEqual(router.quota_remaining("claude"), 0)
        self.assertNotEqual(router.select("coding"), "claude")
        self.assertEqual(router.quota_reset_at("claude"), 1100.0)
        now[0] = 1101.0  # window rolls over
        self.assertEqual(router.quota_remaining("claude"), 1)
        self.assertEqual(router.select("coding"), "claude")


class TestRelayPipeline(unittest.TestCase):
    def test_mock_full_flow_write_review_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            relay, router, ledger = make_relay(tmp, seed=3)
            outcome = None
            for i in range(10):  # mock may reject; at least one passes
                outcome = relay.run(f"fix bug number {i} in the parser")
                if outcome.ok:
                    break
            self.assertTrue(outcome.ok)
            self.assertNotEqual(
                DEFAULT_SPECS[outcome.executor].vendor,
                DEFAULT_SPECS[outcome.reviewer].vendor)
            stats = ledger.stats()
            self.assertTrue(stats)
            self.assertTrue(all(r["mock_calls"] == r["calls"]
                                for r in stats.values()))

    def test_retry_switches_harness_on_failure(self):
        # Executor that always fails in mock, others succeed.
        specs = dict(DEFAULT_SPECS)
        specs["claude"] = HarnessSpec(
            "claude", "anthropic", "claude", "claude -p {prompt}",
            mock_skill={"default": 0.0, "coding": 0.0, "review": 0.0})
        with tempfile.TemporaryDirectory() as tmp:
            relay, router, _ = make_relay(tmp, seed=5, specs=specs)
            for _ in range(50):  # router loves claude for coding
                router.record("coding", "claude", True, 0.1, 0.1)
                for other in ("codex", "antigravity", "deepseek", "gemini"):
                    router.record("coding", other, False, 0.1, 0.1)
            outcome = relay.run("implement the parser fix")
            executors = [h["executor"] for h in outcome.history
                         if "executor" in h]
            self.assertEqual(executors[0], "claude")
            self.assertGreater(len(set(executors)), 1)  # switched


if __name__ == "__main__":
    unittest.main()


class TestAuthAndThompson(unittest.TestCase):
    def test_auth_error_classification(self):
        from harness_relay.adapters import classify_error
        self.assertEqual(classify_error("Not logged in · Please run /login"), "auth")
        self.assertEqual(classify_error("401 Unauthorized"), "auth")
        self.assertEqual(classify_error("Authentication required"), "auth")
        self.assertEqual(classify_error("segfault"), "exit")

    def test_thompson_learns(self):
        router = Router(DEFAULT_SPECS, policy="thompson", seed=0)
        for _ in range(40):
            router.record("coding", "codex", True, 1.0, 0.9)
            for other in ("claude", "antigravity", "deepseek", "gemini"):
                router.record("coding", other, False, 1.0, 1.0)
        picks = [router.select("coding") for _ in range(30)]
        self.assertGreater(picks.count("codex"), 20)

    def test_live_templates(self):
        self.assertIn("--sandbox read-only", DEFAULT_SPECS["codex"].template)
        self.assertEqual(DEFAULT_SPECS["deepseek"].binary, "dsh")
        self.assertIn("gemini", DEFAULT_SPECS)


class TestOpenAICompatAdapter(unittest.TestCase):
    """API harnesses via injected transport; no network, no real keys."""

    def _adapter(self, transport, key="test-key-123"):
        from harness_relay.adapters import API_SPECS, Adapter
        os.environ["SCNET_API_KEY"] = key
        self.addCleanup(os.environ.pop, "SCNET_API_KEY", None)
        return Adapter(API_SPECS["scnet-glm"], transport=transport)

    def test_live_ok_and_key_only_in_header(self):
        seen = {}
        def transport(url, headers, payload, timeout):
            seen.update(url=url, headers=headers, payload=payload)
            return 200, {"choices": [{"message": {"content": "ok"}}]}
        r = self._adapter(transport).run("Reply with exactly: ok")
        self.assertTrue(r.ok)
        self.assertFalse(r.mock)
        self.assertEqual(r.output, "ok")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["payload"]["model"], "GLM-5.3-Flash")
        self.assertEqual(seen["headers"]["Authorization"],
                         "Bearer " + "test-key-123")
        self.assertNotIn("test-key-123", r.output + r.error)

    def test_auth_and_quota_classification(self):
        for status, kind in ((401, "auth"), (403, "auth"), (429, "quota")):
            r = self._adapter(lambda *a, s=status: (s, {"error": "x"})).run("hi")
            self.assertFalse(r.ok)
            self.assertEqual(r.error_kind, kind)
            self.assertNotIn("test-key-123", r.error)

    def test_no_key_falls_back_to_labelled_mock(self):
        from dataclasses import replace
        from harness_relay.adapters import API_SPECS, Adapter
        os.environ.pop("SCNET_API_KEY", None)
        # No env key AND no Secure Vault credential => labelled mock.
        spec = replace(API_SPECS["scnet-glm"], credential="")
        adapter = Adapter(spec)
        self.assertFalse(adapter.available())
        self.assertFalse(adapter.doctor()["api_key_set"])
        r = adapter.run("hello")
        self.assertTrue(r.mock)

    def test_key_redacted_from_server_error(self):
        def transport(url, headers, payload, timeout):
            return 500, {"error": "bad key test-key-123 echoed"}
        r = self._adapter(transport).run("hi")
        self.assertEqual(r.error_kind, "exit")
        self.assertNotIn("test-key-123", r.error)

    def test_presets_and_vendor_separation(self):
        from harness_relay.adapters import ALL_SPECS, API_SPECS
        self.assertEqual(API_SPECS["scnet-glm"].api_key_env, "SCNET_API_KEY")
        self.assertEqual(API_SPECS["amd-deepseek"].api_key_env, "AMD_API_KEY")
        self.assertIn("scnet-glm", ALL_SPECS)
        # AMD DeepSeek shares vendor with the dsh CLI: never reviews itself.
        self.assertEqual(ALL_SPECS["amd-deepseek"].vendor,
                         ALL_SPECS["deepseek"].vendor)
        self.assertNotEqual(ALL_SPECS["scnet-glm"].vendor,
                            ALL_SPECS["amd-deepseek"].vendor)
