"""CPU regression checks. Run python -B -I test/test_pd_opportunistic.py."""
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def cpu_suite():
    # Do not import platform bindings or replace packages in the test runner.
    root = Path(__file__).resolve().parents[1] / "python"
    for package in ("infinilm", "infinilm.llm", "infinilm.timing"):
        mod = ModuleType(package)
        mod.__path__ = [str(root.joinpath(*package.split(".")))]
        sys.modules[package] = mod

    from infinilm.llm.relay import (
        PrefillAdmission, get_pd_relay_config, is_terminal_handoff, relay_cap_tokens,
    )
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams
    from infinilm.llm.scheduler import Scheduler

    class RelayTests(unittest.TestCase):
        def setUp(self):
            env = patch.dict(os.environ, {
                "INFINILM_PD_RELAY_ENABLE": "1",
                "INFINILM_PD_RELAY_MAX_TOKENS": "128",
            })
            env.start()
            self.addCleanup(env.stop)
            self.published = []
            self.make_scheduler()

        def make_scheduler(self):
            connector = SimpleNamespace(
                get_num_new_matched_tokens=lambda *args: (0, False),
                update_state_after_alloc=lambda *args: None,
                build_connector_meta=lambda: None,
                publish_prompt_blocks=lambda r, ids: self.published.append(ids),
                request_finished=lambda r, *_: (
                    bool(r.kv_transfer_params.get("relay_kv_published")), None
                ),
            )
            self.s = Scheduler(
                max_batch_size=8, num_blocks=32, block_size=256,
                max_num_batched_tokens=4096, enable_prefix_caching=False,
                connector=connector,
            )

        def submit(self, rid, relay):
            r = InferenceRequest(
                rid, prompt_token_ids=[10] * 256,
                sampling_params=SamplingParams(max_tokens=128 if relay else 1),
            )
            r.kv_transfer_params = dict(
                do_remote_decode=True, pd_relay=relay, transfer_id="xfer-" + rid
            )
            self.s.add_request(r)
            return r

        def finish_step(self, req):
            req.append_generated_token_id(7)
            self.s.complete_requests([req])

        def start(self):
            a = self.submit("a", True)
            self.assertEqual(self.s.schedule().scheduled_requests, [a])
            self.s.maybe_publish_relay_prompt_kv(a)
            self.finish_step(a)
            return a

        def wrote(self):
            self.s.update_from_output(SimpleNamespace(
                kv_connector_output=SimpleNamespace(finished_sending=["a"])
            ))

        def test_rank_admission(self):
            p, other = PrefillAdmission(), PrefillAdmission()
            self.assertTrue(p.reserve("a", True))
            self.assertTrue(other.reserve("x", True))
            self.assertFalse(p.reserve("b", True))
            p.release("a")
            p.release("a")
            self.assertFalse(p.reserve("c", True))
            p.release("c")
            p.release("b")
            self.assertFalse(p.reserve("d", False))
            p.release("d")
            self.assertTrue(p.reserve("e", True))

        def test_idle_steps_then_yield(self):
            a = self.start()
            _ = a.output_queue
            for _ in range(3):
                out = self.s.schedule()
                self.assertFalse(out.is_prefill)
                self.assertEqual(out.scheduled_requests, [a])
                self.finish_step(a)
            b = self.submit("b", False)
            self.assertEqual(self.s.schedule().num_requests, 0)
            self.assertEqual(a.relay_stop_reason, "yield_prefill")
            self.assertEqual(a.generated_token_ids, [7] * 4)
            self.assertFalse(is_terminal_handoff(a.relay_stop_reason, 4, 320))
            self.assertEqual(len(self.published), 1)
            self.assertIn("a", self.s.pending_free_blocks)
            pending = self.s.drain_relay_seal_pending()
            self.assertEqual(len(pending), 1)
            self.assertTrue(pending[0][1].finished)
            self.assertEqual(self.s.drain_relay_seal_pending(), [])
            self.assertEqual(self.s.schedule().scheduled_requests, [b])
            self.wrote()
            self.assertNotIn("a", self.s.pending_free_blocks)

        def test_write_wins_over_pressure(self):
            a = self.start()
            self.wrote()
            self.submit("b", False)
            self.assertEqual(self.s.schedule().num_requests, 0)
            self.assertEqual(a.relay_stop_reason, "write_done")
            self.assertNotIn("a", self.s.pending_free_blocks)

        def test_mixed_arrival_no_mixed_sampling(self):
            a = self.submit("a", True)
            b = self.submit("b", False)
            self.assertEqual(self.s.schedule().scheduled_requests, [a])
            self.s.maybe_publish_relay_prompt_kv(a)
            self.finish_step(a)
            self.assertEqual(self.s.schedule().num_requests, 0)
            self.assertEqual(a.get_num_generated_tokens(), 1)
            self.assertEqual(self.s.schedule().scheduled_requests, [b])

        def test_config(self):
            self.assertEqual(relay_cap_tokens(320, get_pd_relay_config()), 128)
            self.assertEqual(relay_cap_tokens(7, get_pd_relay_config()), 7)
            os.environ["INFINILM_PD_RELAY_ENABLE"] = "0"
            self.assertFalse(get_pd_relay_config().enable)
            os.environ["INFINILM_PD_RELAY_ENABLE"] = "1"
            self.assertTrue(get_pd_relay_config().enable)

    return unittest.defaultTestLoader.loadTestsFromTestCase(RelayTests)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(cpu_suite())
    sys.exit(not result.wasSuccessful())
