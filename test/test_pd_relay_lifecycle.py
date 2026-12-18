"""CPU regressions for relay resource ownership and stream boundaries."""

import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import asyncio
import json
import subprocess
import unittest
from contextlib import asynccontextmanager


def test_relay_lifecycle():
    # Keep mock packages out of the pytest process.
    subprocess.run(
        [sys.executable, "-B", "-I", str(Path(__file__).resolve())], check=True
    )


def suite():
    root = Path(__file__).resolve().parents[1] / "python"
    for pkg in ("infinilm", "infinilm.llm", "infinilm.timing", "infinilm.server"):
        module = ModuleType(pkg)
        module.__path__ = [str(root.joinpath(*pkg.split(".")))]
        sys.modules[pkg] = module

    from infinilm.llm.scheduler import Scheduler
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams
    from infinilm.llm.relay import register_handoff, is_terminal_handoff

    os.environ.update(INFINILM_PD_RELAY_ENABLE="1", INFINILM_PD_RELAY_MAX_TOKENS="256")

    def scheduler():
        def allocated(req, *_):
            req.kv_transfer_params["do_remote_prefill"] = False

        return Scheduler(
            max_batch_size=8,
            num_blocks=16,
            block_size=256,
            enable_prefix_caching=False,
            max_num_batched_tokens=4096,
            connector=NS(
                get_num_new_matched_tokens=lambda r, n: (
                    r.get_prompt_length() - n,
                    True,
                ),
                update_state_after_alloc=allocated,
                build_connector_meta=lambda: None,
                request_finished=lambda *args: (False, None),
            ),
        )

    def submit(s, uid, limit=1, relay=True):
        r = InferenceRequest(
            uid,
            prompt_token_ids=[7] * 528,
            sampling_params=SamplingParams(max_tokens=limit),
        )
        r.kv_transfer_params = dict(
            pd_relay=relay, do_remote_prefill=True, transfer_id="xfer-" + uid
        )
        s.add_request(r)
        s.schedule()
        assert uid in s.remote_kv_requests
        return r

    def receive(s, uid, failed=False):
        s.update_from_output(
            NS(
                kv_connector_output=NS(
                    finished_recving=[uid], failed_recving=[uid] if failed else []
                )
            )
        )

    def handoff(uid, k=1, limit=1):
        data = dict(
            version=1,
            request_id=uid,
            k=k,
            prompt_len=528,
            transfer_id="xfer-" + uid,
            token_ids=[3] * k,
            reason="length",
            terminal=is_terminal_handoff("length", k, limit),
        )
        assert register_handoff(data) == "registered"

    from infinilm.llm.relay import HandoffConflict, get_handoff, get_pd_relay_config
    from infinilm.server.mooncake_proxy_server import relay_stream_response

    class Lifecycle(unittest.TestCase):
        def test_terminal_ownership(self):
            for cache in (False, True):
                for recv_first in (False, True):
                    for failed in (False, True):
                        s = scheduler()
                        s.enable_prefix_caching = cache
                        for i in range(20):
                            uid = f"terminal-{cache}-{recv_first}-{failed}-{i}"
                            r = submit(s, uid)
                            if recv_first:
                                receive(s, uid, failed)
                            handoff(uid)
                            s.schedule()
                            self.assertTrue(r.is_finished())
                            if not recv_first:
                                self.assertIn(uid, s.pending_free_blocks)
                                self.assertEqual(
                                    s.cache_manager.get_total_usable_blocks(), 13
                                )
                                receive(s, uid, failed)
                            self.assertEqual(
                                s.cache_manager.get_total_usable_blocks(), 16
                            )
                            self.assertEqual(s.pending_kv_decode_blocks, 0)
                            for state in (
                                s.pending_free_blocks,
                                s.remote_kv_requests,
                                s.finished_receiving_kv_req_ids,
                                s.failed_receiving_kv_req_ids,
                            ):
                                self.assertFalse(state)

        def test_receive_waiting_then_terminal(self):
            s = scheduler()
            r = submit(s, "received")
            receive(s, "received")
            s.schedule()
            self.assertIn("received", s.finished_receiving_kv_req_ids)
            handoff("received")
            s.schedule()
            self.assertTrue(r.is_finished())
            self.assertEqual(s.cache_manager.get_total_usable_blocks(), 16)
            self.assertFalse(s.pending_free_blocks)

        def test_failure_only(self):
            for relay in (False, True):
                s = scheduler()
                r = submit(s, "failed", 320, relay)
                s.update_from_output(
                    NS(kv_connector_output=NS(failed_recving=["failed"]))
                )
                s.schedule()
                self.assertEqual(s.waiting_queue.sync_q.qsize(), int(not relay))
                self.assertEqual(r.status.name, "FAILED" if relay else "WAITING")
                self.assertFalse(s.pending_free_blocks)

        def test_bad_binding_and_retry(self):
            s = scheduler()
            r = submit(s, "bad", 320)
            data = dict(
                version=1,
                request_id="bad",
                transfer_id="xfer-bad",
                prompt_len=527,
                token_ids=[5],
                k=1,
                reason="write_done",
                terminal=False,
            )
            self.assertEqual(register_handoff(data), "registered")
            self.assertEqual(register_handoff(data), "duplicate")
            with self.assertRaises(HandoffConflict):
                register_handoff(dict(data, prompt_len=528))
            s.schedule()
            self.assertEqual(r.status.name, "FAILED")
            self.assertIn("bad", s.pending_free_blocks)
            receive(s, "bad")
            self.assertFalse(s.pending_free_blocks)
            self.assertEqual(register_handoff(data), "duplicate")
            self.assertIsNone(get_handoff("bad"))
            with self.assertRaises(ValueError):
                register_handoff(dict(data, decoded_tokens=4))

        def test_extend_boundary(self):
            s = scheduler()
            r = submit(s, "extend", 320)
            receive(s, "extend")
            register_handoff(
                dict(
                    version=1,
                    request_id="extend",
                    transfer_id="xfer-extend",
                    prompt_len=528,
                    k=160,
                    token_ids=[7] * 160,
                    reason="length",
                    terminal=False,
                    decoded_tokens=159,
                    pending_text="ST",
                )
            )
            s.schedule()
            self.assertTrue(s.schedule().is_extend)
            self.assertEqual(r.num_local_cached_tokens, 528)
            self.assertEqual(r.generated_token_ids[r._token_decode_offset :], [7])
            self.assertEqual(r.generated_text, "ST")
            r.sampling_params.stop = ["STOP"]
            r.sampling_params.ignore_eos = False
            self.assertEqual(r.take_pd_text(False), "")
            r.generated_text += "A"
            self.assertEqual(r.take_pd_text(False), "STA")
            self.assertEqual(r.take_pd_text(True), "")

        def test_producer_send_failure(self):
            s = scheduler()
            r = InferenceRequest(
                "send",
                prompt_token_ids=[1] * 32,
                sampling_params=SamplingParams(max_tokens=20),
            )
            r.kv_transfer_params = dict(
                transfer_id="xfer-send",
                do_remote_decode=True,
                pd_relay=True,
                relay_kv_published=True,
            )
            s.connector.get_num_new_matched_tokens = lambda *_: (0, False)
            s.connector.request_finished = lambda *_: (True, None)
            s.add_request(r)
            s.schedule()
            r.append_generated_token_id(5)
            s.complete_requests([r])
            s.update_from_output(NS(kv_connector_output=NS(failed_sending=["send"])))
            self.assertFalse(r.relay_write_done)
            self.assertTrue(r.relay_write_failed)
            s.schedule()
            self.assertEqual(r.status.name, "FAILED")
            self.assertFalse(s.pending_free_blocks)
            self.assertEqual(s.cache_manager.get_total_usable_blocks(), 16)

        def test_sender_expiry_is_not_write_done(self):
            # Bind just the worker method, without importing MACA or RDMA.
            import ast
            import logging
            import time
            import __future__

            path = root / "infinilm/kv_connector/mooncake/mooncake_connector_worker.py"
            method = next(
                node
                for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.AsyncFunctionDef)
                and node.name == "fetch_finished_sending_reqs"
            )
            scope = dict(logger=logging.getLogger("test"), time=time)
            exec(
                compile(
                    ast.Module([method], []),
                    str(path),
                    "exec",
                    flags=__future__.annotations.compiler_flag,
                ),
                scope,
            )
            fetch = scope[method.name]
            w = NS(
                finished_sending_reqs={"ok"},
                failed_sending_reqs=set(),
                reqs_need_send={
                    "a": NS(p_req_id="expired", expire_time=0, sending=0),
                    "b": NS(p_req_id="busy", expire_time=0, sending=1),
                },
            )
            success, failure = asyncio.run(fetch(w))
            self.assertEqual(success, {"ok"})
            self.assertEqual(failure, {"expired"})
            self.assertEqual(list(w.reqs_need_send), ["b"])
            self.assertEqual(asyncio.run(fetch(w)), (set(), set()))

        def test_utf8_and_stop_across_handoff(self):
            # Exercise the same engine methods as real streaming, without model bindings.
            import __future__
            import ast
            import logging
            from infinilm.llm.request import FinishReason, TokenOutput

            path = root / "infinilm/llm/llm.py"
            cls = next(
                node
                for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "LLMEngine"
            )
            methods = [
                node
                for node in cls.body
                if isinstance(node, ast.FunctionDef)
                and node.name
                in {"_update_requests", "_check_request_finished", "_make_token_timing"}
            ]
            scope = dict(
                FinishReason=FinishReason,
                TokenOutput=TokenOutput,
                logger=logging.getLogger("test"),
            )
            exec(
                compile(
                    ast.Module(methods, []),
                    str(path),
                    "exec",
                    flags=__future__.annotations.compiler_flag,
                ),
                scope,
            )
            engine = type("Engine", (), {f.name: scope[f.name] for f in methods})()
            engine.eos_token_ids = []
            engine.timing_recorder = NS(enabled=False)
            engine.tokenizer = NS(
                decode=lambda ids: bytes(ids).decode("utf-8", errors="replace")
            )
            for uid, head, tail, expected, stop in [
                ("utf8", list("中".encode()[:2]), list("中".encode()[2:]), "中", []),
                ("stop", list(b"ASt"), list(b"op"), "A", ["Stop"]),
            ]:
                s = scheduler()
                s.connector.get_num_new_matched_tokens = lambda *_: (0, False)
                engine.scheduler = s
                r = InferenceRequest(
                    uid,
                    prompt_token_ids=[1] * 528,
                    sampling_params=SamplingParams(max_tokens=len(head), stop=stop),
                )
                r.kv_transfer_params = dict(
                    transfer_id="xfer-" + uid,
                    do_remote_decode=True,
                    pd_relay=True,
                    relay_user_limit=len(head) + len(tail),
                )
                _ = r.output_queue
                s.add_request(r)
                emitted = ""
                for tid in head:
                    self.assertEqual(s.schedule().scheduled_requests, [r])
                    emitted += engine._update_requests([r], [tid])[0][1].token_text
                d = scheduler()
                engine.scheduler = d
                req = submit(d, uid, len(head) + len(tail))
                req.sampling_params.stop = stop
                _ = req.output_queue
                receive(d, uid)
                register_handoff(
                    dict(
                        version=1,
                        request_id=uid,
                        transfer_id="xfer-" + uid,
                        prompt_len=528,
                        k=len(head),
                        token_ids=head,
                        reason="length",
                        terminal=False,
                        decoded_tokens=r._token_decode_offset,
                        pending_text=r.generated_text[r._text_output_offset :],
                    )
                )
                d.schedule()
                for tid in tail:
                    self.assertEqual(d.schedule().scheduled_requests, [req])
                    emitted += engine._update_requests([req], [tid])[0][1].token_text
                self.assertEqual(emitted, expected)
                if stop:
                    self.assertEqual(req.finish_reason, FinishReason.STOP_STRING)

        def test_budget_from_selected_decode(self):
            from unittest.mock import AsyncMock, patch
            from infinilm.server.mooncake_proxy_server import (
                _effective_limit,
                wait_for_cluster_ready,
                HTTPException,
            )
            from infinilm.llm.relay import (
                RELAY_DEFAULT_LIMIT_HEADER,
                relay_cap_tokens,
            )

            async def ready():
                clients = []
                for header in ("3", "8", "2644", None):
                    headers = {RELAY_DEFAULT_LIMIT_HEADER: header} if header else {}
                    resp = NS(headers=headers, raise_for_status=lambda: None)
                    clients.append(dict(client=NS(get=AsyncMock(return_value=resp))))
                event = asyncio.Event()
                await wait_for_cluster_ready([], clients, event)
                self.assertTrue(event.is_set())
                return clients

            clients = asyncio.run(ready())
            self.assertEqual(
                [_effective_limit({}, d) for d in clients], [3, 8, 2644, None]
            )
            self.assertEqual(_effective_limit({"max_tokens": 2}, clients[0]), 2)
            self.assertEqual(
                _effective_limit(
                    {"sampling_params": {"max_tokens": 4}, "max_new_tokens": 3},
                    clients[0],
                ),
                4,
            )
            self.assertEqual(_effective_limit({"max_new_tokens": 5}, clients[0]), 5)
            self.assertEqual(
                _effective_limit(
                    {"sampling_params": {"max_new_tokens": 6}}, clients[0]
                ),
                6,
            )
            with self.assertRaises(HTTPException):
                _effective_limit({"max_tokens": False}, clients[0])

            with patch.dict(os.environ, INFINILM_PD_RELAY_MAX_TOKENS="8"):
                for d, expected in zip(clients, [3, 8, 8]):
                    s = scheduler()
                    limit = _effective_limit({}, d)
                    if limit is None:
                        continue
                    k = relay_cap_tokens(limit, s.relay_config)
                    self.assertEqual(k, expected)
                    uid = "limit-" + str(limit)
                    req = submit(s, uid, limit)
                    receive(s, uid)
                    handoff(uid, k, limit)
                    s.schedule()
                    self.assertEqual(req.status.name == "FINISHED", k == limit)
                    self.assertEqual(uid in s.extend_ready, k < limit)
                    self.assertFalse(s.pending_free_blocks)

        def test_terminal_flag_is_not_authoritative(self):
            for uid, k, limit, flag, reason, state in [
                ("wrong-end", 2, 8, True, "length", "FAILED"),
                ("wrong-write", 2, 8, True, "write_done", "FAILED"),
                ("wrong-yield", 2, 8, True, "yield_prefill", "FAILED"),
                ("over", 9, 8, True, "length", "FAILED"),
                ("legacy", 8, 8, False, "length", "FINISHED"),
                ("natural", 2, 8, True, "eos_token", "FINISHED"),
            ]:
                s = scheduler()
                req = submit(s, uid, limit)
                register_handoff(
                    dict(
                        version=1,
                        request_id=uid,
                        transfer_id="xfer-" + uid,
                        prompt_len=528,
                        k=k,
                        token_ids=[3] * k,
                        reason=reason,
                        terminal=flag,
                    )
                )
                s.schedule()
                self.assertEqual(req.status.name, state)
                self.assertIn(uid, s.pending_free_blocks)
                receive(s, uid)
                self.assertFalse(s.pending_free_blocks)
                self.assertEqual(s.cache_manager.get_total_usable_blocks(), 16)
            for reason, terminal in [("eos_token", False), ("unknown", True)]:
                with self.assertRaises(ValueError):
                    register_handoff(
                        dict(
                            version=1,
                            request_id="invalid",
                            transfer_id="xfer-invalid",
                            prompt_len=528,
                            k=1,
                            token_ids=[1],
                            reason=reason,
                            terminal=terminal,
                        )
                    )

        def test_proxy_termination(self):
            async def run(mode):
                class MockStream:
                    status_code = 200

                    def __init__(self, producer):
                        self.producer = producer

                    async def aiter_lines(self):
                        if self.producer:
                            obj = {
                                "relay_token_id": 7,
                                "relay_seq": 1,
                                "choices": [{"delta": {"content": "中"}}],
                            }
                            yield "data: " + json.dumps(obj)
                            payload = dict(
                                version=1,
                                request_id="abc",
                                k=2,
                                token_ids=[4, 7],
                                reason="write_done",
                                prompt_len=5,
                            )
                            yield "data: " + json.dumps({"relay_handoff": payload})
                        else:
                            if mode == "post_error":
                                await asyncio.Event().wait()
                            if mode == "eof":
                                return
                        yield "data: [DONE]"

                    @asynccontextmanager
                    async def stream(self, *args, **kwargs):
                        yield self

                    async def post(self, url, json, timeout):
                        return NS(
                            status_code=409 if mode == "post_error" else 200,
                            text="conflict",
                        )

                p = dict(
                    client=MockStream(True),
                    bootstrap_addr="local",
                    dp_engine_id={0: "id"},
                    _pd_relay_config=get_pd_relay_config(),
                )
                d = dict(client=MockStream(False))
                response = await relay_stream_response(
                    p, 0, d, "/api", dict(stream=True, max_tokens=5), "abc"
                )
                frames = [f async for f in response]
                self.assertEqual(frames.count("data: [DONE]\n\n"), 1)
                self.assertEqual(frames[-1], "data: [DONE]\n\n")
                self.assertEqual(any('"error"' in f for f in frames), mode != "ok")
                self.assertFalse(any("relay_token_id" in f for f in frames))

            for mode in ("ok", "eof", "post_error"):
                asyncio.run(asyncio.wait_for(run(mode), timeout=2))

    return unittest.defaultTestLoader.loadTestsFromTestCase(Lifecycle)


if __name__ == "__main__":
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite()).wasSuccessful())
