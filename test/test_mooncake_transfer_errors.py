"""CPU-only fault injection for the Mooncake send/receive lifecycle."""

import __future__
import ast
import asyncio
from contextlib import nullcontext
from enum import IntEnum
import logging
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import time
import unittest
from unittest.mock import AsyncMock

import numpy as np


def load_worker():
    # Isolate the real worker methods from device and transport initialization.
    src = (
        Path(__file__).resolve().parents[1]
        / "python/infinilm/kv_connector/mooncake/mooncake_connector_worker.py"
    )
    names = {
        "send_kv_to_decode",
        "_build_transfer_params",
        "resolve_need_send",
        "fetch_finished_sending_reqs",
        "process_pulling_result",
        "receive_kv_from_single_worker",
        "_publish_receiver_finished_state",
        "_take_receiver_snapshot",
        "_fetch_receiver_snapshot",
        "get_finished",
        "group_concurrent_contiguous",
        "MooncakeXferReqStatus",
        "MooncakeXferResponseStatus",
    }
    tree = ast.parse(src.read_text())
    methods = next(
        c for c in tree.body if getattr(c, "name", None) == "MooncakeConnectorWorker"
    ).body
    nodes = [n for n in tree.body + methods if getattr(n, "name", None) in names]
    scope = dict(
        asyncio=asyncio,
        time=time,
        np=np,
        IntEnum=IntEnum,
        logger=logging.getLogger("test.mooncake"),
        MooncakeXferResponse=NS,
        MooncakeXferMetadata=NS,
        MOONCAKE_GET_FINISHED_LEGACY_MODE="legacy",
        make_zmq_socket=lambda ctx, *args, **kwargs: nullcontext(ctx),
        zmq=NS(DEALER=1, RCVTIMEO=2),
    )
    exec(
        compile(
            ast.Module(nodes, []),
            str(src),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return type(
        "Worker",
        (),
        {
            name: scope[name]
            for name in names
            if name
            not in {
                "group_concurrent_contiguous",
                "MooncakeXferReqStatus",
                "MooncakeXferResponseStatus",
            }
        },
    )


class TransferErrors(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.Worker = load_worker()

    async def asyncSetUp(self):
        w = self.Worker()
        w.tp_rank = 0
        w.sender_loop = asyncio.get_running_loop()
        w._sender_executor = None
        w._timing_enabled = False
        w.kv_caches_base_addr = [100]
        w.block_len = 16
        w.finished_sending_reqs = set()
        w.failed_sending_reqs = set()
        w.reqs_need_send = {}
        w._encoder = NS(encode=lambda response: response)
        self.w = w
        self.calls = []
        self.sock = NS(send_multipart=AsyncMock())
        self.meta = NS(
            req_blocks={},
            kv_caches_base_addr=[1000],
            remote_hostname="local",
            remote_port=1,
            kv_flag_addr=[],
        )
        w._send_blocks = lambda *args: self.calls.append(args) or 0

    def add(self, uid, n=1):
        ready = asyncio.Event()
        ready.set()
        entry = NS(
            p_req_id=uid,
            transfer_id=uid,
            ready=ready,
            need_send=0,
            sending=0,
            sent=0,
            send_failed=False,
            expire_time=time.perf_counter() + 10,
            local_block_ids=[3],
        )
        self.w.reqs_need_send[uid] = entry
        self.meta.req_blocks[uid] = (uid, list(range(4, 4 + n)))
        return entry

    async def check(self, success, failed):
        self.assertFalse(self.w.reqs_need_send)
        self.assertEqual(await self.w.fetch_finished_sending_reqs(), (success, failed))
        self.assertEqual(await self.w.fetch_finished_sending_reqs(), (set(), set()))
        self.sock.send_multipart.assert_awaited_once()
        _, response = self.sock.send_multipart.await_args.args[0]
        pulls = {
            k: NS(d_req_id=k, local_block_ids=v[1], pull_tasks_count=1)
            for k, v in self.meta.req_blocks.items()
        }
        count, done, errors, _ = self.w.process_pulling_result("p", response, pulls)
        self.assertEqual(count, len(pulls))
        self.assertEqual(done, success | failed)
        self.assertEqual(errors, failed)

    def receiver(self):
        w = self.w
        w._encoder.encode = lambda _: b"encoded"
        w.hostname = "localhost"
        w.rpc_port = 1234
        w.tp_size = 1
        w.is_kv_consumer = True
        w.receiver_loop = asyncio.get_running_loop()
        w._receiver_finished_lock = threading.Lock()
        w.finished_recving_reqs = set()
        w.xfer_failed_recving_reqs_ids = set()
        w._xfer_resp_decoder = NS(decode=lambda resp: resp)
        w.async_zmq_ctx = NS(
            setsockopt=lambda *args: None, send=AsyncMock(), recv=AsyncMock()
        )
        return {
            uid: NS(
                transfer_id=uid, d_req_id=uid, local_block_ids=[1], pull_tasks_count=1
            )
            for uid in ("a", "b")
        }

    async def test_receiver_modes_drain_a_single_snapshot(self):
        w = self.w
        self.receiver()
        for mode in ("legacy", "lock_snapshot"):
            w.get_finished_mode = mode
            w._publish_receiver_finished_state({"a", "b"}, {"b"})
            self.assertEqual(
                await asyncio.to_thread(w.get_finished), (None, {"b"}, {"a", "b"})
            )
            self.assertEqual(
                await asyncio.to_thread(w.get_finished), (None, None, None)
            )

    async def test_receive_failure_before_submit(self):
        pulls = self.receiver()

        def encode(_):
            raise ValueError("encoding")

        self.w._encoder.encode = encode
        await self.w.receive_kv_from_single_worker("p", "peer", pulls)
        self.w.async_zmq_ctx.send.assert_not_awaited()
        self.assertEqual(self.w._take_receiver_snapshot(), ({"a", "b"}, {"a", "b"}))

    async def test_channel_loss_keeps_unconfirmed_targets(self):
        pulls = self.receiver()
        # CONTINUE for a, then loss of the control channel before b is confirmed.
        self.w.async_zmq_ctx.recv.side_effect = [
            NS(status=1, reqs_ids=["a"], reqs_statues=[0], msg="ok"),
            ConnectionError("peer disappeared"),
        ]
        await self.w.receive_kv_from_single_worker("p", "peer", pulls)
        self.assertEqual(self.w._take_receiver_snapshot(), ({"a"}, set()))
        self.assertEqual(pulls["b"].pull_tasks_count, 1)

    async def test_mixed_layout(self):
        good = self.add("good")
        bad = self.add("bad", 2)
        await self.w.send_kv_to_decode(b"d", self.sock, self.meta)
        self.assertEqual(self.calls[0][4], ["good"])
        self.assertEqual((good.sending, bad.sending), (0, 0))
        await self.check({"good"}, {"bad"})

    async def test_mismatch_skips_write(self):
        self.add("short", 2)
        await self.w.send_kv_to_decode(b"d", self.sock, self.meta)
        self.assertFalse(self.calls)
        await self.check(set(), {"short"})

    async def test_prepare_error(self):
        self.w._build_transfer_params = AsyncMock(side_effect=RuntimeError("prepare"))
        self.add("a")
        self.add("b")
        await self.w.send_kv_to_decode(b"d", self.sock, self.meta)
        self.assertFalse(self.calls)
        await self.check(set(), {"a", "b"})

    async def test_write_raises(self):
        def fail(*args):
            raise RuntimeError("write")

        self.w._send_blocks = fail
        a = self.add("a")
        await self.w.send_kv_to_decode(b"d", self.sock, self.meta)
        self.assertEqual(a.sending, 0)
        await self.check(set(), {"a"})

    async def test_write_returns_error(self):
        self.w._send_blocks = lambda *_: -1
        self.add("a")
        await self.w.send_kv_to_decode(b"d", self.sock, self.meta)
        await self.check(set(), {"a"})

    async def test_cancel_waits_for_executor(self):
        entered = asyncio.Event()
        release = threading.Event()

        def block(*args):
            self.w.sender_loop.call_soon_threadsafe(entered.set)
            return 0 if release.wait(5) else -1

        self.w._send_blocks = block
        a = self.add("a")
        tx = asyncio.create_task(self.w.send_kv_to_decode(b"d", self.sock, self.meta))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            tx.cancel()
            await asyncio.sleep(0)
            a.expire_time = 0
            self.assertEqual(await self.w.fetch_finished_sending_reqs(), (set(), set()))
            self.assertEqual(a.sending, 1)
            self.assertIn("a", self.w.reqs_need_send)
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await tx
        self.assertEqual(a.sending, 0)
        await self.check({"a"}, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
