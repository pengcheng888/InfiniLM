import ast
import __future__
import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

root = Path("python/infinilm")
for package in ("infinilm", "infinilm.llm", "infinilm.timing"):
    module = ModuleType(package)
    module.__path__ = [str(root.joinpath(*package.split(".")[1:]).absolute())]
    sys.modules[package] = module

from infinilm.llm.scheduler import Scheduler
from infinilm.llm.static_scheduler import StaticScheduler
from infinilm.llm.request import InferenceRequest, FinishReason, TokenOutput
from infinilm.llm.sampling_params import SamplingParams
from infinilm.llm.relay import register_handoff

logger = logging.getLogger("review")
path = root / "llm/llm.py"
tree = ast.parse(path.read_text())
cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "LLMEngine")
names = {"step", "_update_requests", "_check_request_finished", "_make_token_timing"}
methods = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in names]
assert len(methods) == len(names)
exec(compile(ast.Module(methods, type_ignores=[]), str(path), "exec",
             flags=__future__.annotations.compiler_flag), globals())

class Engine:
    timing_recorder = NS(enabled=False)
    eos_token_ids = [12]
    tokenizer = NS(decode=lambda ids: "x" * len(ids))
    model_runner = NS(execute_model=lambda out: NS(
        sampled_token_ids=[8] * out.num_requests,
        forward_timing=None, kv_connector_output=None))
    _update_requests = _update_requests
    _check_request_finished = _check_request_finished
    _make_token_timing = _make_token_timing

    def __init__(self, scheduler):
        self.scheduler = scheduler

def engine(blocks=24, bs=16):
    def allocated(r, *args):
        r.kv_transfer_params["do_remote_prefill"] = False
    connector = NS(
        get_num_new_matched_tokens=lambda r, n: (r.get_prompt_length() - n, True),
        update_state_after_alloc=allocated, build_connector_meta=lambda: None,
        request_finished=lambda *args: (False, None))
    return Engine(Scheduler(max_batch_size=bs, num_blocks=blocks, block_size=256,
                            max_num_batched_tokens=4096, enable_prefix_caching=False,
                            connector=connector))

def submit(e, uid, limit):
    r = InferenceRequest(uid, prompt_token_ids=[7] * 256,
                         sampling_params=SamplingParams(max_tokens=limit))
    if isinstance(e.scheduler, Scheduler):
        r.kv_transfer_params = dict(pd_relay=True, do_remote_prefill=True,
                                    transfer_id="xfer-" + uid)
    e.scheduler.add_request(r)
    return r

def ready(e, r, k):
    register_handoff(dict(version=1, request_id=r.request_id, k=k, prompt_len=256,
                          transfer_id="xfer-" + r.request_id, token_ids=[3] * k,
                          terminal=False, reason="write_done"))
    e.scheduler.update_from_output(NS(kv_connector_output=NS(
        finished_recving=[r.request_id])))

os.environ["INFINILM_PD_RELAY_ENABLE"] = "0"
e = Engine(StaticScheduler())
submit(e, "static", 8)
try:
    print("static step", step(e)[0])
except AttributeError as err:
    print("static", err)

os.environ.update(INFINILM_PD_RELAY_ENABLE="1",
                  INFINILM_PD_RELAY_MAX_TOKENS="128")
e = engine()
a = submit(e, "early", 2)
step(e)
ready(e, a, 1)
step(e)
step(e)
b = submit(e, "later", 32)
step(e)
ready(e, b, 3)
step(e)
print("drain", a.status, [step(e)[0] for _ in range(10)], list(e.scheduler.extend_ready))

e = engine(bs=1)
items = [submit(e, "batch" + str(i), 64) for i in range(4)]
step(e)
for item in items:
    ready(e, item, 3)
step(e)
print("limit / selected", e.scheduler.max_batch_size, e.scheduler.schedule().num_requests)

e = engine(blocks=5)
a = submit(e, "A", 320)
step(e)
ready(e, a, 128)
step(e)
b = submit(e, "B", 512)
step(e)
print("B admission", b.status)
if "B" in e.scheduler.remote_kv_requests:
    ready(e, b, 128)
    try:
        for _ in range(150):
            step(e)
    except RuntimeError as err:
        print("capacity", err, a.get_num_generated_tokens(), b.get_num_generated_tokens())
