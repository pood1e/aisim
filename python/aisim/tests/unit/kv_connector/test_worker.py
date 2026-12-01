# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The KV-connector worker: protocol, fake engine, virtual pool and the real LMCache engine."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from aisim.kv_connector import numa, object_header
from aisim.kv_connector.__main__ import main
from aisim.kv_connector.fake import FakeEngine
from aisim.kv_connector.supervisor import LMCacheEngine
from aisim.kv_connector.virtual_pool import HUGE_PAGE, SMALL_PAGE, map_hugepages, map_virtual

pytestmark = pytest.mark.unit

HELLO = {"v": 1, "dp_rank": 0, "block_size": 16}


def new(request_id, local, external, scheduled):
    return {"id": request_id, "local": local, "external": external, "scheduled": scheduled}


def step(new=(), resumed=(), running=(), finished=()):
    return {"new": list(new), "resumed": list(resumed), "running": list(running), "finished": list(finished)}


class Worker:
    """A worker with the fake engine and its one client."""

    def __init__(self, tmp_path: Path):
        # Unix socket paths are short; pytest's tmp_path is not. The file that mkstemp leaves
        # stands for the socket of a killed worker.
        self.socket_path = tempfile.mkstemp(prefix="kvc", dir="/tmp")[1]
        self.out_dir = tmp_path
        self.exit_code = None
        self._thread = threading.Thread(target=self._serve)
        self._thread.start()
        self.stream = self.connect()

    def _serve(self):
        self.exit_code = main(
            ["--engine", "fake", "--socket", self.socket_path, "--out-dir", str(self.out_dir), "--block-size", "16"]
        )

    def connect(self):
        while True:
            try:
                client = socket.socket(socket.AF_UNIX)
                client.connect(self.socket_path)
                return client.makefile("rwb")
            except OSError:  # the worker has not bound yet
                client.close()

    def send(self, op, **fields):
        self.stream.write(json.dumps({"op": op, **fields}).encode() + b"\n")
        self.stream.flush()

    def call(self, op, **fields):
        self.send(op, **fields)
        return json.loads(self.stream.readline())

    def finish(self):
        self._thread.join()
        os.unlink(self.socket_path + ".lock")
        rows = [json.loads(line) for line in (self.out_dir / "requests.jsonl").read_text().splitlines()]
        return self.exit_code, json.loads((self.out_dir / "stats.json").read_text()), {row["id"]: row for row in rows}


@pytest.mark.parametrize(
    "first",
    [
        {"op": "hello", **HELLO, "v": 2},
        {"op": "hello", **HELLO, "block_size": 32},
        {"op": "lookup", "id": "a", "local": 0, "len": 1},
    ],
)
def test_bad_first_message_stops_the_worker(tmp_path, first):
    worker = Worker(tmp_path)
    assert "error" in worker.call(**first)
    exit_code, stats, _ = worker.finish()
    assert exit_code == 1 and "error" in stats


def test_second_client_is_refused(tmp_path):
    worker = Worker(tmp_path)
    assert worker.call("hello", **HELLO) == {"ok": True, "v": 1}
    assert "error" in json.loads(worker.connect().readline())
    # A second worker must not take the socket away from the one that serves it.
    with pytest.raises(RuntimeError, match="another worker is serving"):
        main(["--engine", "fake", "--socket", worker.socket_path, "--out-dir", str(tmp_path), "--block-size", "16"])
    assert worker.call("close", finished=[]) == {"ok": True}
    assert worker.finish()[0] == 0


def test_round_trip_writes_per_request_and_step_outputs(tmp_path):
    worker = Worker(tmp_path)
    worker.call("hello", **HELLO)
    prompt = [token // 256 for token in range(800)]
    worker.send("request", id="a", tokens=prompt[:600])
    assert worker.call("lookup", id="a", local=0, len=600) == {"external": 0}
    assert worker.call("start_load", step=step(new=[new("a", 0, 0, 300)])) == {"ok": True, "load_ms": 0.0}
    assert worker.call("wait_for_save") == {"ok": True, "save_ms": 0.0}
    worker.call("start_load", step=step(running=[{"id": "a", "computed": 300, "scheduled": 300}]))
    worker.call("wait_for_save")

    worker.send("request", id="b", tokens=prompt)
    assert worker.call("lookup", id="b", local=0, len=800) == {"external": 512}
    # Not admitted: the next pass asks again with its current local hit.
    assert worker.call("lookup", id="b", local=272, len=800) == {"external": 240}
    worker.call("start_load", step=step(new=[new("b", 272, 240, 288)], finished=["a"]))
    worker.call("wait_for_save")
    assert worker.call("close", finished=["b"]) == {"ok": True}

    exit_code, stats, rows = worker.finish()
    assert exit_code == 0
    assert rows["a"] | {"prompt_sha": ""} == {
        "id": "a", "prompt_sha": "", "prompt_len": 600, "local": 0, "hit": 0, "external": 0, "loaded": 0, "saved": 512
    }  # fmt: skip
    # The load is chunk-aligned: it re-reads the chunk that straddles the local hit.
    assert (rows["b"]["hit"], rows["b"]["external"], rows["b"]["loaded"], rows["b"]["saved"]) == (512, 240, 256, 256)
    little_endian = b"".join(token.to_bytes(4, "little") for token in prompt)
    assert rows["b"]["prompt_sha"] == hashlib.sha256(little_endian).hexdigest()[:16]
    steps = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    assert [(row["id"], row["new"], row["finished"], row["loaded_tokens"], row["saved_tokens"]) for row in steps] == [
        (0, 1, 0, 0, 256),
        (1, 0, 0, 0, 256),
        (2, 1, 1, 256, 256),
    ]
    assert stats["client"] == {"dp_rank": 0}
    assert stats["totals"] | {"load_ms": 0, "save_ms": 0} == {
        "requests": 2, "lookups": 3, "steps": 3, "external_tokens": 240, "loaded_tokens": 256, "saved_tokens": 768,
        "load_ms": 0, "save_ms": 0,
    }  # fmt: skip


@pytest.mark.parametrize("failure", [{"error": "kv_connector: no reply"}, {}])
def test_close_of_a_failed_or_unfinished_run_is_reported_as_a_failure(tmp_path, failure):
    worker = Worker(tmp_path)
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 600)
    worker.call("lookup", id="a", local=0, len=600)
    # The client names its failure; without one, the step it never saved is the failure.
    worker.call("start_load", step=step(new=[new("a", 0, 0, 600)]))
    assert worker.call("close", finished=[], **failure) == {"ok": True}
    exit_code, stats, _ = worker.finish()
    expected = failure.get("error", "close before the step's wait_for_save")
    assert exit_code == 1 and stats["error"] == f"the run failed: {expected}" and "engine" in stats


def test_engine_error_is_reported_and_stops_the_worker(tmp_path):
    worker = Worker(tmp_path)
    worker.call("hello", **HELLO)
    worker.send("request", id="a", tokens=[0] * 600)
    worker.call("lookup", id="a", local=0, len=600)
    # LMCache asserts that the admitted external tokens are the ones it reported.
    reply = worker.call("start_load", step=step(new=[new("a", 0, 256, 344)]))
    assert "does not match the lookup" in reply["error"]
    exit_code, stats, rows = worker.finish()
    assert exit_code == 1 and "ValueError" in stats["error"] and stats["totals"]["lookups"] == 1
    assert rows["a"]["hit"] == 0  # what was measured before the error is kept


def _prefix_script(engine):
    """A prefill over two passes, a second request that reuses it, and a preemption."""
    prompt = list(range(1300))
    engine.request("a", prompt[:1100])
    assert engine.lookup("a", 0, 1100) == (0, 0)
    assert engine.start_load(step(new=[new("a", 0, 0, 600)]))[1] == {}
    assert engine.wait_for_save()[1] == {"a": 512}
    # The prefill continues in the next pass and completes two more chunks.
    assert engine.start_load(step(running=[{"id": "a", "computed": 600, "scheduled": 500}]))[1] == {}
    assert engine.wait_for_save()[1] == {"a": 512}

    engine.request("b", prompt)
    assert engine.lookup("b", 512, 1300) == (512, 1024)
    assert engine.start_load(step(new=[new("b", 512, 512, 276)], finished=["a"]))[1] == {"b": 512}
    assert engine.wait_for_save()[1] == {"b": 256}

    # Preempted after 240 output tokens: vLLM looks the request up again and resumes it. "c"
    # is resumed without ever having been admitted: its first admission was undone.
    assert engine.lookup("b", 0, 1540) == (1280, 1280)
    engine.request("c", prompt[:300])
    assert engine.lookup("c", 0, 300) == engine.lookup("c", 0, 300) == (256, 256)
    resumed = [new("b", 0, 1280, 260), new("c", 0, 256, 44)]
    assert engine.start_load(step(resumed=resumed))[1] == {"b": 1280, "c": 256}
    # The prompt of "b" ends below the chunk boundary at 1536, so no chunk of output tokens is saved.
    assert engine.wait_for_save()[1] == {}


def test_fake_engine_answers_the_script_as_lmcache_does():
    _prefix_script(FakeEngine(chunk_size=256))


def test_sigterm_stops_the_worker_and_keeps_its_stats(tmp_path):
    socket_path = tempfile.mktemp(prefix="kvc", dir="/tmp")
    command = [sys.executable, "-m", "aisim.kv_connector", "--engine", "fake", "--block-size", "16"]
    worker = subprocess.Popen([*command, "--socket", socket_path, "--out-dir", str(tmp_path)])
    while not os.path.exists(socket_path):  # the path appears once the worker listens
        assert worker.poll() is None
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(socket_path)
        client.sendall(json.dumps({"op": "hello", **HELLO}).encode() + b"\n")
        assert json.loads(client.makefile().readline()) == {"ok": True, "v": 1}
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=30) == 1
    os.unlink(socket_path + ".lock")
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert "SIGTERM" in stats["error"] and stats["client"] == {"dp_rank": 0}


def test_object_header_tells_a_swapped_stale_or_corrupted_object():
    size = 2 * 4096
    pool = ctypes.create_string_buffer(2 * size)
    first, second = ctypes.addressof(pool), ctypes.addressof(pool) + size
    headers = object_header.Headers(rank=0, verify=True)
    headers.saved(first, size, "m@1@0@a@bf16")
    headers.saved(second, size, "m@1@0@b@bf16")
    headers.loaded(first, size, "m@1@0@a@bf16", in_pool=True)
    # The first 4 KiB of each object are its own and leave no run of zeros.
    assert pool.raw[:4096] != pool.raw[size : size + 4096] and bytes(64) not in pool.raw[:4096]
    assert pool.raw[4096:size] == bytes(size - 4096)
    with pytest.raises(ValueError, match="holds another object .*generation 2"):
        headers.loaded(second, size, "m@1@0@a@bf16", in_pool=True)

    # An intact copy of the same object that is not the one last saved at this place.
    object_header.write(first, size, "m@1@0@a@bf16", 0, 7)
    with pytest.raises(ValueError, match="not the one last saved there"):
        headers.loaded(first, size, "m@1@0@a@bf16", in_pool=True)
    headers.loaded(first, size, "m@1@0@a@bf16", in_pool=False)  # a store may hold an older copy

    for offset, reason in ((2000, "corrupted in its first 4096 bytes"), (9, "no intact header")):
        pool[offset] = bytes([pool[offset][0] ^ 1])
        with pytest.raises(ValueError, match=reason):
            headers.loaded(first, size, "m@1@0@a@bf16", in_pool=False)


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="the pools use Linux memfd and mmap flags")


@linux_only
def test_virtual_pool_gives_each_object_a_private_header_page_over_one_shared_body():
    def pss():
        line = next(
            line for line in Path("/proc/self/smaps_rollup").read_text().splitlines() if line.startswith("Pss:")
        )
        return int(line.split()[1]) * 1024

    object_bytes, objects = 8 << 20, 64
    before = pss()
    address = map_virtual(objects * object_bytes, object_bytes)
    pool = (ctypes.c_uint8 * (objects * object_bytes)).from_address(address)
    body = bytes(pool[SMALL_PAGE:object_bytes])
    assert len(set(body)) > 200  # random, not zeros
    assert bytes(pool[-len(body) :]) == body  # every object shares it
    for index in range(objects):
        pool[index * object_bytes] = index + 1
        pool[index * object_bytes + SMALL_PAGE - 1] = index + 1
    assert [pool[index * object_bytes] for index in range(objects)] == list(range(1, objects + 1))
    assert bytes(pool[SMALL_PAGE:object_bytes]) == body
    assert pss() - before < objects * object_bytes // 8  # one body, the header pages, and this test's copies
    with pytest.raises(ValueError, match="needs --real-pool"):
        map_virtual(objects * object_bytes + SMALL_PAGE, object_bytes)


TWO_NODES = {0: ({0, 1}, 100), 1: ({4, 5}, 300)}
REFUSED = OSError(1, "Operation not permitted")


@pytest.mark.parametrize(
    ("choice", "nodes", "refused", "bound", "outcome"),
    [
        ("auto", TWO_NODES, None, (1, {4, 5}), {"node": 1, "cpus": 2}),  # the node with the most free memory
        ("auto", {0: ({0, 1}, 100)}, None, None, {"node": None, "reason": "1 usable NUMA nodes"}),
        ("auto", {}, None, None, {"node": None, "reason": "0 usable NUMA nodes"}),  # not Linux
        ("auto", TWO_NODES, REFUSED, None, "binding to node 1 was refused"),
        ("off", TWO_NODES, None, None, {"node": None, "reason": "--numa-node off"}),
        (0, TWO_NODES, None, (0, {0, 1}), {"node": 0, "cpus": 2}),
        (0, {0: ({0, 1}, 100)}, None, (0, {0, 1}), {"node": 0, "cpus": 2}),
        (2, TWO_NODES, None, None, RuntimeError),  # not a usable node
        (0, TWO_NODES, REFUSED, None, OSError),
    ],
)
def test_numa_binding_decision(choice, nodes, refused, bound, outcome):
    calls = []

    def apply(node, cpus):
        if refused:
            raise refused
        calls.append((node, cpus))

    if isinstance(outcome, type):
        with pytest.raises(outcome):
            numa.bind(choice, nodes, apply)
    elif isinstance(outcome, str):  # auto never fails the worker: one warning, and the reason in the stats
        with pytest.warns(UserWarning, match="not bound to NUMA node 1"):
            assert outcome in numa.bind(choice, nodes, apply)["reason"]
    else:
        assert numa.bind(choice, nodes, apply) == outcome
    assert calls == ([bound] if bound else [])


def test_numa_nodes_are_limited_to_the_allowed_memory_nodes_and_cpus(tmp_path, monkeypatch):
    # Node 2 has memory only, node 3 is outside the cpuset's memory nodes, CPUs 2, 3, 6 and 7 outside the affinity.
    for node, cpus in enumerate(["0-3", "4-7", "", "8-11"]):
        (tmp_path / f"node{node}").mkdir()
        (tmp_path / f"node{node}/cpulist").write_text(cpus + "\n")
        (tmp_path / f"node{node}/meminfo").write_text(f"Node {node} MemTotal: 9 kB\nNode {node} MemFree: {node + 5} kB")
    (tmp_path / "status").write_text("Cpus_allowed_list:\t0-11\nMems_allowed_list:\t0-2\n")
    monkeypatch.setattr(numa, "_NODES", tmp_path)
    monkeypatch.setattr(numa, "_STATUS", tmp_path / "status")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5, 8}, raising=False)
    assert numa.usable_nodes() == {0: ({0, 1}, 5), 1: ({4, 5}, 6)}
    assert numa.node_option("off") == "off" and numa.node_option("1") == 1


@linux_only
def test_hugepage_pools_fail_loudly_when_the_host_cannot_back_them():
    with pytest.raises(ValueError, match="multiple of 2 MiB"):
        map_hugepages(HUGE_PAGE + SMALL_PAGE)
    with pytest.raises(ValueError, match="needs --real-pool"):
        map_virtual(4 * (HUGE_PAGE + SMALL_PAGE), HUGE_PAGE + SMALL_PAGE, hugepages=True)
    free = Path("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages")
    if free.exists() and int(free.read_text()) >= 5:
        # Two objects of two hugepages: a private header hugepage each, and one shared body.
        pool = (ctypes.c_uint8 * (4 * HUGE_PAGE)).from_address(map_virtual(4 * HUGE_PAGE, 2 * HUGE_PAGE, True))
        pool[0], pool[2 * HUGE_PAGE] = 1, 2
        assert (pool[0], pool[2 * HUGE_PAGE]) == (1, 2) and pool[HUGE_PAGE + 7] == pool[3 * HUGE_PAGE + 7]
        # Past its first 4 KiB a header hugepage holds random bytes, the same in every object.
        rest = bytes(pool[SMALL_PAGE:HUGE_PAGE])
        assert len(set(rest)) > 200 and rest == bytes(pool[2 * HUGE_PAGE + SMALL_PAGE : 3 * HUGE_PAGE])
        ctypes.memset(map_hugepages(2 * HUGE_PAGE), 1, 2 * HUGE_PAGE)
    else:
        with pytest.raises(OSError, match="use_hugepages is set but"):
            map_virtual(4 * HUGE_PAGE, 2 * HUGE_PAGE, hugepages=True)
        with pytest.raises(OSError, match="use_hugepages is set but"):
            map_hugepages(2 * HUGE_PAGE)


G3 = """save_unfull_chunk: false
nixl_buffer_device: cpu
extra_config:
  enable_nixl_storage: true
  nixl_backend: POSIX
  nixl_path: {}
  nixl_pool_size: 0
  nixl_async_put: false
  use_direct_io: false
"""


def options(tmp_path, tp, extra="", pool_gib=0.01, **overrides):
    config = tmp_path / "lmcache.yaml"
    config.write_text(f"chunk_size: 256\nlocal_cpu: true\nmax_local_cpu_size: {pool_gib}\n" + extra)
    values = dict(
        lmcache_config=str(config), model=None, model_name="test/model", num_layers=2, num_kv_heads=2, head_dim=64,
        kv_dtype="bfloat16", tp=tp, block_size=16, d2h_gbps=0, h2d_gbps=0, real_pool=True, verify=True,
        any_version=False, rank_timeout=120, ops_path=str(tmp_path / "ops.jsonl"),
    )  # fmt: skip
    return SimpleNamespace(**(values | overrides))


def test_lmcache_engine_requires_the_versions_it_was_written_for(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(importlib.metadata, "version", {"lmcache": "0.5.7", "vllm": "0.31.0", "nixl": "1.5.0"}.get)
    with pytest.raises(RuntimeError, match=r"found lmcache 0\.5\.7 and vllm 0\.31\.0; --any-version"):
        LMCacheEngine(options(tmp_path, tp=1))


def test_lmcache_engine_requires_a_fixed_hash_seed(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        LMCacheEngine(options(tmp_path, tp=1))


@pytest.mark.parametrize(
    ("setting", "overrides", "reason"),
    [
        ("save_decode_cache: true\n", {}, "save_decode_cache is not supported"),
        ("extra_config:\n  nixl_async_put: true\n", {}, "nixl_async_put is not supported"),
        # Without NIXL's paged pool the objects have no fixed size to lay the headers out for.
        ("", {"real_pool": False}, "needs --real-pool"),
    ],
)
def test_lmcache_engine_rejects_settings_it_does_not_model(tmp_path, monkeypatch, setting, overrides, reason):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with pytest.raises(RuntimeError, match=reason):
        LMCacheEngine(options(tmp_path, tp=1, extra=setting, **overrides))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.timeout(300)
def test_lmcache_engine_runs_the_real_connector(tmp_path, monkeypatch, tp):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    engine = LMCacheEngine(options(tmp_path, tp))
    assert engine.logical_g2_bytes == tp * int(0.01 * 2**30)

    _prefix_script(engine)

    ranks = engine.close(["b", "c"])["ranks"]
    assert ranks == [
        {"saved_tokens": 1280, "loaded_tokens": 2048, "g2_inserted": 5, "hit_chunks_LocalCPUBackend": 10,
         "verified_objects": 8}
    ] * tp  # fmt: skip
    assert engine.setup["versions"]["lmcache"] == "0.5.6"
    ops = [json.loads(line) for line in (tmp_path / "ops.jsonl").read_text().splitlines()]
    assert sorted({(op["op"], op["rank"]) for op in ops}) == [
        (name, r) for name in ("g2_insert", "lookup") for r in range(tp)
    ]


@linux_only
@pytest.mark.parametrize("damage", ["swapped", "corrupted", None])
@pytest.mark.timeout(300)
def test_a_swapped_or_corrupted_stored_object_fails_the_load(tmp_path, monkeypatch, damage):
    pytest.importorskip("lmcache")
    pytest.importorskip("vllm")
    pytest.importorskip("nixl")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    # The geometry comes from the model's config, and the virtual pool holds four objects of it.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(model_type="llama", num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                 hidden_size=256, torch_dtype="bfloat16")
        )
    )  # fmt: skip
    geometry = dict(model=str(model), num_layers=None, num_kv_heads=None, head_dim=None, kv_dtype=None)
    store = tmp_path / "g3"
    store.mkdir()
    engine = LMCacheEngine(options(tmp_path, 1, G3.format(store), pool_gib=2**-10, real_pool=False, **geometry))
    assert engine.setup["pools"] == [
        {"virtual": True, "hugepages": False, "object_bytes": 262144, "objects": 4, "header_page_bytes": 4096}
    ]

    def prefill(request_id, prompt, external, finished=()):
        engine.request(request_id, prompt)
        assert engine.lookup(request_id, 0, 1100)[0] == external
        engine.start_load(step(new=[new(request_id, 0, external, 1100 - external)], finished=finished))
        return engine.wait_for_save()[1]

    assert prefill("a", list(range(1100)), 0) == {"a": 1024}
    # Four more objects push those of "a" out of the pool: its prefix is in the store only.
    assert prefill("b", list(range(2000, 3100)), 0, finished=["a"]) == {"b": 1024}
    puts = [op for op in map(json.loads, (tmp_path / "ops.jsonl").read_text().splitlines()) if op["op"] == "put"]
    first, second = (store / name for name in puts[0]["names"][:2])
    if damage == "swapped":
        first.rename(store / "tmp"), second.rename(first), (store / "tmp").rename(second)
        with pytest.raises(RuntimeError, match="holds another object"):
            prefill("c", list(range(1100)), 1024, finished=["b"])
    elif damage == "corrupted":
        with first.open("r+b") as stored:
            stored.seek(2000)  # past the header, inside the object's own first 4 KiB
            stored.write(b"x")
        with pytest.raises(RuntimeError, match="corrupted in its first 4096 bytes"):
            prefill("c", list(range(1100)), 1024, finished=["b"])
    else:
        # The objects differ in their first 4 KiB, which hold no run of zeros, and nowhere else.
        assert first.read_bytes()[32:64] != second.read_bytes()[32:64] and bytes(64) not in first.read_bytes()[:4096]
        assert first.read_bytes()[4096:] == second.read_bytes()[4096:] != bytes(262144 - 4096)
        prefill("c", list(range(1100)), 1024, finished=["b"])
        assert engine.close(["c"])["ranks"][0]["verified_objects"] == 4
