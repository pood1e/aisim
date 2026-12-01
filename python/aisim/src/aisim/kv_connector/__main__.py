# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start one KV-connector worker: one per (simulated worker, DP rank)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .numa import bind, node_option
from .server import claim_socket, serve

_GEOMETRY = ("num_layers", "num_kv_heads", "head_dim", "kv_dtype")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m aisim.kv_connector", description=__doc__)
    parser.add_argument("--socket", required=True, help="Unix socket path to listen on")
    parser.add_argument("--out-dir", required=True, type=Path, help="directory for stats and per-request files")
    parser.add_argument("--engine", choices=("lmcache", "fake"), default="lmcache")
    parser.add_argument("--block-size", required=True, type=int, help="KV block size of the simulated engine")

    lmcache = parser.add_argument_group("lmcache engine: real LMCache behind vLLM's LMCacheConnectorV1")
    lmcache.add_argument("--lmcache-config", help="LMCache YAML, as a real deployment would use")
    lmcache.add_argument(
        "--model",
        help="model directory, or a Hugging Face id whose config is already in the local cache: the source of "
        "the KV geometry (nothing is downloaded)",
    )
    lmcache.add_argument("--model-name", help="model name exactly as the deployment passes it to vLLM [--model]")
    lmcache.add_argument("--num-layers", type=int, help="the geometry flags override --model")
    lmcache.add_argument("--num-kv-heads", type=int, help="KV heads of the whole model, before TP")
    lmcache.add_argument("--head-dim", type=int)
    lmcache.add_argument("--kv-dtype", help="torch dtype name of the KV cache, for example bfloat16")
    lmcache.add_argument("--tp", type=int, default=1, help="tensor-parallel size")
    # Defaults: B200, Qwen3-8B at TP 1, time LMCache blocked per byte around the storage I/O.
    lmcache.add_argument("--d2h-gbps", type=float, default=37.4, help="GPU to host copy, GB/s; 0 = no wait")
    lmcache.add_argument("--h2d-gbps", type=float, default=77.3, help="host to GPU copy, GB/s; 0 = no wait")
    lmcache.add_argument("--real-pool", action="store_true", help="back the whole CPU pool with memory")
    lmcache.add_argument(
        "--numa-node",
        type=node_option,
        default="auto",
        metavar="{auto,off,N}",
        help="NUMA node that the worker's CPUs and memory are bound to; auto = the one with the most free memory",
    )
    lmcache.add_argument(
        "--no-verify", dest="verify", action="store_false", help="do not check the header of loaded objects"
    )
    lmcache.add_argument("--any-version", action="store_true", help="run on other LMCache and vLLM versions")
    lmcache.add_argument("--rank-timeout", type=float, default=300.0, help="seconds to wait for one TP rank's reply")

    fake = parser.add_argument_group("fake engine: in-memory prefix store, no LMCache")
    fake.add_argument("--chunk-size", type=int, default=256)

    args = parser.parse_args(argv)
    if args.engine == "lmcache":
        args.model_name = args.model_name or args.model
        missing = [name for name in ("lmcache_config", "model_name") if getattr(args, name) is None]
        if not args.model:
            missing += [name for name in _GEOMETRY if getattr(args, name) is None]
        if missing:
            flags = ", ".join("--" + name.replace("_", "-") for name in missing)
            parser.error(f"the lmcache engine needs {flags}; --model stands for the model name and geometry")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # The socket file tells the client that the engine is ready; one left by a killed worker must not.
    claim = claim_socket(args.socket)
    try:
        if args.engine == "fake":
            from .fake import FakeEngine

            engine = FakeEngine(args.chunk_size)
        else:
            from .supervisor import LMCacheEngine

            args.ops_path = str(args.out_dir / "ops.jsonl")
            placement = bind(args.numa_node)  # before the rank processes exist: they inherit it
            engine = LMCacheEngine(args)
            engine.setup["numa"] = placement
        return serve(engine, args.socket, args.out_dir, args.block_size)
    finally:
        os.close(claim)


if __name__ == "__main__":
    sys.exit(main())
