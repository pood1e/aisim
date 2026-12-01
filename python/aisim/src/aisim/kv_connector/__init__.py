# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External KV manager worker for online runs: ``python -m aisim.kv_connector``.

The worker answers the simulated vLLM scheduler's KV-connector calls over a Unix socket. Its
``lmcache`` engine runs the real vLLM connector and LMCache, so nothing here is imported by the
rest of ``aisim``.
"""
