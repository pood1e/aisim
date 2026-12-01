# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU pools mapped by the worker itself (Linux): a virtual one and a real one on hugepages."""

from __future__ import annotations

import ctypes
import mmap
import os
import random
from pathlib import Path

SMALL_PAGE = 4096
HUGE_PAGE = 2 << 20
_HUGE_POOL = Path("/sys/kernel/mm/hugepages/hugepages-2048kB")

# CPython builds against old headers lack these constants and os.memfd_create.
_MAP_FIXED = 0x10
_MAP_NORESERVE = 0x4000
_MAP_HUGE_2MB = 0x40000 | (21 << 26)  # MAP_HUGETLB with the 2 MiB size
_MFD_CLOEXEC = 1
_MFD_HUGE_2MB = 0x4 | (21 << 26)  # MFD_HUGETLB with the 2 MiB size
_RW = mmap.PROT_READ | mmap.PROT_WRITE
_ANONYMOUS = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, *[ctypes.c_int] * 3, ctypes.c_long]


def _mmap(address: int | None, length: int, prot: int, flags: int, fd: int, what: str) -> int:
    mapped = _libc.mmap(address, length, prot, flags, fd, 0)
    if mapped == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), f"cannot map {what} ({length} bytes): {os.strerror(ctypes.get_errno())}")
    return mapped


def _need_hugepages(count: int) -> None:
    # Checked before mapping: the kernel's own failure is a bare ENOMEM.
    if not _HUGE_POOL.exists():
        raise OSError("use_hugepages is set but this host has no 2 MiB hugepage pool")
    # Pages another mapping has reserved (another TP rank's pool, for one) are still counted as free.
    free = int((_HUGE_POOL / "free_hugepages").read_text()) - int((_HUGE_POOL / "resv_hugepages").read_text())
    if free < count:
        raise OSError(f"use_hugepages is set but the pool needs {count} free 2 MiB hugepages and the host has {free}")


def map_virtual(size: int, object_bytes: int, hugepages: bool = False) -> int:
    """Map a pool of ``size`` bytes for fixed objects of ``object_bytes`` and return its address.

    Every object gets a private first page, whose first 4 KiB identify it, and shares the rest
    (one body) with every other object. Past its first 4 KiB every object holds the same random
    bytes. The pool is contiguous and ordinary to its users: NIXL registers and reads it like
    any buffer. It costs the body once plus one page per object that was ever written: 4 KiB,
    or 2 MiB with ``hugepages``, where all of them are in use from the start. The mapping lives
    until the process exits.
    """
    page = HUGE_PAGE if hugepages else SMALL_PAGE
    objects, body = size // object_bytes, object_bytes - page
    if size % object_bytes or object_bytes % page or body <= 0:
        raise ValueError(
            f"a virtual pool of {size} bytes needs objects of a fixed size that is a multiple of its {page}-byte "
            f"page and larger than one page, not {object_bytes} bytes: this LMCache configuration needs --real-pool"
        )
    # Header and body mappings alternate, so the kernel cannot merge them.
    if (limit := int(Path("/proc/sys/vm/max_map_count").read_text())) < 2 * objects + 4096:
        raise OSError(f"a virtual pool of {objects} objects needs {2 * objects} mappings; vm.max_map_count is {limit}")
    if hugepages:
        _need_hugepages(objects + body // HUGE_PAGE)

    fd = _libc.memfd_create(b"aisim-kv-pool", _MFD_CLOEXEC | (_MFD_HUGE_2MB if hugepages else 0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    # The same bytes in every run: an object read back from a store writes them again.
    fill = random.Random(0).randbytes(object_bytes - SMALL_PAGE)
    try:
        os.ftruncate(fd, body)
        # Reserved first so that the fixed mappings below cannot land on anything else.
        reserved = _mmap(None, size + page, 0, _ANONYMOUS | _MAP_NORESERVE, -1, "the pool's address space")
        base = -(-reserved // page) * page
        huge = _MAP_HUGE_2MB if hugepages else 0
        for start in range(base, base + size, object_bytes):
            _mmap(start, page, _RW, _ANONYMOUS | _MAP_FIXED | huge, -1, "an object's header page")
            _mmap(start + page, body, _RW, mmap.MAP_SHARED | _MAP_FIXED, fd, "the shared object body")
            ctypes.memmove(start + SMALL_PAGE, fill, page - SMALL_PAGE)  # the rest of a header hugepage
    finally:
        os.close(fd)
    ctypes.memmove(base + page, fill[page - SMALL_PAGE :], body)
    return base


def map_hugepages(size: int) -> int:
    """Map ``size`` real bytes on 2 MiB hugepages and return the address."""
    if size % HUGE_PAGE:
        raise ValueError(f"a hugepage pool must be a multiple of 2 MiB, not {size} bytes")
    _need_hugepages(size // HUGE_PAGE)
    return _mmap(None, size, _RW, _ANONYMOUS | _MAP_HUGE_2MB, -1, "the hugepage pool")
