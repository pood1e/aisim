# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The block that tells one stored KV object from another.

The worker moves no KV data, so without it every object would hold the same bytes and a load
of the wrong object would go unnoticed. The block is the first 4 KiB of the object, in the
pool and in every store the object is copied to: a header, then bytes derived from it.
"""

from __future__ import annotations

import ctypes
import hashlib
import struct
import zlib

_MAGIC = b"AISIMKV1"
_FIELDS = struct.Struct("<8s8sIQ")  # magic, object identity, TP rank, generation
SIZE = _FIELDS.size + 4  # + CRC32 of the fields
BLOCK = 4096


def identity(name: str) -> bytes:
    """Eight bytes for an object name; LMCache's names carry model, TP rank, chunk hash and dtype."""
    return hashlib.blake2b(name.encode(), digest_size=8).digest()


def _block(header: bytes, size: int) -> bytes:
    """The header and the bytes that follow it in an object of ``size`` bytes."""
    return (header + hashlib.shake_256(header).digest(BLOCK - SIZE))[:size]


def write(address: int, size: int, name: str, rank: int, generation: int) -> bytes:
    fields = _FIELDS.pack(_MAGIC, identity(name), rank, generation)
    header = fields + struct.pack("<I", zlib.crc32(fields))
    block = _block(header, size)
    ctypes.memmove(address, block, len(block))
    return header


def read(address: int, size: int, name: str) -> bytes:
    """Return the header at ``address``; raise if it does not start an intact block of object ``name``."""
    block = ctypes.string_at(address, min(size, BLOCK))
    header, fields = block[:SIZE], block[: _FIELDS.size]
    magic, found, rank, generation = _FIELDS.unpack(fields)
    if magic != _MAGIC or struct.pack("<I", zlib.crc32(fields)) != header[_FIELDS.size :]:
        raise ValueError(f"object {name} has no intact header: it was not written by this worker, or is corrupted")
    if found != identity(name):
        raise ValueError(f"object {name} holds another object (written by TP rank {rank}, generation {generation})")
    if block != _block(header, size):
        raise ValueError(f"object {name} is corrupted in its first {len(block)} bytes, after the header")
    return header


class Headers:
    """One TP rank's saved objects: writes each one's block and checks it when the object is loaded."""

    def __init__(self, rank: int, verify: bool):
        self._rank = rank
        self._verify = verify
        self._generation = 0
        self._resident: dict[int, bytes] = {}  # the header last written at an address: one entry per pool object

    def saved(self, address: int, size: int, name: str) -> None:
        self._generation += 1
        header = write(address, size, name, self._rank, self._generation)
        if self._verify:
            self._resident[address] = header

    def loaded(self, address: int, size: int, name: str, in_pool: bool) -> None:
        header = read(address, size, name)
        # An object read from a store may be older than this process, one in the pool may not.
        if in_pool and self._resident.get(address) != header:
            raise ValueError(f"object {name} in the CPU pool is not the one last saved there")
        self._resident[address] = header
