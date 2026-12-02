# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded ordered process work, with watchdog checks while awaiting results."""
from collections import deque
from concurrent.futures import TimeoutError


def _await_result(future, progress):
    while True:
        if progress:
            progress()
        try:
            return future.result(timeout=0.2)
        except TimeoutError:
            if future.done(): raise


def ordered_map(executor, function, inputs, *, maximum, progress=None):
    pending = deque()
    source = iter(inputs)
    try:
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < maximum:
                try:
                    value = next(source)
                except StopIteration:
                    exhausted = True
                    break
                pending.append(executor.submit(function, value))
            if not pending:
                break
            future = pending.popleft()
            yield _await_result(future, progress)
    finally:
        for future in pending:
            future.cancel()
