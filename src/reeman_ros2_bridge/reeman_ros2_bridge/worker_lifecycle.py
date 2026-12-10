"""Shared lifecycle utilities for REEMAN workers."""

import math
import time


def stop_workers(stop_event, workers, timeout=15.0):
    """Request shutdown and return workers still running."""
    if not math.isfinite(timeout) or timeout < 0.0:
        raise ValueError('Invalid shutdown timeout')

    stop_event.set()

    deadline = time.monotonic() + timeout

    for worker in workers:
        remaining = max(
            0.0, deadline - time.monotonic()
        )

        worker.join(timeout=remaining)

    return [
        worker for worker in workers
        if worker.is_alive()
    ]
