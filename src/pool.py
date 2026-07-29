"""Persistent process pool for candidate evaluation.

Kokoro takes several seconds to construct, so the pool is created once and
reused for a whole search. Workers are single-torch-threaded, which is what
makes N workers give ~N times the evaluations rather than fighting over the
same BLAS threads.
"""
import atexit
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import paths  # noqa: F401
import worker

_POOL = None
_NW = 0


def default_workers():
    env = os.environ.get("TTS_WORKERS")
    if env:
        return int(env)
    # 24 GB / ~1.1 GB per worker, and leave 2 cores for the driver
    return max(1, min(7, (os.cpu_count() or 4) - 2))


def get_pool(n_workers=None):
    global _POOL, _NW
    if _POOL is None:
        _NW = n_workers or default_workers()
        _POOL = ProcessPoolExecutor(max_workers=_NW,
                                    initializer=worker.init_worker)
        atexit.register(shutdown)
    return _POOL


def shutdown():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = None


def n_workers():
    return _NW or default_workers()


def _as_payload(t):
    """Tensors pickle fine, but numpy is cheaper across the pipe."""
    if isinstance(t, torch.Tensor):
        return t.detach().to(torch.float32).cpu().numpy()
    return np.asarray(t, dtype=np.float32)


def features_batch(voices, sentences, speed=1.0, n_workers=None):
    """voices: list of (510,1,256) tensors/arrays -> list of feature-record lists."""
    pool = get_pool(n_workers)
    jobs = [(_as_payload(v), sentences, speed) for v in voices]
    return list(pool.map(worker.task_features, jobs))
