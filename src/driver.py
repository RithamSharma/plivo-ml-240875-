"""Shared search plumbing: parameter vector -> tensor -> audio -> fitness,
with caching, JSONL run logging and listening dumps.

Keeping this separate means stage1/stage2/stage3 differ only in their search
strategy, and every run is logged in the same format so RUNLOG.md and
SUMMARY.html can be generated from the logs rather than from memory.
"""
import json
import os
import time

import numpy as np
import torch

import paths
import evalset
import fitness as fit
import pool
import voicespace as vs


# Top-K shortlist for the blend basis. Chosen from the FIT-side ranking ONLY
# (`calibrate.py`'s `fit` column) — picking it from the held-out column would
# leak the validation set into the search space and make every number after
# this point optimistic.
def top_k_names(cal, k=10):
    return [n for _, _, n in cal["rank"][:k]]


class Run:
    """A single search run: directory, JSONL log, best-so-far bookkeeping."""

    def __init__(self, name, meta=None):
        self.name = name
        self.dir = os.path.join(paths.RUNS, name)
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(os.path.join(self.dir, "listen"), exist_ok=True)
        self.log_path = os.path.join(self.dir, "log.jsonl")
        self.t0 = time.time()
        self.n_eval = 0
        self.best = (-1e9, None, None)
        self._fh = open(self.log_path, "a")
        if meta:
            self.write({"event": "meta", **meta})

    def write(self, rec):
        rec.setdefault("t", round(time.time() - self.t0, 2))
        self._fh.write(json.dumps(rec, default=_json_default) + "\n")
        self._fh.flush()

    def close(self):
        self._fh.close()


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Evaluator:
    """theta -> fitness, batched over the process pool, with a memo cache."""

    def __init__(self, space, scorer, sentences=None, run=None, workers=None):
        self.space = space
        self.scorer = scorer
        self.sentences = sentences or evalset.FIT
        self.run = run
        self.workers = workers
        self.cache = {}
        self.n_synth = 0

    def _key(self, theta):
        return np.asarray(theta, dtype=np.float32).tobytes()

    def evaluate(self, thetas, tag=""):
        """Returns list of (fitness, parts). Order matches `thetas`."""
        thetas = [np.asarray(t, dtype=np.float64) for t in thetas]
        todo, todo_idx = [], []
        out = [None] * len(thetas)
        for i, th in enumerate(thetas):
            k = self._key(th)
            if k in self.cache:
                out[i] = self.cache[k]
            else:
                todo.append(th)
                todo_idx.append(i)

        if todo:
            tensors = [self.space.decode(th, as_tensor=False) for th in todo]
            batches = pool.features_batch(tensors, self.sentences,
                                          n_workers=self.workers)
            self.n_synth += len(todo) * len(self.sentences)
            for i, th, recs in zip(todo_idx, todo, batches):
                f, parts = self.scorer.score(recs, self.space.delta_norms(th))
                parts["recs"] = recs
                self.cache[self._key(th)] = (f, parts)
                out[i] = (f, parts)

        if self.run is not None:
            for th, (f, parts) in zip(thetas, out):
                self.run.n_eval += 1
                self.run.write({
                    "event": "eval", "tag": tag, "i": self.run.n_eval,
                    "fitness": f,
                    **{k: v for k, v in parts.items() if k != "recs"},
                    "theta": np.asarray(th, dtype=np.float32).round(4).tolist(),
                })
                if f > self.run.best[0]:
                    self.run.best = (f, np.array(th), parts)
                    self.run.write({"event": "best", "fitness": f,
                                    "desc": self.space.describe_theta(th)})
        return out


# --------------------------------------------------------------- utilities


def save_tensor(theta_or_tensor, space, path):
    t = (theta_or_tensor if isinstance(theta_or_tensor, torch.Tensor)
         else space.decode(theta_or_tensor))
    t = t.detach().to(torch.float32).cpu()
    assert t.shape == (510, 1, 256), f"bad shape {tuple(t.shape)}"
    assert torch.isfinite(t).all(), "non-finite values in tensor"
    torch.save(t, path)
    return path


def dump_listen(voice, out_dir, sentences=None, prefix="cand", speed=1.0):
    """Write wavs for the human listening checkpoints."""
    import soundfile as sf
    import worker
    os.makedirs(out_dir, exist_ok=True)
    sentences = sentences or evalset.VAL[:3]
    written = []
    for i, s in enumerate(sentences):
        wav, _ = worker.synth_one(s, voice, speed)
        p = os.path.join(out_dir, f"{prefix}_{i+1}.wav")
        sf.write(p, wav, paths.SR)
        written.append(p)
    return written


def setup(run_name, k=10, weights=None, sentences=None, meta=None,
          clip_set="fit", workers=None):
    """Standard boilerplate every stage needs."""
    paths.quiet()
    scorer = fit.Scorer(clip_set=clip_set, weights=weights)
    stock = vs.load_stock()
    names = top_k_names(scorer.cal, k)
    space = vs.VoiceSpace(stock, names)
    run = Run(run_name, meta={**(meta or {}), "top_k": names,
                              "weights": fit.asdict(scorer.w),
                              "sentences": sentences or evalset.FIT,
                              "clip_set": clip_set,
                              "space_dim": space.dim})
    ev = Evaluator(space, scorer, sentences, run, workers)
    return scorer, stock, space, run, ev
