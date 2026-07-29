"""Per-process synthesis + feature extraction.

One fitness evaluation is ~4 Kokoro synthesis calls, each ~1 s of CPU. That
is the entire cost of the assignment, so it is worth parallelizing properly:
each worker process holds its own frozen Kokoro pipeline and Resemblyzer
encoder, pinned to a single torch thread so N workers actually use N cores.

Workers return raw FEATURES (per-sentence speaker embedding + acoustic
descriptors), never a fitness scalar. That separation matters: it lets the
driver re-weight the fitness function, or run a "similarity only" ablation,
over already-computed results without re-synthesizing anything.
"""
import os

import numpy as np

import paths  # noqa: F401  (sets KOKORO_DIR and sys.path)
import audio_metrics as am

_PIPE = None
_ENC = None


def init_worker(threads=1):
    """Called once per process. Loads the frozen model + encoder."""
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    import torch
    torch.set_num_threads(threads)
    paths.quiet()
    global _PIPE, _ENC
    import synth
    from resemblyzer import VoiceEncoder
    _PIPE = synth.get_pipeline()
    _PIPE.model.eval()
    _ENC = VoiceEncoder("cpu", verbose=False)
    return True


def _ensure():
    if _PIPE is None:
        init_worker()


def synth_one(text, voice, speed=1.0):
    """Synthesize one sentence. Returns (wav float32 24k, total phoneme count).

    Mirrors starter/synth.py's `synthesize` but also reports the phoneme
    count, which is what selects the tensor row (`pack[len(ps)-1]`) — we log
    it to prove our sentence set actually exercises a spread of rows.
    """
    _ensure()
    import torch
    v = voice if isinstance(voice, torch.Tensor) else torch.as_tensor(voice)
    v = v.detach().to(torch.float32).cpu()
    chunks, n_ph = [], 0
    for r in _PIPE(text, voice=v, speed=speed):
        if r.audio is None:
            continue
        chunks.append(r.audio if isinstance(r.audio, torch.Tensor)
                      else torch.as_tensor(r.audio))
        n_ph += len(r.phonemes or "")
    if not chunks:
        return np.zeros(0, dtype=np.float32), 0
    wav = torch.cat(chunks).detach().cpu().numpy().astype(np.float32)
    return wav, n_ph


def embed(wav, sr=am.SR):
    _ensure()
    from resemblyzer import preprocess_wav
    if len(wav) < sr // 4:
        return np.zeros(256, dtype=np.float32)
    try:
        return _ENC.embed_utterance(preprocess_wav(wav, source_sr=sr)).astype(np.float32)
    except Exception:
        # preprocess_wav's VAD can reject audio that is pure noise/silence.
        # That is itself a signal: a zero embedding scores ~0 similarity.
        return np.zeros(256, dtype=np.float32)


def features_for(voice, sentences, speed=1.0, want_wav=False):
    """Full feature record for one candidate tensor over several sentences."""
    _ensure()
    recs = []
    for text in sentences:
        wav, n_ph = synth_one(text, voice, speed)
        rec = am.describe(wav, n_phonemes=n_ph)
        rec["emb"] = embed(wav)
        rec["n_phonemes"] = int(n_ph)
        rec["row"] = int(max(n_ph - 1, 0))
        rec["text"] = text
        if want_wav:
            rec["wav"] = wav
        recs.append(rec)
    return recs


def features_for_files(files):
    """Same descriptors for real recordings (the reference clips)."""
    _ensure()
    import soundfile as sf
    from resemblyzer import preprocess_wav
    recs = []
    for f in files:
        wav, sr = sf.read(f, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != am.SR:
            # reference material is already 24 kHz; guard anyway
            import numpy as _np
            idx = _np.linspace(0, len(wav) - 1, int(len(wav) * am.SR / sr))
            wav = _np.interp(idx, _np.arange(len(wav)), wav).astype(_np.float32)
        rec = am.describe(wav)
        rec["emb"] = _ENC.embed_utterance(
            preprocess_wav(wav, source_sr=am.SR)).astype(np.float32)
        rec["path"] = f
        recs.append(rec)
    return recs


# ---- pool entry points (must be top-level for pickling under spawn) -------


def task_features(job):
    voice, sentences, speed = job
    recs = features_for(voice, sentences, speed)
    for r in recs:
        r.pop("wav", None)
    return recs
