"""Shared paths + a couple of environment guards.

Everything in src/ imports this first so that `synth`/`similarity` from
starter/ resolve, and so KOKORO_DIR points at the kit assets regardless of
which directory a script was launched from.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER = os.path.join(ROOT, "starter")
KOKORO_DIR = os.path.join(ROOT, "kokoro_assets")
VOICES_DIR = os.path.join(KOKORO_DIR, "voices")
REFERENCE = os.path.join(ROOT, "reference")
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(RUNS, "cache")

os.environ.setdefault("KOKORO_DIR", KOKORO_DIR)
if STARTER not in sys.path:
    sys.path.insert(0, STARTER)

os.makedirs(RUNS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

SR = 24000


def quiet():
    """Kokoro/torch/spaCy are chatty; searches print thousands of lines otherwise."""
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    for name in ("kokoro", "kokoro.pipeline", "kokoro.model", "phonemizer"):
        logging.getLogger(name).setLevel(logging.ERROR)
