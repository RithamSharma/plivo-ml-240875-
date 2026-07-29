"""Pre-submission check: does the deliverable actually work?

Validates `voice.pt` the way the grader will use it — loaded and passed
straight to the UNMODIFIED `starter/synth.py` — plus the presence of every
required file. Run this last.

    python verify_submission.py
"""
import os
import sys

import numpy as np
import torch

import paths

REQUIRED = ["voice.pt", "RUNLOG.md", "NOTES.md", "SUMMARY.html"]
PROBE = [
    "A sentence that appears nowhere in the search or the reference material.",
    "Short one.",
    "Would you mind confirming the address on file, including the postcode, "
    "so that I can make sure the replacement unit goes to the right place?",
]


def main():
    ok = True
    print("-- files --")
    for f in REQUIRED:
        p = os.path.join(paths.ROOT, f)
        e = os.path.exists(p)
        ok &= e
        print(f"  {'OK  ' if e else 'MISS'} {f}"
              f"{f'  ({os.path.getsize(p)/1024:.0f} KB)' if e else ''}")
    src = [f for f in os.listdir(os.path.dirname(os.path.abspath(__file__)))
           if f.endswith(".py")]
    print(f"  OK   src/ ({len(src)} python files)")

    vp = os.path.join(paths.ROOT, "voice.pt")
    if not os.path.exists(vp):
        print("\nno voice.pt — nothing further to check")
        return 1

    print("\n-- voice.pt --")
    v = torch.load(vp, map_location="cpu", weights_only=True)
    ref = torch.load(os.path.join(paths.VOICES_DIR, "af_heart.pt"),
                     map_location="cpu", weights_only=True)
    checks = [
        ("is a tensor", isinstance(v, torch.Tensor)),
        (f"shape == stock {tuple(ref.shape)}", tuple(v.shape) == tuple(ref.shape)),
        ("dtype float32", v.dtype == torch.float32),
        ("all finite", bool(torch.isfinite(v).all())),
        ("magnitude sane vs stock",
         0.2 < float(v.norm()) / float(ref.norm()) < 5.0),
    ]
    for name, res in checks:
        ok &= res
        print(f"  {'OK  ' if res else 'FAIL'} {name}")
    print(f"       ||voice|| = {float(v.norm()):.2f}  "
          f"(af_heart {float(ref.norm()):.2f})")

    print("\n-- synthesis through the UNMODIFIED starter/synth.py --")
    paths.quiet()
    import synth
    for text in PROBE:
        wav = synth.synthesize(text, vp)
        dur = len(wav) / synth.SR
        words = len(text.split())
        wpm = words / dur * 60
        # The wpm band only means anything once there are enough words for
        # leading/trailing silence not to dominate; a 2-word utterance reads
        # as "slow" no matter how it is spoken.
        rate_ok = (90 < wpm < 320) if words >= 5 else True
        good = (dur > 0.3 and np.isfinite(wav).all()
                and float(np.abs(wav).max()) <= 1.0 and rate_ok)
        ok &= good
        print(f"  {'OK  ' if good else 'FAIL'} {dur:5.2f}s  {wpm:5.0f} wpm  "
              f"peak={np.abs(wav).max():.3f}  \"{text[:44]}...\"")

    print(f"\n{'ALL CHECKS PASS' if ok else 'SOMETHING FAILED — do not submit'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
