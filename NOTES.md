# NOTES

**Fitness.** `spk_sim` (mean Resemblyzer cosine to 5 fit-split reference clips over
4 sentences) `+ 0.06·acoustic_match` (long-term spectrum shape, F0 level, F0 range)
`− 0.04·quality_hinges − 0.06·intelligibility_hinges − 0.004‖Δ_timbre‖² − 0.012‖Δ_prosody‖²`,
where each hinge is `max(0, z−2)²` against the distribution of that metric across
all 54 stock voices — audio that is, by construction, clean and intelligible — so
the penalty scale is calibrated rather than hand-tuned, and fires on 0/54 clean
voices at the median. I set the non-similarity weights from evidence, not taste:
regressing each term against held-out score over the 54 stock voices showed
`spk_sim` predicts it at r = 0.930 while `acoustic` adds only +0.004 on top, so I
cut that weight from my initial guess of 0.30 to 0.06, dropped spectral tilt and
speaking-rate matching as measured noise, and demoted self-consistency (r = −0.10)
from a reward to a gate.

**Best result.** Searching 38 parameters — independent convex blends of the top-10
stock voices for the two 128-dim halves, plus PCA-basis deltas broadcast identically
across all 510 rows — with CMA-ES reached **0.6791 held-out speaker similarity**
(10 unseen sentences × 3 unseen reference recordings) against a **0.5975** oracle
best-single-stock-voice baseline: **+0.0816**, which is 173× the 0.0005 run-to-run
noise floor, with every intelligibility gate passing and a listener confirming every
word was clean. Two design choices carried it: decoupling the halves was worth +0.057
(the coupled ablation actually scores *below* the stock baseline held-out, 0.5662 —
it overfits), and broadcasting the delta across all rows carried +0.0676 of the gain
onto sentence lengths the search never evaluated, where the same delta applied only
to the evaluated rows carried +0.0005 — nothing, which is exactly what a per-row
`randn_like` search would have achieved.

**Where and why it plateaued.** The honest ceiling is 0.8592, not 1.0 — that is how
well two real recordings of this speaker agree under Resemblyzer — so the reachable
headroom was 0.26 and the search closed 31% of it, then flattened. It is not a
search-signal failure (fit-side similarity predicts held-out similarity at r = 0.930)
and not insufficient optimization (the delta stayed at ~1σ of real inter-speaker
variation, well inside its cage, because the penalties correctly refused to buy
similarity with audio quality). It plateaued because Kokoro's 256-dim style space
spans only its own training speakers: the target is Indian-accented English, Kokoro
has no Indian-English voice, and the listener heard only a *partial* accent match —
a style tensor re-weights phonetic detail the frozen decoder already learned and
cannot add detail that was never there, so past this point extra cosine is only
purchasable by leaving the manifold and trading away the words.
