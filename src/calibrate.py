"""One-off calibration pass. Everything downstream reads its cache.

Produces:
  1. Reference-clip features (embeddings + acoustic descriptors), split into
     the FIT clips the search may use and the VAL clips it may not.
  2. Features for all 54 stock voices over the FIT and VAL sentences. That
     gives (a) a far more reliable voice ranking than blend.py's single
     sentence, and (b) the "stock-voice manifold": the distribution of every
     acoustic metric over 54 voices that are, by construction, clean and
     intelligible.

(b) is what lets the fitness function penalize degradation without any
hand-tuned magic numbers: a candidate is penalized for each metric on which
it falls outside the range real Kokoro voices occupy, in the bad direction.

    python calibrate.py
"""
import argparse
import pickle
import time

import numpy as np

import paths
import audio_metrics as am
import evalset
import pool
import worker

CACHE_FILE = f"{paths.CACHE}/calibration.pkl"


def robust_stats(values):
    """Median + a robust sigma. Robust because a couple of the 54 stock
    voices are outliers (whispery/character voices) and we do not want them
    inflating the tolerance band."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return 0.0, 1.0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    sd = 1.4826 * mad
    if sd <= 0:
        sd = float(v.std())
    # floor so metrics that are ~always zero (clipping, DC) cannot produce
    # astronomical z-scores from numerical dust
    floor = max(1e-6, 0.02 * abs(med))
    return med, max(sd, floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=CACHE_FILE)
    args = ap.parse_args()

    t0 = time.time()
    paths.quiet()
    sentences = evalset.FIT + evalset.VAL

    print(">> reference clips ...")
    worker.init_worker()
    ref = worker.features_for_files(evalset.all_clips())
    ref_by_name = {r["path"].split("/")[-1]: r for r in ref}
    fit_embs = np.stack([ref_by_name[n]["emb"] for n in evalset.FIT_CLIPS])
    val_embs = np.stack([ref_by_name[n]["emb"] for n in evalset.VAL_CLIPS])
    all_embs = np.stack([r["emb"] for r in ref])
    print(f"   {len(ref)} clips; fit={len(fit_embs)} val={len(val_embs)}")
    print(f"   target medF0={np.median([r['spk_f0_med'] for r in ref]):.1f}Hz  "
          f"iqr={np.median([r['spk_f0_iqr'] for r in ref]):.1f}  "
          f"tilt={np.median([r['spk_tilt'] for r in ref]):.2f}")
    # inter-clip agreement: the ceiling any synthetic voice could hope for
    C = all_embs @ all_embs.T
    iu = np.triu_indices(len(all_embs), 1)
    print(f"   reference self-similarity (clip vs clip): mean={C[iu].mean():.4f} "
          f"min={C[iu].min():.4f}  <- practical ceiling")

    print(f">> 54 stock voices x {len(sentences)} sentences on "
          f"{pool.default_workers() if args.workers is None else args.workers} workers ...")
    import voicespace
    stock = voicespace.load_stock()
    names = sorted(stock)
    feats = pool.features_batch([stock[n] for n in names], sentences,
                                n_workers=args.workers)
    stock_feats = dict(zip(names, feats))
    print(f"   done in {time.time()-t0:.0f}s")

    # ---- multi-sentence ranking against the FIT clips
    n_fit = len(evalset.FIT)
    rank = []
    for n in names:
        recs = stock_feats[n]
        e_fit = np.stack([r["emb"] for r in recs[:n_fit]])
        e_val = np.stack([r["emb"] for r in recs[n_fit:]])
        rank.append((float((e_fit @ fit_embs.T).mean()),
                     float((e_val @ val_embs.T).mean()), n))
    rank.sort(reverse=True)
    print("\n   top 12 by FIT-sentence/FIT-clip similarity "
          "(val = VAL-sentence/VAL-clip, the honest number):")
    print(f"     {'voice':16s} {'fit':>7s} {'val':>7s}")
    for f, v, n in rank[:12]:
        print(f"     {n:16s} {f:7.4f} {v:7.4f}")

    # ---- the stock-voice manifold: per-metric robust stats
    stats = {}
    for k in am.SCALAR_KEYS:
        vals = [r[k] for recs in feats for r in recs]
        stats[k] = robust_stats(vals)
    print("\n   stock-voice manifold (median +/- robust sigma):")
    for k in am.SCALAR_KEYS:
        m, s = stats[k]
        print(f"     {k:20s} {m:10.4f} +/- {s:8.4f}")

    rows = sorted({r["row"] for recs in feats for r in recs})
    print(f"\n   tensor rows exercised by the sentence set: {rows}")

    blob = dict(
        ref=ref, ref_by_name=ref_by_name,
        fit_embs=fit_embs, val_embs=val_embs, all_embs=all_embs,
        stock_feats=stock_feats, stats=stats, rank=rank,
        sentences=sentences, n_fit=n_fit, rows=rows,
        ref_ceiling=float(C[iu].mean()),
    )
    with open(args.out, "wb") as fh:
        pickle.dump(blob, fh)
    print(f"\n>> wrote {args.out}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
