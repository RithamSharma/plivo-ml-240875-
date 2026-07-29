"""How much of a score difference is real?

Kokoro's vocoder injects noise at synthesis time, so the same style tensor
does not produce the same waveform twice. That sets a floor on what any score
difference can mean, and it also justifies a search-design choice: with a noisy
objective, the skeleton's strict `if f > best_f: accept` hill-climb latches onto
lucky samples, whereas CMA-ES's rank-based recombination over a population
averages the noise out.

    python repeatability.py --candidate ../runs/stage2.pt --reps 3
"""
import argparse

import numpy as np
import torch

import paths
import evalset
import fitness as fit
import pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=f"{paths.RUNS}/stage2.pt")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gain", type=float, default=None,
                    help="a measured gain to express in units of this noise")
    args = ap.parse_args()

    paths.quiet()
    sc = fit.Scorer(clip_set="val")
    v = torch.load(args.candidate, map_location="cpu", weights_only=True)

    per_utt, totals = [], []
    for rep in range(args.reps):
        recs = pool.features_batch([v], evalset.VAL)[0]
        E = np.stack([r["emb"] for r in recs])
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        S = E @ sc.ref_embs.T
        per_utt.append(S.mean(axis=1))
        totals.append(float(S.mean()))
        print(f"  repeat {rep+1}: held-out = {totals[-1]:.4f}")

    a = np.array(totals)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    print(f"\nsame tensor, {args.reps} independent synthesis runs of the "
          f"{len(evalset.VAL)}-sentence VAL set:")
    print(f"  mean {a.mean():.4f}   std {sd:.4f}   range {a.max()-a.min():.4f}")
    pu = np.stack(per_utt)
    print(f"  per-sentence std (averaged over sentences): "
          f"{pu.std(axis=0, ddof=1).mean():.4f}")
    print(f"  -> averaging over {len(evalset.VAL)} sentences is what makes the "
          f"aggregate stable")
    if args.gain:
        print(f"\nreported gain {args.gain:+.4f} = "
              f"{args.gain/max(sd,1e-6):.0f}x this noise floor")


if __name__ == "__main__":
    main()
