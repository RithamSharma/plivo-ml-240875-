"""Does the row-broadcast actually buy generalization? A direct test.

The central design claim is that a perturbation must be applied identically to
all 510 rows, because Kokoro reads exactly one row per chunk
(`pack[len(ps)-1]`) and the hidden scorer uses sentences of unknown length.

This measures that claim instead of asserting it, without needing a second
search run. Take the delta the search found and apply it three ways:

  A  broadcast to all 510 rows            (what the search actually produces)
  B  applied ONLY to the rows the FIT sentences exercise, other rows left at
     the stage-1 blend                     (what a per-row search converges to)
  C  no delta at all — the stage-1 blend    (the floor)

Then score all three on VAL sentences, split by whether their row was seen
during fitness evaluation. If the broadcast matters, A and B agree on SEEN
rows and diverge on UNSEEN rows, with B collapsing toward C.

    python row_transfer.py
"""
import argparse

import numpy as np
import torch

import paths
import evalset
import fitness as fit
import pool
import worker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=f"{paths.RUNS}/stage1.pt",
                    help="tensor without the delta (the blend)")
    ap.add_argument("--full", default=f"{paths.RUNS}/stage2.pt",
                    help="tensor with the delta, broadcast to all rows")
    a = ap.parse_args()

    paths.quiet()
    scorer = fit.Scorer(clip_set="val")
    base = torch.load(a.base, map_location="cpu", weights_only=True).float()
    full = torch.load(a.full, map_location="cpu", weights_only=True).float()

    # rows the FIT sentences actually exercise
    worker.init_worker()
    fit_rows = set()
    for s in evalset.FIT:
        _, n_ph = worker.synth_one(s, base)
        fit_rows.add(max(n_ph - 1, 0))
    print(f"rows exercised by the {len(evalset.FIT)} FIT sentences: "
          f"{sorted(fit_rows)}")

    # variant B: delta only on the FIT rows
    partial = base.clone()
    for r in fit_rows:
        partial[r] = full[r]

    # which VAL sentences land on a seen row?
    val_rows = []
    for s in evalset.VAL:
        _, n_ph = worker.synth_one(s, base)
        val_rows.append(max(n_ph - 1, 0))
    seen = [i for i, r in enumerate(val_rows) if r in fit_rows]
    unseen = [i for i, r in enumerate(val_rows) if r not in fit_rows]
    print(f"VAL rows: {val_rows}")
    print(f"  {len(seen)} land on a row the search evaluated, "
          f"{len(unseen)} do not")
    if not unseen:
        print("!! every VAL row was seen — widen the VAL set to run this test")
        return

    names = ["A broadcast (ours)", "B FIT rows only", "C blend, no delta"]
    batches = pool.features_batch([full, partial, base], evalset.VAL)

    def fmt(v, w=10):
        return f"{'      n/a':>{w}}" if v is None else f"{v:{w}.4f}"

    print(f"\n{'variant':22s} {'all VAL':>9s} {'seen rows':>10s} "
          f"{'UNSEEN rows':>12s}   gates")
    out = {}
    for name, recs in zip(names, batches):
        E = np.stack([r["emb"] for r in recs])
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        S = E @ scorer.ref_embs.T
        sm = S[seen].mean() if seen else None
        out[name] = (S.mean(), sm, S[unseen].mean())
        print(f"{name:22s} {S.mean():9.4f} {fmt(sm)} {S[unseen].mean():12.4f}   "
              f"{', '.join(scorer.gates(recs)) or 'PASS'}")

    A, B, C = out[names[0]], out[names[1]], out[names[2]]
    print("\ninterpretation")
    if seen:
        print(f"  gain from the delta on SEEN rows:   broadcast {A[1]-C[1]:+.4f}"
              f"   FIT-rows-only {B[1]-C[1]:+.4f}")
    else:
        print("  (no VAL sentence happened to land on a FIT row — so every "
              "number below is\n   measured on sentence lengths the search "
              "never evaluated, which is the harder test)")
    print(f"  gain from the delta on UNSEEN rows: broadcast {A[2]-C[2]:+.4f}   "
          f"FIT-rows-only {B[2]-C[2]:+.4f}")
    print(f"  -> the broadcast carries {A[2]-C[2]:+.4f} of gain onto sentence "
          f"lengths the search never evaluated;")
    print(f"     a per-row search would carry {B[2]-C[2]:+.4f} there.")


if __name__ == "__main__":
    main()
