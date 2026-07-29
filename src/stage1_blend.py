"""Stage 1 — convex blends of the top-K stock voices, with the two halves
searched INDEPENDENTLY.

Why bother when stage 2 subsumes it? Two reasons:
  * A convex combination of stock voices is guaranteed on-manifold, so this
    stage cannot fail the intelligibility gate. It is a safe floor: whatever
    happens later, we have a candidate that is strictly better than the best
    single voice and provably clean.
  * It is the cheapest possible test of the "the two halves do different
    jobs" hypothesis. If taking timbre from one voice and prosody from
    another beats every coupled blend, the 128/128 split is real and useful,
    and stage 2 should keep them separate. That is an experiment, not an
    assumption.

    python stage1_blend.py --iters 70
"""
import argparse

import numpy as np

import paths
import driver
import evalset


def dirichlet_batch(rng, K, n, alphas=(0.3, 0.7, 1.5)):
    """Mix of sparse (near-single-voice) and dense (broad average) blends."""
    out = []
    for i in range(n):
        a = alphas[i % len(alphas)]
        out.append(rng.dirichlet(np.full(K, a)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=70)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coupled", action="store_true",
                    help="ablation: force w_timbre == w_prosody")
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default=f"{paths.RUNS}/stage1.pt")
    args = ap.parse_args()

    name = args.run or ("stage1_coupled" if args.coupled else "stage1")
    scorer, stock, space, run, ev = driver.setup(
        name, k=args.k,
        meta={"stage": 1, "coupled": args.coupled, "iters": args.iters,
              "seed": args.seed})
    rng = np.random.default_rng(args.seed)
    K = space.K
    print(f"space: K={K} voices {space.names}")
    print(f"reference ceiling (clip vs clip) = {scorer.ceiling:.4f}")

    # ---- 1. each shortlisted voice on its own, under OUR fitness
    singles = [space.theta_from_weights(np.eye(K)[i], np.eye(K)[i], temp=8.0)
               for i in range(K)]
    res = ev.evaluate(singles, tag="single")
    print("\nsingle voices under the composite fitness:")
    order = np.argsort([-f for f, _ in res])
    for i in order:
        f, p = res[i]
        print(f"  {space.names[i]:16s} fit={f:.4f}  spk={p['spk_sim']:.4f}  "
              f"acou={p['acoustic']:.3f}")
    best_single_i = int(order[0])
    best = (res[best_single_i][0], singles[best_single_i])
    print(f"-> best single: {space.names[best_single_i]} {best[0]:.4f}")

    # ---- 2. random convex blends
    print(f"\n{args.iters} random convex blends "
          f"({'coupled' if args.coupled else 'decoupled'}) ...")
    batch = []
    for wt, wp in zip(dirichlet_batch(rng, K, args.iters),
                      dirichlet_batch(rng, K, args.iters)):
        if args.coupled:
            wp = wt
        batch.append(space.theta_from_weights(wt, wp))
    res = ev.evaluate(batch, tag="dirichlet")
    for f, th in zip([r[0] for r in res], batch):
        if f > best[0]:
            best = (f, th)
    print(f"-> best after random blends: {best[0]:.4f}  "
          f"{space.describe_theta(best[1])}")

    # ---- 3. parallel pattern search on the logits.
    # All 2*(2K) coordinate moves are dispatched as ONE batch so the whole
    # worker pool stays busy; evaluating them two at a time left 5 of 7 cores
    # idle and made this loop dominate wall-clock.
    print("\ncoordinate polish (parallel pattern search) ...")
    step = 1.0
    for sweep in range(4):
        cands = []
        for j in range(2 * K):
            if args.coupled and j >= K:
                continue
            for d in (+step, -step):
                th = best[1].copy()
                th[j] += d
                if args.coupled:
                    th[K + (j % K)] = th[j]
                cands.append(th)
        res = ev.evaluate(cands, tag=f"polish{sweep}")
        fs = [r[0] for r in res]
        b = int(np.argmax(fs))
        improved = fs[b] > best[0] + 1e-5
        if improved:
            best = (fs[b], cands[b])
        print(f"  sweep {sweep} step={step:.2f} -> {best[0]:.4f}"
              f"{'' if improved else '  (no gain)'}")
        step *= 0.5

    f, th = best
    _, parts = ev.evaluate([th], tag="final")[0]
    print(f"\nFINAL stage1 fitness {f:.4f}  spk_sim={parts['spk_sim']:.4f}")
    print(f"  {space.describe_theta(th, top=6)}")
    print(f"  gates: {scorer.gates(parts['recs']) or 'ALL PASS'}")
    driver.save_tensor(th, space, args.out)
    np.save(args.out.replace(".pt", "_theta.npy"), th)
    run.write({"event": "final", "fitness": f, "spk_sim": parts["spk_sim"],
               "desc": space.describe_theta(th, top=10), "out": args.out})
    print(f"  saved {args.out}")

    driver.dump_listen(space.decode(th), f"{run.dir}/listen",
                       evalset.VAL[:3], prefix="stage1")
    print(f"  wrote listening wavs to {run.dir}/listen")
    run.close()


if __name__ == "__main__":
    main()
