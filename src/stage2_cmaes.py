"""Stage 2 — CMA-ES over the full parameterization (blend logits + broadcast
PCA deltas), warm-started from stage 1.

This is where the search leaves the convex hull of the stock voices, so it is
where the fitness function has to earn its keep: every step off the manifold
is a step toward audio that Resemblyzer likes more than a human does. The
guards are (a) the calibrated z-hinge penalties, (b) the explicit
off-manifold regularizer, whose prosody-half coefficient is 3x the timbre-half
one because prosody damage is what breaks words, and (c) the delta being
broadcast across all 510 rows so nothing can be won by exploiting the
particular rows our sentences happen to use.

Per-coordinate scaling matters: the blend logits and the PCA coefficients
have completely different natural units, so CMA-ES searches a normalized
space u where theta = theta0 + SCALE * u and every coordinate of u has unit
scale.

    python stage2_cmaes.py --gens 60 --start ../runs/stage1_theta.npy
"""
import argparse
import os

import numpy as np

import paths
import driver
import evalset
import fitness as fit


def build_scale(space, logit=1.2, c_t=0.35, c_p=0.22):
    """Prosody deltas get a smaller natural step than timbre deltas: the
    prosody half drives the duration predictor, where a large excursion
    garbles words rather than just recolouring them."""
    return np.concatenate([
        np.full(2 * space.K, logit),
        np.full(space.n_comp_t, c_t),
        np.full(space.n_comp_p, c_p),
    ])


def build_bounds(space, logit=14.0, c_t=6.0, c_p=4.0):
    """Hard cage in units of stock-voice sigma. Even with the regularizer, a
    runaway coefficient can produce non-finite audio; this makes that
    impossible rather than merely expensive."""
    hi = np.concatenate([np.full(2 * space.K, logit),
                         np.full(space.n_comp_t, c_t),
                         np.full(space.n_comp_p, c_p)])
    return -hi, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=None)
    ap.add_argument("--sigma0", type=float, default=0.55)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--start", default=f"{paths.RUNS}/stage1_theta.npy")
    ap.add_argument("--run", default="stage2")
    ap.add_argument("--out", default=f"{paths.RUNS}/stage2.pt")
    ap.add_argument("--listen_every", type=int, default=15)
    # ablation switches
    ap.add_argument("--no_timbre_delta", action="store_true")
    ap.add_argument("--no_prosody_delta", action="store_true")
    ap.add_argument("--sim_only", action="store_true",
                    help="ablation: fitness = raw Resemblyzer similarity only")
    ap.add_argument("--one_sentence", action="store_true",
                    help="ablation: fit on a single sentence")
    args = ap.parse_args()

    weights = fit.SIM_ONLY if args.sim_only else None
    sentences = evalset.FIT[:1] if args.one_sentence else evalset.FIT
    scorer, stock, space, run, ev = driver.setup(
        args.run, k=args.k, weights=weights, sentences=sentences,
        meta={"stage": 2, **vars(args)})

    scale = build_scale(space)
    lo, hi = build_bounds(space)
    if args.no_timbre_delta:
        scale[2 * space.K:2 * space.K + space.n_comp_t] = 0.0
    if args.no_prosody_delta:
        scale[2 * space.K + space.n_comp_t:] = 0.0

    if os.path.exists(args.start):
        theta0 = np.load(args.start)
        print(f"warm start from {args.start}")
    else:
        theta0 = space.theta0(anchor=space.names[0])
        print("cold start from best single voice")

    f0, p0 = ev.evaluate([theta0], tag="start")[0]
    print(f"start: fitness={f0:.4f} spk_sim={p0['spk_sim']:.4f}")
    print(f"space dim={space.dim}  ceiling={scorer.ceiling:.4f}")

    from cmaes import CMAES
    es = CMAES(np.zeros(space.dim), sigma0=args.sigma0,
               popsize=args.popsize, seed=args.seed,
               bounds=((lo - theta0) / np.maximum(scale, 1e-9),
                       (hi - theta0) / np.maximum(scale, 1e-9)))
    print(f"CMA-ES popsize={es.lam} mu={es.mu} on {es.n} params, "
          f"{pool_workers()} workers")

    best_f, best_th = f0, theta0.copy()
    hist = []
    for g in range(1, args.gens + 1):
        U = es.ask()
        thetas = [theta0 + scale * u for u in U]
        res = ev.evaluate(thetas, tag=f"gen{g}")
        fs = [r[0] for r in res]
        es.tell(fs)
        b = int(np.argmax(fs))
        if fs[b] > best_f:
            best_f, best_th = fs[b], thetas[b].copy()
        parts = res[b][1]
        hist.append(best_f)
        print(f"gen {g:3d}  best={fs[b]:.4f} (run best {best_f:.4f})  "
              f"spk={parts['spk_sim']:.4f} acou={parts['acoustic']:.3f} "
              f"penQ={parts['pen_quality']:.3f} penI={parts['pen_intl']:.3f} "
              f"reg={parts['reg']:.3f}  sigma={es.sigma:.3f}")
        run.write({"event": "gen", "gen": g, "best_gen": fs[b],
                   "best_run": best_f, "sigma": es.sigma,
                   "mean_fit": float(np.mean(fs))})
        if args.listen_every and g % args.listen_every == 0:
            driver.dump_listen(space.decode(best_th), f"{run.dir}/listen",
                               evalset.VAL[:2], prefix=f"gen{g}")
            print(f"   -> wrote listening wavs (gen {g})")

    _, parts = ev.evaluate([best_th], tag="final")[0]
    print(f"\nFINAL stage2 fitness {best_f:.4f}  spk_sim={parts['spk_sim']:.4f}")
    print(f"  {space.describe_theta(best_th, top=6)}")
    gates = scorer.gates(parts["recs"])
    print(f"  gates: {gates or 'ALL PASS'}")
    driver.save_tensor(best_th, space, args.out)
    np.save(args.out.replace(".pt", "_theta.npy"), best_th)
    run.write({"event": "final", "fitness": best_f,
               "spk_sim": parts["spk_sim"], "gates": gates,
               "desc": space.describe_theta(best_th, top=10),
               "out": args.out, "n_synth": ev.n_synth})
    driver.dump_listen(space.decode(best_th), f"{run.dir}/listen",
                       evalset.VAL[:3], prefix="final")
    print(f"  saved {args.out} ({ev.n_synth} synths total)")
    run.close()


def pool_workers():
    import pool
    return pool.default_workers()


if __name__ == "__main__":
    main()
