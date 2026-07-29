"""Stage 3 (the brief's "stretch") — gradient descent on the style tensor
through the frozen Kokoro model.

The model is frozen; only a single broadcast 256-dim delta is optimized, added
identically to all 510 rows for exactly the same generalization reason as in
stage 2. The objective is differentiable end to end because
`torch_encoder.TorchEncoder` rebuilds Resemblyzer's numpy front-end in torch
(verified to cosine 0.99999 against the official encoder) and
`kokoro_grad.forward_grad` re-implements Kokoro's `@torch.no_grad()` forward.

    loss = mean_sentences [ 1 - cos(embed(audio), target) ]
         + w_ltas * |LTAS(audio) - LTAS(target)|
         + reg on the delta, per half

Because gradient descent optimizes the embedding directly it is the single
easiest way to produce exactly the failure the brief warns about, so the
selection rule is NOT the loss: every few steps the candidate is scored with
the same composite fitness (and the same gates) used everywhere else, and only
a step that improves THAT is kept.

    python stage3_grad.py --start ../runs/stage2.pt --steps 40
    python stage3_grad.py --grad_report      # just measure the per-half gradients
"""
import argparse
import os

import numpy as np
import torch

import paths
import driver
import evalset
import fitness as fit
import kokoro_grad as kg
import worker
from torch_encoder import TorchEncoder


def ltas_torch(audio24, tenc):
    """Long-term average log-mel spectrum, level-removed, in the encoder's own
    mel domain so target and candidate are strictly comparable."""
    x = tenc.resample(audio24)
    x = tenc.normalize_volume(x)
    m = tenc.mel(x)
    l = torch.log(m.mean(dim=0) + 1e-10)
    return l - l.mean()


def target_ltas(tenc):
    import soundfile as sf
    acc = []
    for f in evalset.clip_paths("fit"):
        w, sr = sf.read(f, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        with torch.no_grad():
            acc.append(ltas_torch(torch.from_numpy(w), tenc))
    return torch.stack(acc).mean(dim=0)


def project_sigma(d, space):
    """Express a raw 256-dim delta in stock-voice-sigma units, so its size is
    directly comparable to stage 2's regularizer and RUNLOG numbers."""
    ct, *_ = np.linalg.lstsq(space.B_t, d[:128], rcond=None)
    cp, *_ = np.linalg.lstsq(space.B_p, d[128:], rcond=None)
    nt = float(np.sqrt((ct ** 2).sum() / max(len(ct), 1)))
    npp = float(np.sqrt((cp ** 2).sum() / max(len(cp), 1)))
    return nt, npp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=f"{paths.RUNS}/stage2.pt")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--w_ltas", type=float, default=0.5)
    ap.add_argument("--reg_t", type=float, default=0.02)
    ap.add_argument("--reg_p", type=float, default=0.10)
    ap.add_argument("--halves", choices=["both", "timbre", "prosody"],
                    default="both")
    ap.add_argument("--check_every", type=int, default=5)
    ap.add_argument("--run", default="stage3")
    ap.add_argument("--out", default=f"{paths.RUNS}/stage3.pt")
    ap.add_argument("--grad_report", action="store_true")
    args = ap.parse_args()

    paths.quiet()
    scorer = fit.Scorer(clip_set="fit")
    import voicespace as vs
    space = vs.VoiceSpace(vs.load_stock(), driver.top_k_names(scorer.cal, 10))

    pipe, model = kg.get_model()
    tenc = TorchEncoder()
    target = torch.from_numpy(
        scorer.ref_embs.mean(axis=0) /
        (np.linalg.norm(scorer.ref_embs.mean(axis=0)) + 1e-9)).float()
    t_ltas = target_ltas(tenc)

    V0 = torch.load(args.start, map_location="cpu", weights_only=True).float()
    print(f"base: {args.start}  shape={tuple(V0.shape)}")

    # phonemize once: fixes the row each sentence reads
    sent_ps = []
    for s in evalset.FIT:
        chunks = kg.phonemize(pipe, s)
        for ps in chunks:
            sent_ps.append((s, ps, len(ps) - 1))
    print("rows exercised: " + ", ".join(str(r) for _, _, r in sent_ps))

    # ---- the hint-(b) measurement: which half can gradients even reach?
    print("\n-- per-half gradient magnitudes (loss = 1 - cos(emb, target)) --")
    print(f"{'sentence':10s} {'|g_timbre|':>12s} {'|g_prosody|':>12s} {'ratio':>8s}")
    reports = []
    for s, ps, row in sent_ps:
        r = kg.grad_split_report(model, ps, V0[row], target, tenc)
        reports.append(r)
        print(f"{s[:10]:10s} {r['g_timbre']:12.5f} {r['g_prosody']:12.5f} "
              f"{r['ratio']:8.2f}")
    mean_ratio = float(np.mean([r["ratio"] for r in reports]))
    print(f"mean |g_timbre|/|g_prosody| = {mean_ratio:.2f}")
    print("  (prosody-half gradients survive only via F0_conv/N_conv; the "
          "duration path and the\n   harmonic excitation are both inside "
          "torch.no_grad() blocks — see kokoro_grad.py)")
    if args.grad_report:
        return

    run = driver.Run(args.run, meta={"stage": 3, **vars(args),
                                     "grad_ratio": mean_ratio,
                                     "clone_cosine": 0.99999})

    # ---- baseline composite score of the starting tensor
    def composite(tensor):
        recs = worker.features_for(tensor, evalset.FIT)
        d = (tensor[:, 0, :].mean(dim=0) - V0[:, 0, :].mean(dim=0)).numpy()
        f, parts = scorer.score(recs, project_sigma(d, space))
        parts["gates"] = scorer.gates(recs)
        return f, parts

    worker.init_worker()
    best_f, best_parts = composite(V0)
    print(f"\nstart composite fitness = {best_f:.4f} "
          f"(spk={best_parts['spk_sim']:.4f})")
    best_d = np.zeros(256, dtype=np.float32)

    mask = torch.ones(256)
    if args.halves == "timbre":
        mask[128:] = 0
    elif args.halves == "prosody":
        mask[:128] = 0

    delta = torch.zeros(256, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=args.lr)

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        d_eff = delta * mask
        tot_spk, tot_ltas = 0.0, 0.0
        for s, ps, row in sent_ps:
            ref_s = V0[row] + d_eff          # (1,256) + (256,) -> (1,256)
            audio, _ = kg.forward_grad(model, ps, ref_s)
            emb = tenc.embed(audio)
            tot_spk = tot_spk + (1.0 - torch.dot(emb, target))
            tot_ltas = tot_ltas + (ltas_torch(audio, tenc) - t_ltas).abs().mean()
        n = len(sent_ps)
        reg = (args.reg_t * (d_eff[:128] ** 2).sum()
               + args.reg_p * (d_eff[128:] ** 2).sum())
        loss = tot_spk / n + args.w_ltas * tot_ltas / n + reg
        loss.backward()
        gn = float(delta.grad.norm())
        opt.step()
        print(f"step {step:3d}  loss={float(loss):.4f} "
              f"spk_loss={float(tot_spk)/n:.4f} ltas={float(tot_ltas)/n:.4f} "
              f"|g|={gn:.4f} |d|={float(d_eff.norm()):.4f}")
        run.write({"event": "step", "step": step, "loss": float(loss),
                   "spk_loss": float(tot_spk) / n,
                   "ltas": float(tot_ltas) / n, "gnorm": gn,
                   "dnorm": float(d_eff.norm())})

        if step % args.check_every == 0 or step == args.steps:
            with torch.no_grad():
                cand = V0 + (delta * mask).detach().view(1, 1, 256)
            f, parts = composite(cand)
            keep = f > best_f and not parts["gates"]
            print(f"   -> composite {f:.4f} spk={parts['spk_sim']:.4f} "
                  f"penQ={parts['pen_quality']:.3f} penI={parts['pen_intl']:.3f} "
                  f"gates={parts['gates'] or 'PASS'} "
                  f"{'[KEEP]' if keep else '[reject]'}")
            run.write({"event": "check", "step": step, "composite": f,
                       **{k: v for k, v in parts.items() if k != "recs"},
                       "kept": bool(keep)})
            if keep:
                best_f, best_parts = f, parts
                best_d = (delta * mask).detach().numpy().copy()

    final = V0 + torch.from_numpy(best_d).view(1, 1, 256)
    torch.save(final.to(torch.float32), args.out)
    np.save(args.out.replace(".pt", "_delta.npy"), best_d)
    nt, npp = project_sigma(best_d, space)
    print(f"\nFINAL stage3 composite {best_f:.4f} "
          f"(spk={best_parts['spk_sim']:.4f})")
    print(f"  kept delta: |d|={np.linalg.norm(best_d):.4f} "
          f"({nt:.2f}sd timbre, {npp:.2f}sd prosody)")
    print(f"  gates: {best_parts['gates'] or 'ALL PASS'}")
    run.write({"event": "final", "fitness": best_f,
               "spk_sim": best_parts["spk_sim"],
               "gates": best_parts["gates"], "out": args.out,
               "dnorm": float(np.linalg.norm(best_d))})
    driver.dump_listen(final, f"{run.dir}/listen", evalset.VAL[:3],
                       prefix="stage3")
    print(f"  saved {args.out}")
    run.close()


if __name__ == "__main__":
    main()
