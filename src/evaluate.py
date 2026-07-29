"""Honest scoring harness. This is the number that goes in the report.

Mirrors the hidden protocol as closely as we can:
  * sentences the search never saw   (evalset.VAL)
  * recordings the search never saw  (evalset.VAL_CLIPS)
  * plus the intelligibility gates, since a disqualified voice scores nothing

Baselines are reported two ways, because "the best single stock voice" is
ambiguous and the honest version is the harder bar:
  * oracle  — the stock voice with the highest HELD-OUT score. Picked with
              knowledge of the test set, so it flatters the baseline. This is
              the bar we quote as "beaten decisively".
  * honest  — the stock voice you would actually choose from FIT-side
              evidence alone, then scored held-out.

    python evaluate.py --candidates stage1=../runs/stage1.pt stage2=../runs/stage2.pt
"""
import argparse
import json
import os

import numpy as np
import torch

import paths
import evalset
import fitness as fit
import pool


def bootstrap_delta(A, B, n=4000, seed=0):
    """A, B: (n_sent, n_clip) cosine matrices for two voices on the same
    sentences/clips. Returns P(A > B) and the 5th percentile of the gain,
    resampling sentences (the unit the grader varies)."""
    rng = np.random.default_rng(seed)
    ns = A.shape[0]
    d = []
    for _ in range(n):
        i = rng.integers(0, ns, ns)
        d.append(A[i].mean() - B[i].mean())
    d = np.array(d)
    return float((d > 0).mean()), float(np.percentile(d, 5)), float(d.mean())


def sim_matrix(recs, ref_embs):
    E = np.stack([r["emb"] for r in recs])
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return E @ ref_embs.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--stock", default="", help="extra stock voices to include")
    ap.add_argument("--out", default=f"{paths.RUNS}/evaluation.md")
    args = ap.parse_args()

    paths.quiet()
    scorer = fit.Scorer(clip_set="val")
    cal = scorer.cal
    n_fit = cal["n_fit"]
    val_embs, fit_embs, all_embs = cal["val_embs"], cal["fit_embs"], cal["all_embs"]

    # ---- baselines straight out of the calibration cache (no re-synthesis)
    stock_val, stock_fit = {}, {}
    for name, recs in cal["stock_feats"].items():
        stock_val[name] = sim_matrix(recs[n_fit:], val_embs)
        stock_fit[name] = sim_matrix(recs[:n_fit], fit_embs)
    oracle = max(stock_val, key=lambda n: stock_val[n].mean())
    honest = max(stock_fit, key=lambda n: stock_fit[n].mean())
    base_oracle = stock_val[oracle]
    base_honest = stock_val[honest]

    print(f"BASELINES (VAL sentences x VAL clips)")
    print(f"  oracle best stock : {oracle:14s} {base_oracle.mean():.4f}")
    print(f"  honest pick (FIT) : {honest:14s} {base_honest.mean():.4f}")
    print(f"  reference ceiling : {'clip vs clip':14s} {scorer.ceiling:.4f}")

    # ---- candidates
    items = []
    for name in filter(None, args.stock.split(",")):
        items.append((f"stock:{name}", os.path.join(paths.VOICES_DIR, f"{name}.pt")))
    for spec in args.candidates:
        label, _, path = spec.partition("=")
        items.append((label or os.path.basename(path), path))
    items = [(l, p) for l, p in items if os.path.exists(p) or print(f"missing {p}")]

    if items:
        voices = [torch.load(p, map_location="cpu", weights_only=True)
                  for _, p in items]
        for v, (l, _) in zip(voices, items):
            assert tuple(v.shape) == (510, 1, 256), f"{l}: bad shape {tuple(v.shape)}"
        print(f"\n>> synthesizing {len(evalset.VAL)} VAL sentences x "
              f"{len(items)} candidates ...")
        batches = pool.features_batch(voices, evalset.VAL)
    else:
        batches = []

    rows = []
    for (label, path), recs in zip(items, batches):
        Sv = sim_matrix(recs, val_embs)
        Sa = sim_matrix(recs, all_embs)
        gates = scorer.gates(recs)
        p_win, lo5, mean_d = bootstrap_delta(Sv, base_oracle)
        rows.append(dict(
            label=label, path=path, val=Sv.mean(), allc=Sa.mean(),
            gates=gates, p_win=p_win, lo5=lo5, gain=mean_d,
            ph_rate=np.mean([r["intl_phoneme_rate"] for r in recs]),
            dur=np.mean([r["duration"] for r in recs]),
            selfcons=scorer.self_consistency(recs),
            rows_used=sorted({r["row"] for r in recs}),
            per_sent=Sv.mean(axis=1),
        ))

    rows.sort(key=lambda r: -r["val"])
    print(f"\n{'candidate':22s} {'HELD-OUT':>9s} {'allclips':>9s} {'vs oracle':>10s} "
          f"{'P(win)':>7s} {'ph/s':>6s} {'self':>6s}  gates")
    for r in rows:
        print(f"{r['label']:22s} {r['val']:9.4f} {r['allc']:9.4f} "
              f"{r['gain']:+10.4f} {r['p_win']:7.2f} {r['ph_rate']:6.1f} "
              f"{r['selfcons']:6.3f}  {r['gates'] or 'PASS'}")

    lines = ["# Held-out evaluation", "",
             f"Protocol: {len(evalset.VAL)} sentences never used in any fitness "
             f"call, scored against {len(evalset.VAL_CLIPS)} reference "
             f"recordings never used in any fitness call.", "",
             f"- oracle best stock voice (`{oracle}`): **{base_oracle.mean():.4f}**",
             f"- honest FIT-side pick (`{honest}`): **{base_honest.mean():.4f}**",
             f"- reference self-similarity ceiling: **{scorer.ceiling:.4f}**", "",
             "| candidate | held-out sim | all clips | gain vs oracle | P(better) | ph/s | self-cons | gates |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | **{r['val']:.4f}** | {r['allc']:.4f} | "
                     f"{r['gain']:+.4f} | {r['p_win']:.2f} | {r['ph_rate']:.1f} | "
                     f"{r['selfcons']:.3f} | {', '.join(r['gates']) or 'PASS'} |")
    lines += ["", f"Bootstrap over sentences, 4000 resamples; P(better) is the "
                  f"probability the candidate beats the oracle baseline on a "
                  f"fresh sentence draw."]
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")

    # machine-readable form for make_summary.py, so the report cannot drift
    # from what was actually measured
    for r in rows:
        r["gates_str"] = ", ".join(r["gates"]) or "PASS"
    blob = dict(
        base_oracle=float(base_oracle.mean()), oracle_name=oracle,
        base_honest=float(base_honest.mean()), honest_name=honest,
        ceiling=float(scorer.ceiling), n_val=len(evalset.VAL),
        n_val_clips=len(evalset.VAL_CLIPS),
        rows=[{k: (v if not isinstance(v, np.ndarray) else v.tolist())
               for k, v in r.items() if k != "per_sent"} for r in rows],
        best=(rows[0] | {"per_sent": rows[0]["per_sent"].tolist()}) if rows else {},
    )
    jpath = args.out.replace(".md", ".json")
    with open(jpath, "w") as fh:
        json.dump(blob, fh, indent=1, default=float)
    print(f"wrote {jpath}")


if __name__ == "__main__":
    main()
