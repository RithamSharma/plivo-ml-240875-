"""Which fitness terms actually predict held-out similarity?

The 54 stock voices are a free labelled dataset: for each one we have
FIT-side features (what the search can see) and a held-out score
(VAL sentences x VAL clips — what the grader effectively measures). So we can
check, without synthesizing anything new, whether each candidate fitness term
carries real signal or is a distractor, and set its weight from evidence
instead of taste.

    python analyze_terms.py
"""
import numpy as np

import paths
import fitness


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))


def main():
    s = fitness.Scorer()
    n_fit = s.cal["n_fit"]
    val_embs = s.cal["val_embs"]

    names, cols = [], {k: [] for k in
                       ["spk_fit", "acoustic", "selfcons", "m_ltas", "m_f0",
                        "m_iqr", "m_tilt", "m_rate", "held_out"]}
    for name, recs in s.cal["stock_feats"].items():
        fit_recs, val_recs = recs[:n_fit], recs[n_fit:]
        ac, d = s.acoustic_match(fit_recs)
        names.append(name)
        cols["spk_fit"].append(s.speaker_sim(fit_recs))
        cols["acoustic"].append(ac)
        cols["selfcons"].append(s.self_consistency(fit_recs))
        for k in ["m_ltas", "m_f0", "m_iqr", "m_tilt", "m_rate"]:
            cols[k].append(d.get(k, 0.0))
        # the honest number: unseen sentences vs held-out target recordings
        cols["held_out"].append(s.speaker_sim(val_recs, ref_embs=val_embs))

    C = {k: np.array(v) for k, v in cols.items()}
    y = C["held_out"]
    print(f"n={len(names)} stock voices; held-out sim range "
          f"{y.min():.4f}..{y.max():.4f}\n")
    print(f"{'term (visible to search)':26s} {'pearson':>8s} {'spearman':>9s}")
    for k in ["spk_fit", "acoustic", "selfcons", "m_ltas", "m_f0", "m_iqr",
              "m_tilt", "m_rate"]:
        x = C[k]
        p = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-9 else 0.0
        print(f"{k:26s} {p:8.3f} {spearman(x, y):9.3f}")

    print("\n-- how much does the FIT-side similarity signal transfer? --")
    print(f"corr(spk_fit, held_out) = {np.corrcoef(C['spk_fit'], y)[0,1]:.3f}"
          "   <- ceiling on how well ANY search on FIT can chase the real target")

    # best linear mix of the search-visible terms, for reference
    X = np.stack([C["spk_fit"], C["acoustic"], C["selfcons"]], axis=1)
    X1 = np.hstack([X, np.ones((len(X), 1))])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    pred = X1 @ beta
    print(f"\nleast-squares mix: spk*{beta[0]:.2f} + acoustic*{beta[1]:.2f} + "
          f"selfcons*{beta[2]:.2f} + {beta[3]:.2f}")
    print(f"  corr(mix, held_out) = {np.corrcoef(pred, y)[0,1]:.3f}  "
          f"(vs {np.corrcoef(C['spk_fit'], y)[0,1]:.3f} for similarity alone)")
    print(f"  implied acoustic weight relative to spk: "
          f"{beta[1]/max(beta[0],1e-9):.3f}")

    o = np.argsort(y)[::-1]
    print(f"\ntop 8 by HELD-OUT similarity:")
    for i in o[:8]:
        print(f"  {names[i]:16s} held_out={y[i]:.4f}  spk_fit={C['spk_fit'][i]:.4f} "
              f"acoustic={C['acoustic'][i]:.3f}")


if __name__ == "__main__":
    main()
