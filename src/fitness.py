"""The fitness function.

Design brief (assignment hint (a)): "a fitness function that is ONLY
speaker-similarity can be fooled — the search will happily drift into
degraded, raspy audio that the embedding loves and your ears hate."

Two further problems that only similarity-maximization makes worse:

  * The hidden scorer uses ITS OWN speaker model. Overfitting Resemblyzer's
    particular idiosyncrasies buys score that may not transfer. So a chunk of
    the objective is deliberately Resemblyzer-independent: match the target's
    long-term spectrum, pitch level, pitch range, spectral tilt and speaking
    rate. Those are things any speaker encoder — and any human ear — reads.
  * The hidden scorer applies a 25% WER gate and we are not allowed an ASR
    model. So intelligibility has to be defended by acoustic proxies.

  fitness = spk_sim
          + W_ACOUSTIC   * acoustic_match     (Resemblyzer-independent)
          + W_SELFCONS   * self_consistency   (same voice across sentences?)
          - quality_penalty                   (z-hinges vs stock manifold)
          - intelligibility_penalty           (z-hinges vs stock manifold)
          - regularization                    (distance off the stock manifold)

The penalties are calibrated, not hand-waved: `calibrate.py` measured every
metric across all 54 stock voices x 14 sentences. Those 54 voices are by
construction clean and intelligible, so they define the region of acoustic
space where "this is fine" holds. A candidate pays only when it leaves that
region IN THE BAD DIRECTION (see audio_metrics.ONE_SIDED) by more than
`HINGE_Z` robust sigmas. The best stock voice therefore scores essentially
its raw similarity — verified by `python fitness.py --audit`.
"""
import argparse
import pickle
from dataclasses import dataclass, asdict

import numpy as np

import paths
import audio_metrics as am

CACHE_FILE = f"{paths.CACHE}/calibration.pkl"

HINGE_Z = 2.0        # free play, in robust sigmas of the stock distribution

# Metrics where the stock voices are all ~identical (zero clipping, zero DC),
# so a robust sigma of ~0 would turn numerical dust into an infinite z.
# These get absolute tolerances instead.
ABS_TOL = {
    "qual_clip_frac": (0.002, 0.01),     # (free, scale)
    "qual_dc": (0.004, 0.01),
}

# Target speaker's speaking rate, from reference/transcripts.txt: 121 words
# over 37.9 s of audio.
TARGET_WORD_RATE = 121 / 37.9

# Cross-sentence embedding agreement. All 54 stock voices land in 0.816..0.913;
# a tensor that has been pushed into an unstable region produces audio whose
# own embeddings disagree, so this is a degradation detector rather than a
# similarity reward (see Weights docstring).
SELFCONS_GATE = 0.70


@dataclass
class Weights:
    """Every knob in one place so ablations are a one-line change and the
    RUNLOG can quote exact settings.

    These are not guesses. `analyze_terms.py` regressed each term against
    held-out similarity over the 54 stock voices and found:
      spk_sim   -> r = 0.930   (the signal; trust it)
      acoustic  -> r = 0.541 alone, and +0.004 on top of spk_sim; the
                   least-squares weight relative to spk_sim is only 0.04
      selfcons  -> r = -0.10   (no identity signal among clean voices)
      m_tilt / m_rate -> r ~ 0 (noise; dropped from the reward)
      m_iqr (0.56) and m_f0 (0.41) are the acoustic terms that do carry signal

    So `acoustic` is deliberately SMALL. Its job is not to predict score among
    clean voices — the regression proves it cannot — it is to be a guardrail
    in the off-manifold region the search explores, where the stock voices
    provide no data at all and Resemblyzer is most foolable. `selfcons` moved
    out of the reward entirely and became a gate (see `gates`)."""
    acoustic: float = 0.06         # was 0.30; cut on the evidence above
    selfcons: float = 0.0          # not predictive as a reward -> now a gate
    quality: float = 0.04          # per-metric hinge weight
    intelligibility: float = 0.06  # per-metric hinge weight (WER gate is a cliff)
    reg_timbre: float = 0.004      # per sigma^2 of off-manifold timbre delta
    reg_prosody: float = 0.012     # prosody damage breaks words -> costs more
    broken: float = 5.0
    # acoustic_match internal mix; tilt and rate zeroed (measured as noise).
    # Speaking rate still matters, but as an INTELLIGIBILITY guard, not a
    # similarity reward — that is where the WER risk actually lives.
    a_ltas: float = 0.35
    a_f0: float = 0.30
    a_iqr: float = 0.35
    a_tilt: float = 0.0
    a_rate: float = 0.0

    def tag(self):
        return ",".join(f"{k}={v:g}" for k, v in asdict(self).items())


DEFAULT = Weights()
SIM_ONLY = Weights(acoustic=0.0, selfcons=0.0, quality=0.0,
                   intelligibility=0.0, reg_timbre=0.0, reg_prosody=0.0)


class Scorer:
    """Turns worker feature-records into a fitness scalar.

    Holds the calibration blob: target embeddings, target acoustic profile,
    and the stock-voice manifold statistics.
    """

    def __init__(self, cache_file=CACHE_FILE, clip_set="fit", weights=None):
        with open(cache_file, "rb") as fh:
            self.cal = pickle.load(fh)
        self.stats = self.cal["stats"]
        self.w = weights or DEFAULT
        self.set_clips(clip_set)
        ref = self.cal["ref"]
        self.t_ltas = np.mean([r["spk_ltas"] for r in ref], axis=0)
        self.t_f0 = float(np.median([r["spk_f0_med"] for r in ref]))
        self.t_iqr = float(np.median([r["spk_f0_iqr"] for r in ref]))
        self.t_tilt = float(np.median([r["spk_tilt"] for r in ref]))
        self.t_rate = TARGET_WORD_RATE
        self.ceiling = self.cal["ref_ceiling"]

    def set_clips(self, which):
        self.clip_set = which
        self.ref_embs = {"fit": self.cal["fit_embs"],
                         "val": self.cal["val_embs"],
                         "all": self.cal["all_embs"]}[which]

    # ------------------------------------------------------------- pieces
    def speaker_sim(self, recs, ref_embs=None):
        R = self.ref_embs if ref_embs is None else ref_embs
        E = np.stack([r["emb"] for r in recs])
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        return float((E @ R.T).mean())

    def self_consistency(self, recs):
        E = np.stack([r["emb"] for r in recs])
        n = np.linalg.norm(E, axis=1, keepdims=True)
        if (n < 1e-6).any() or len(E) < 2:
            return 0.0
        E = E / n
        C = E @ E.T
        iu = np.triu_indices(len(E), 1)
        return float(C[iu].mean())

    def acoustic_match(self, recs):
        """Resemblyzer-independent similarity: does it have the target's
        spectrum, pitch level, pitch range, brightness and tempo?"""
        w = self.w
        good = [r for r in recs if not r.get("broken")]
        if not good:
            return 0.0, {}
        ltas = np.mean([r["spk_ltas"] for r in good], axis=0)
        d = float(np.dot(ltas, self.t_ltas) /
                  ((np.linalg.norm(ltas) * np.linalg.norm(self.t_ltas)) + 1e-9))
        m_ltas = max(0.0, d)

        f0 = float(np.median([r["spk_f0_med"] for r in good if r["spk_f0_med"] > 0] or [0]))
        m_f0 = np.exp(-abs(np.log((f0 + 1e-6) / self.t_f0)) / 0.12) if f0 > 0 else 0.0

        iqr = float(np.median([r["spk_f0_iqr"] for r in good if r["spk_f0_iqr"] > 0] or [0]))
        m_iqr = np.exp(-abs(np.log((iqr + 1e-6) / self.t_iqr)) / 0.35) if iqr > 0 else 0.0

        tilt = float(np.median([r["spk_tilt"] for r in good]))
        m_tilt = np.exp(-abs(tilt - self.t_tilt) / 0.8)

        rates = [len(r["text"].split()) / max(r["duration"], 1e-6)
                 for r in good if r.get("text")]
        if rates:
            wr = float(np.median(rates))
            m_rate = np.exp(-abs(np.log(wr / self.t_rate)) / 0.15)
        else:
            wr, m_rate = 0.0, 0.0

        total = (w.a_ltas * m_ltas + w.a_f0 * m_f0 + w.a_iqr * m_iqr +
                 w.a_tilt * m_tilt + w.a_rate * m_rate)
        return float(total), dict(ltas_cos=d, f0=f0, f0_iqr=iqr, tilt=tilt,
                                  word_rate=wr, m_ltas=m_ltas, m_f0=m_f0,
                                  m_iqr=m_iqr, m_tilt=m_tilt, m_rate=m_rate)

    def hinges(self, recs):
        """Per-metric one-sided z-hinge against the stock-voice manifold."""
        qual, intl, detail = 0.0, 0.0, {}
        good = [r for r in recs if not r.get("broken")]
        if not good:
            return 0.0, 0.0, {}
        for key, sign in am.ONE_SIDED.items():
            vals = [r.get(key, 0.0) for r in good]
            x = float(np.mean(vals))
            if key in ABS_TOL:
                free, scale = ABS_TOL[key]
                over = max(0.0, (x - free) / scale)
            else:
                med, sd = self.stats[key]
                z = sign * (x - med) / sd
                over = max(0.0, z - HINGE_Z)
            h = over ** 2
            if h > 0:
                detail[key] = (x, round(h, 3))
            if key.startswith("intl_"):
                intl += h
            else:
                qual += h
        return qual, intl, detail

    # -------------------------------------------------------------- score
    def score(self, recs, theta_norms=(0.0, 0.0), verbose=False):
        w = self.w
        n_broken = sum(1 for r in recs if r.get("broken"))
        spk = self.speaker_sim(recs)
        ac, ac_d = self.acoustic_match(recs)
        sc = self.self_consistency(recs)
        qual, intl, hd = self.hinges(recs)
        nt, npp = theta_norms
        reg = w.reg_timbre * nt ** 2 + w.reg_prosody * npp ** 2

        f = (spk
             + w.acoustic * ac
             + w.selfcons * sc
             - w.quality * qual
             - w.intelligibility * intl
             - reg
             - w.broken * n_broken / max(len(recs), 1))
        parts = dict(fitness=float(f), spk_sim=spk, acoustic=ac, selfcons=sc,
                     pen_quality=w.quality * qual, pen_intl=w.intelligibility * intl,
                     reg=reg, n_broken=n_broken,
                     dur=float(np.mean([r["duration"] for r in recs])),
                     ph_rate=float(np.mean([r.get("intl_phoneme_rate", 0) for r in recs])))
        if verbose:
            parts["acoustic_detail"] = ac_d
            parts["hinge_detail"] = hd
        return float(f), parts

    def gates(self, recs):
        """Hard pass/fail report used at selection time (Phase 4), separate
        from the soft penalties used during search."""
        good = [r for r in recs if not r.get("broken")]
        fails = []
        if len(good) < len(recs):
            fails.append("broken_audio")
        sc = self.self_consistency(recs)
        if sc < SELFCONS_GATE:
            fails.append(f"selfcons={sc:.3f}<{SELFCONS_GATE}")
        for key, sign in am.ONE_SIDED.items():
            x = float(np.mean([r.get(key, 0.0) for r in good])) if good else 0.0
            if key in ABS_TOL:
                free, scale = ABS_TOL[key]
                if x > free + 2 * scale:
                    fails.append(f"{key}={x:.4g}")
                continue
            med, sd = self.stats[key]
            z = sign * (x - med) / sd
            if z > 3.5:                      # well outside anything Kokoro does
                fails.append(f"{key}={x:.4g}(z={z:+.1f})")
        return fails


# ------------------------------------------------------------------ audit


def audit():
    """Verify the calibration property: real stock voices must score ~their
    raw similarity, i.e. the penalty machinery must not fire on clean audio."""
    s = Scorer()
    n_fit = s.cal["n_fit"]
    rows = []
    for name, recs in s.cal["stock_feats"].items():
        f, p = s.score(recs[:n_fit], verbose=True)
        rows.append((f, p, name))
    rows.sort(reverse=True)
    print(f"reference ceiling (clip vs clip): {s.ceiling:.4f}")
    print(f"{'voice':16s} {'fit':>7s} {'spk':>7s} {'acou':>6s} {'self':>6s} "
          f"{'penQ':>6s} {'penI':>6s}   hinges")
    for f, p, n in rows[:15]:
        print(f"{n:16s} {f:7.4f} {p['spk_sim']:7.4f} {p['acoustic']:6.3f} "
              f"{p['selfcons']:6.3f} {p['pen_quality']:6.3f} {p['pen_intl']:6.3f}   "
              f"{list(p['hinge_detail'])}")
    pens = np.array([p["pen_quality"] + p["pen_intl"] for _, p, _ in rows])
    print(f"\npenalty over 54 clean stock voices: mean={pens.mean():.4f} "
          f"median={np.median(pens):.4f} max={pens.max():.4f} "
          f"nonzero={int((pens>1e-6).sum())}/54")
    print("  ^ must be ~0 for most, or the penalties are mis-calibrated")
    worst = rows[int(np.argmax(pens))]
    print(f"  worst offender: {worst[2]} {worst[1]['hinge_detail']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    audit()
