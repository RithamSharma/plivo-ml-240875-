"""Signal-level audio descriptors, numpy only (no extra pretrained models).

Why this file exists: the hidden scorer applies an ASR word-error-rate gate,
and we are not allowed an ASR model to check ourselves with. So we need
cheap, purely acoustic proxies for "is this still clean, intelligible
speech" plus Resemblyzer-independent measures of "does this sound like the
target speaker". Every quantity here is one of those two things.

All metrics are computed on 24 kHz float32 mono, the rate Kokoro emits and
the rate the reference clips are stored at.
"""
import numpy as np

SR = 24000
_N_FFT = 1024
_HOP = 256
_N_MEL = 48
_FMIN, _FMAX = 50.0, 8000.0

# ---------------------------------------------------------------- framing


def _frames(x, n_fft=_N_FFT, hop=_HOP):
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _power_spectrum(x, n_fft=_N_FFT, hop=_HOP):
    fr = _frames(x, n_fft, hop)
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.fft.rfft(fr * win, axis=1)
    return (np.abs(spec) ** 2).astype(np.float32)          # (frames, bins)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_filterbank(n_fft=_N_FFT, n_mel=_N_MEL, sr=SR, fmin=_FMIN, fmax=_FMAX):
    """Triangular mel filterbank, area-normalized. Own implementation so this
    module has no librosa dependency and stays trivially portable."""
    n_bins = n_fft // 2 + 1
    bin_hz = np.linspace(0, sr / 2, n_bins)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mel + 2))
    fb = np.zeros((n_mel, n_bins), dtype=np.float32)
    for m in range(n_mel):
        lo, ctr, hi = edges[m], edges[m + 1], edges[m + 2]
        left = (bin_hz - lo) / max(ctr - lo, 1e-9)
        right = (hi - bin_hz) / max(hi - ctr, 1e-9)
        fb[m] = np.clip(np.minimum(left, right), 0, None)
        s = fb[m].sum()
        if s > 0:
            fb[m] /= s
    return fb


_FB = _mel_filterbank()


# ------------------------------------------------------------------- pitch


def f0_track(x, sr=SR, fmin=60.0, fmax=400.0, win=1024, hop=256,
             energy_floor_db=-45.0, voiced_thresh=0.35):
    """Normalized-autocorrelation F0, vectorized over frames.

    Returns (f0_hz, periodicity) for voiced frames only. `periodicity` is the
    height of the normalized autocorrelation peak: it drops when the source
    becomes noisy/hoarse, which is exactly the degradation a similarity-only
    search drifts into, so we use it as a quality guard.
    """
    fr = _frames(x, win, hop)
    if len(fr) == 0:
        return np.array([]), np.array([])
    energy = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    peak = max(energy.max(), 1e-9)
    keep = 20 * np.log10(energy / peak + 1e-12) > energy_floor_db
    if not keep.any():
        return np.array([]), np.array([])
    fr = fr[keep] - fr[keep].mean(axis=1, keepdims=True)

    # FFT autocorrelation
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    spec = np.fft.rfft(fr, n=nfft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, n=nfft, axis=1)[:, :win]
    ac = ac / (ac[:, :1] + 1e-12)

    lo, hi = int(sr / fmax), min(int(sr / fmin), win - 2)
    seg = ac[:, lo:hi]
    k = np.argmax(seg, axis=1)
    pk = seg[np.arange(len(seg)), k]
    lag = (lo + k).astype(np.float64)

    # parabolic interpolation around the peak for sub-bin pitch accuracy
    kk = lo + k
    ok = (kk > 0) & (kk < win - 1)
    y0 = ac[np.arange(len(ac)), np.clip(kk - 1, 0, win - 1)]
    y1 = pk
    y2 = ac[np.arange(len(ac)), np.clip(kk + 1, 0, win - 1)]
    denom = (y0 - 2 * y1 + y2)
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / (denom + 1e-12), 0.0)
    lag = lag + np.where(ok, np.clip(shift, -0.5, 0.5), 0.0)

    voiced = pk > voiced_thresh
    if not voiced.any():
        return np.array([]), np.array([])
    return sr / lag[voiced], pk[voiced]


# ----------------------------------------------------------------- metrics


def describe(wav, sr=SR, n_phonemes=None):
    """Full descriptor dict for one utterance.

    Keys prefixed by intent:
      spk_*  speaker-identity cues (compared against the target)
      qual_* audio-quality cues   (compared against the stock-voice manifold)
      intl_* intelligibility cues (compared against the stock-voice manifold)
    """
    x = np.asarray(wav, dtype=np.float32).ravel()
    out = {}
    dur = len(x) / sr
    out["duration"] = float(dur)

    if len(x) < 512 or not np.isfinite(x).all():
        # a genuinely broken candidate: mark everything maximally bad
        out.update(dict.fromkeys(
            ["spk_f0_med", "spk_f0_iqr", "spk_tilt", "spk_centroid",
             "qual_flatness", "qual_hf_ratio", "qual_periodicity",
             "qual_jitter", "qual_clip_frac", "qual_rms", "qual_dc",
             "intl_pause_frac", "intl_max_pause", "intl_phoneme_rate",
             "intl_mod_peak"], 0.0))
        out["spk_ltas"] = np.zeros(_N_MEL, dtype=np.float32)
        out["broken"] = True
        return out
    out["broken"] = False

    peak = float(np.abs(x).max())
    out["qual_rms"] = float(np.sqrt((x ** 2).mean()))
    out["qual_clip_frac"] = float((np.abs(x) > 0.995).mean())
    out["qual_dc"] = float(abs(x.mean()))

    ps = _power_spectrum(x)                                # (F, bins)
    frame_e = ps.sum(axis=1)
    thr = np.percentile(frame_e, 95) * 10 ** (-3.5)        # -35 dB below loud frames
    active = frame_e > thr
    if not active.any():
        active = np.ones(len(ps), dtype=bool)

    # --- timbre fingerprint: long-term average log-mel spectrum, level-removed
    mel = (_FB @ ps[active].T).T                           # (F_active, n_mel)
    ltas = np.log(mel.mean(axis=0) + 1e-10)
    out["spk_ltas"] = (ltas - ltas.mean()).astype(np.float32)

    bin_hz = np.linspace(0, sr / 2, ps.shape[1])
    pa = ps[active]
    tot = pa.sum(axis=1) + 1e-12
    out["qual_hf_ratio"] = float((pa[:, bin_hz > 4000].sum(axis=1) / tot).mean())
    out["spk_centroid"] = float(((pa * bin_hz).sum(axis=1) / tot).mean())

    # spectral flatness: broadband noise (rasp, buzz) pushes this up
    lp = np.log(pa + 1e-12)
    out["qual_flatness"] = float(np.exp(lp.mean(axis=1) - np.log(pa.mean(axis=1) + 1e-12)).mean())

    # spectral tilt: slope of log power vs log frequency, a formant/brightness cue
    m = bin_hz > 100
    lf = np.log(bin_hz[m])
    lpm = np.log(pa[:, m].mean(axis=0) + 1e-12)
    out["spk_tilt"] = float(np.polyfit(lf, lpm, 1)[0])

    # --- pitch and source quality
    f0, per = f0_track(x, sr)
    if len(f0) > 4:
        out["spk_f0_med"] = float(np.median(f0))
        out["spk_f0_iqr"] = float(np.percentile(f0, 75) - np.percentile(f0, 25))
        out["qual_periodicity"] = float(np.mean(per))
        d = np.abs(np.diff(f0))
        out["qual_jitter"] = float(np.median(d) / (np.median(f0) + 1e-9))
        out["qual_voiced_frac"] = float(len(f0) / max(active.sum(), 1))
    else:
        out["spk_f0_med"] = 0.0
        out["spk_f0_iqr"] = 0.0
        out["qual_periodicity"] = 0.0
        out["qual_jitter"] = 1.0
        out["qual_voiced_frac"] = 0.0

    # --- intelligibility proxies
    silent = ~active
    out["intl_pause_frac"] = float(silent.mean())
    runs, cur = [], 0
    for s in silent:
        if s:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    out["intl_max_pause"] = float(max(runs) * _HOP / sr) if runs else 0.0

    if n_phonemes:
        out["intl_phoneme_rate"] = float(n_phonemes / max(dur, 1e-6))
    else:
        out["intl_phoneme_rate"] = 0.0

    # syllable-rate modulation: clean speech has a strong 3-8 Hz envelope
    # modulation. Slurred/garbled audio flattens it. This is our closest
    # legal stand-in for an ASR check.
    env = np.sqrt(frame_e + 1e-12)
    env = env - env.mean()
    if len(env) > 32:
        fps = sr / _HOP
        E = np.abs(np.fft.rfft(env * np.hanning(len(env))))
        fq = np.fft.rfftfreq(len(env), 1.0 / fps)
        band = (fq >= 2.5) & (fq <= 9.0)
        out["intl_mod_peak"] = float(E[band].max() / (E.sum() + 1e-9))
    else:
        out["intl_mod_peak"] = 0.0
    out["qual_peak"] = peak
    return out


SCALAR_KEYS = [
    "spk_f0_med", "spk_f0_iqr", "spk_tilt", "spk_centroid",
    "qual_flatness", "qual_hf_ratio", "qual_periodicity", "qual_jitter",
    "qual_clip_frac", "qual_rms", "qual_dc", "qual_voiced_frac", "qual_peak",
    "intl_pause_frac", "intl_max_pause", "intl_phoneme_rate", "intl_mod_peak",
    "duration",
]

# Metrics where only ONE direction is a defect. Penalizing a candidate for
# being *cleaner* or *more periodic* than the stock voices would be silly.
ONE_SIDED = {
    "qual_flatness": +1,     # higher = noisier
    "qual_hf_ratio": +1,     # higher = hissy/buzzy
    "qual_jitter": +1,       # higher = rougher pitch
    "qual_clip_frac": +1,
    "qual_dc": +1,
    "qual_periodicity": -1,  # lower = hoarse
    "qual_voiced_frac": -1,
    "intl_pause_frac": +1,   # higher = dropouts / stalls
    "intl_max_pause": +1,
    "intl_mod_peak": -1,     # lower = slurred
}
