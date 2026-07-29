"""A differentiable clone of Resemblyzer's embedding path, in pure torch.

Resemblyzer's `VoiceEncoder` is already an nn.Module and differentiable; what
blocks gradients is everything in FRONT of it — librosa resampling, librosa's
mel spectrogram, a webrtcvad silence trim — all numpy. This module rebuilds
that front-end in torch so the whole chain

    style tensor -> Kokoro decoder -> waveform -> mel -> LSTM -> embedding

carries gradients, which is what makes Phase 5 (gradient descent on the style
tensor through the frozen model) possible.

This is a re-implementation of a front-end, not a new model: the LSTM weights
used are the real pretrained Resemblyzer weights, loaded from the installed
package. `verify()` checks the clone reproduces the official embedding, and
that check must pass before any gradient result is believed.

Two approximations, both deliberate and both measured by `verify()`:
  * resampling 24k->16k is done by FFT band-limited interpolation rather than
    libsoxr;
  * the VAD silence-trim mask is computed on the detached signal and applied
    as a constant index (the mask is piecewise constant in the audio, so this
    is a straight-through style approximation).
"""
import numpy as np
import torch
import torch.nn.functional as F

import paths  # noqa: F401

SR_IN = 24000
SR_ENC = 16000
N_FFT = 400
HOP = 160
N_MEL = 40
PARTIAL_FRAMES = 160
TARGET_DBFS = -30
INT16_MAX = 2 ** 15 - 1


def _mel_basis():
    """Take librosa's exact slaney-normalized filterbank as a constant."""
    import librosa
    fb = librosa.filters.mel(sr=SR_ENC, n_fft=N_FFT, n_mels=N_MEL)
    return torch.from_numpy(fb.astype(np.float32))


class TorchEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from resemblyzer import VoiceEncoder
        enc = VoiceEncoder("cpu", verbose=False)
        self.lstm = enc.lstm
        self.linear = enc.linear
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.register_buffer("mel_fb", _mel_basis())
        self.register_buffer("window", torch.hann_window(N_FFT))

    # ------------------------------------------------------------ front-end
    @staticmethod
    def resample(x, sr_in=SR_IN, sr_out=SR_ENC):
        """Band-limited FFT resampling; differentiable."""
        if sr_in == sr_out:
            return x
        n = x.shape[-1]
        m = int(round(n * sr_out / sr_in))
        X = torch.fft.rfft(x)
        keep = m // 2 + 1
        if keep <= X.shape[-1]:
            X = X[..., :keep]
        else:
            X = F.pad(X, (0, keep - X.shape[-1]))
        return torch.fft.irfft(X, n=m) * (m / n)

    @staticmethod
    def normalize_volume(x):
        """resemblyzer.audio.normalize_volume(..., increase_only=True)."""
        rms = torch.sqrt(torch.mean((x * INT16_MAX) ** 2) + 1e-12)
        wave_dbfs = 20 * torch.log10(rms / INT16_MAX + 1e-12)
        change = TARGET_DBFS - wave_dbfs
        if change.item() < 0:          # increase_only: never attenuate
            return x
        return x * (10 ** (change / 20))

    def mel(self, x):
        """librosa.feature.melspectrogram equivalent: power=2, center=True,
        pad_mode='constant', periodic hann. Returns (frames, n_mel)."""
        xp = F.pad(x, (N_FFT // 2, N_FFT // 2), mode="constant")
        S = torch.stft(xp, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                       window=self.window, center=False, return_complex=True)
        power = S.real ** 2 + S.imag ** 2                     # (bins, frames)
        return (self.mel_fb @ power).transpose(-1, -2)        # (frames, n_mel)

    @staticmethod
    def partial_slices(n_samples, rate=1.3, min_coverage=0.75):
        """Reuse Resemblyzer's own slicing logic so the partial windows and
        their averaging match the reference implementation exactly."""
        from resemblyzer import VoiceEncoder
        return VoiceEncoder.compute_partial_slices(n_samples, rate, min_coverage)

    def embed(self, wav24, trim=True):
        """wav24: 1-D float tensor at 24 kHz (grads flow). -> (256,) embedding.

        The VAD mask is derived from the detached signal and applied as a
        constant index: it is piecewise-constant in the waveform, so gradients
        flow correctly through every sample that survives the trim.
        """
        x = self.resample(wav24)
        x = self.normalize_volume(x)
        if trim:
            got = vad_mask_for(x.detach().numpy())
            if got is not None:
                mask, n_keep = got
                x = x[:n_keep][mask]
        n = x.shape[-1]
        if n < HOP * 8:
            return torch.zeros(256, dtype=x.dtype)
        wav_slices, mel_slices = self.partial_slices(n)
        need = wav_slices[-1].stop
        if need >= n:
            x = F.pad(x, (0, need - n))
        m = self.mel(x)
        mels = torch.stack([m[s.start:s.stop] for s in mel_slices])
        _, (hidden, _) = self.lstm(mels)
        raw = F.relu(self.linear(hidden[-1]))
        partials = raw / (raw.norm(dim=1, keepdim=True) + 1e-9)
        e = partials.mean(dim=0)
        return e / (e.norm() + 1e-9)


def vad_mask_for(wav16):
    """The silence-trim mask that resemblyzer applies, as a constant tensor.

    `trim_long_silences` returns only the kept samples, so the mask cannot be
    recovered from its output. This reproduces its logic exactly (same VAD
    mode, same moving average, same dilation) to get the mask itself, which we
    then apply to the differentiable signal. Skipping this step costs real
    accuracy — the clone drops to cosine 0.93 on clips with long pauses —
    because silence changes the LSTM's partial-window alignment.

    wav16: 1-D numpy float32 at 16 kHz, already volume-normalized.
    """
    import struct
    import webrtcvad
    from scipy.ndimage import binary_dilation
    from resemblyzer.hparams import (vad_window_length, vad_moving_average_width,
                                     vad_max_silence_length)

    spw = (vad_window_length * SR_ENC) // 1000
    n_keep = len(wav16) - (len(wav16) % spw)
    w = wav16[:n_keep]
    if n_keep == 0:
        return None
    pcm = struct.pack("%dh" % len(w), *(np.round(w * INT16_MAX)).astype(np.int16))
    vad = webrtcvad.Vad(mode=3)
    flags = [vad.is_speech(pcm[s * 2:(s + spw) * 2], sample_rate=SR_ENC)
             for s in range(0, len(w), spw)]
    flags = np.array(flags, dtype=float)

    width = vad_moving_average_width
    padded = np.concatenate((np.zeros((width - 1) // 2), flags,
                            np.zeros(width // 2)))
    c = np.cumsum(padded, dtype=float)
    c[width:] = c[width:] - c[:-width]
    mask = np.round(c[width - 1:] / width).astype(bool)
    mask = binary_dilation(mask, np.ones(vad_max_silence_length + 1))
    mask = np.repeat(mask, spw)
    return torch.from_numpy(mask), n_keep


def verify(n=3, use_ref_clips=True):
    """The clone is only trustworthy if it reproduces the official embedding.

    Prints cosine(official, clone) on real audio. Anything below ~0.99 means
    the gradient direction is being computed for the wrong objective and the
    Phase 5 result should be discarded.
    """
    import soundfile as sf
    from resemblyzer import VoiceEncoder, preprocess_wav
    import evalset

    enc = VoiceEncoder("cpu", verbose=False)
    tenc = TorchEncoder()
    files = evalset.all_clips()[:n] if use_ref_clips else []
    cos = []
    print(f"{'clip':14s} {'cosine(official, torch clone)':>30s}")
    for f in files:
        wav, sr = sf.read(f, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR_IN:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR_IN)
        ref = enc.embed_utterance(preprocess_wav(wav, source_sr=SR_IN))
        with torch.no_grad():
            mine = tenc.embed(torch.from_numpy(wav)).numpy()
        c = float(np.dot(ref, mine) /
                  (np.linalg.norm(ref) * np.linalg.norm(mine) + 1e-9))
        cos.append(c)
        print(f"{f.split('/')[-1]:14s} {c:30.5f}")
    print(f"{'mean':14s} {np.mean(cos):30.5f}")
    return float(np.mean(cos))


if __name__ == "__main__":
    verify()
