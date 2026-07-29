"""The search space.

This is the most important design decision in the whole assignment, so it
gets its own file and a long comment.

Two facts about Kokoro constrain what a sane search space looks like:

1. A style tensor is 510 rows x 256 dims, and synthesizing a chunk of text
   uses exactly ONE row: `pack[len(phonemes) - 1]`. So perturbing rows
   independently (what starter/search.py's `randn_like` does) optimizes the
   handful of rows your eval sentences happen to hit and fills every other
   row with noise. The hidden scorer uses sentences of unknown length, so
   that is a direct route to a great local score and a terrible real one.
   => Every perturbation we make is BROADCAST IDENTICALLY ACROSS ALL 510 ROWS.

2. The 256 dims are two functionally different halves (confirmed in
   kokoro/model.py):
       ref_s[:, :128]  -> decoder            (timbre, formants, voice quality)
       ref_s[:, 128:]  -> prosody predictor  (durations, F0, energy)
   => The halves get separate blend weights, separate bases, separate step
      sizes and separate regularization. Damage in the prosody half is what
      breaks intelligibility; identity lives mostly in the timbre half.

The parameterization:

    V(theta)[r, 0, :128] = sum_k softmax(a_t)[k] * Vk[r, 0, :128]  +  B_t @ c_t
    V(theta)[r, 0, 128:] = sum_k softmax(a_p)[k] * Vk[r, 0, 128:]  +  B_p @ c_p

  * The convex blend over the top-K stock voices carries each stock voice's
    natural variation ACROSS rows, so all 510 rows stay plausible for any
    sentence length, for free.
  * B_t / B_p are PCA bases fitted on the 54 stock voices, scaled so a
    coefficient of 1.0 equals one standard deviation of real inter-speaker
    variation. Searching there instead of raw 128-dim Euclidean space means
    every step moves along a direction the frozen decoder already knows how
    to interpret, and CMA-ES gets a well-conditioned, unit-scaled problem.

Total dimensionality: 2K + D_t + D_p ~ 38, versus 130,560 raw.
"""
import numpy as np
import torch

import paths
import synth

ROW_LO, ROW_HI = 8, 260      # rows real sentences actually land in


def load_stock():
    """name -> (510,1,256) float32 tensor."""
    return synth.stock_voices()


def _pca(M, n_comp):
    """M: (n_voices, dim). Returns (dim, n_comp) basis scaled by std, and mean."""
    mu = M.mean(axis=0)
    X = M - mu
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    n_comp = min(n_comp, Vt.shape[0])
    # scale each direction by its standard deviation across stock voices, so
    # a coefficient of 1.0 == 1 sigma of genuine inter-speaker variation
    sd = S[:n_comp] / np.sqrt(max(len(M) - 1, 1))
    B = (Vt[:n_comp] * sd[:, None]).T          # (dim, n_comp)
    return B.astype(np.float32), mu.astype(np.float32), (S ** 2 / (S ** 2).sum())


class VoiceSpace:
    def __init__(self, stock, top_names, n_comp_t=12, n_comp_p=8):
        self.names = list(top_names)
        self.K = len(self.names)
        self.n_comp_t = n_comp_t
        self.n_comp_p = n_comp_p

        V = np.stack([stock[n].detach().cpu().numpy().astype(np.float32)
                      for n in self.names])            # (K,510,1,256)
        V = V[:, :, 0, :]                               # (K,510,256)
        self.A_t = np.ascontiguousarray(V[:, :, :128])  # (K,510,128)
        self.A_p = np.ascontiguousarray(V[:, :, 128:])

        # PCA over ALL 54 stock voices (not just top-K): more directions of
        # real speaker variation than the shortlist alone would give.
        allv = np.stack([stock[n].detach().cpu().numpy().astype(np.float32)[:, 0, :]
                         for n in sorted(stock)])       # (54,510,256)
        prof = allv[:, ROW_LO:ROW_HI, :].mean(axis=1)   # (54,256) per-speaker mean
        self.B_t, self.mu_t, self.ev_t = _pca(prof[:, :128], n_comp_t)
        self.B_p, self.mu_p, self.ev_p = _pca(prof[:, 128:], n_comp_p)

    # ------------------------------------------------------------ layout
    @property
    def dim(self):
        return 2 * self.K + self.n_comp_t + self.n_comp_p

    def split(self, theta):
        theta = np.asarray(theta, dtype=np.float64).ravel()
        K, Dt = self.K, self.n_comp_t
        a_t = theta[:K]
        a_p = theta[K:2 * K]
        c_t = theta[2 * K:2 * K + Dt]
        c_p = theta[2 * K + Dt:2 * K + Dt + self.n_comp_p]
        return a_t, a_p, c_t, c_p

    @staticmethod
    def softmax(a, temp=1.0):
        a = np.asarray(a, dtype=np.float64) / temp
        a = a - a.max()
        e = np.exp(a)
        return e / (e.sum() + 1e-12)

    def theta0(self, anchor=None):
        """Start at the single best stock voice, zero delta."""
        a_t = np.full(self.K, -4.0)
        a_p = np.full(self.K, -4.0)
        i = self.names.index(anchor) if anchor in self.names else 0
        a_t[i] = 4.0
        a_p[i] = 4.0
        return np.concatenate([a_t, a_p,
                               np.zeros(self.n_comp_t),
                               np.zeros(self.n_comp_p)])

    def theta_from_weights(self, w_t, w_p, c_t=None, c_p=None, temp=1.0):
        w_t = np.clip(np.asarray(w_t, dtype=np.float64), 1e-6, None)
        w_p = np.clip(np.asarray(w_p, dtype=np.float64), 1e-6, None)
        return np.concatenate([
            np.log(w_t / w_t.sum()) * temp,
            np.log(w_p / w_p.sum()) * temp,
            np.zeros(self.n_comp_t) if c_t is None else np.asarray(c_t, float),
            np.zeros(self.n_comp_p) if c_p is None else np.asarray(c_p, float),
        ])

    # ------------------------------------------------------------ decode
    def decode(self, theta, as_tensor=True):
        a_t, a_p, c_t, c_p = self.split(theta)
        w_t = self.softmax(a_t)
        w_p = self.softmax(a_p)
        base_t = np.tensordot(w_t, self.A_t, axes=(0, 0))       # (510,128)
        base_p = np.tensordot(w_p, self.A_p, axes=(0, 0))
        if self.n_comp_t:
            base_t = base_t + (self.B_t @ c_t)[None, :]         # broadcast: all rows
        if self.n_comp_p:
            base_p = base_p + (self.B_p @ c_p)[None, :]
        V = np.concatenate([base_t, base_p], axis=1).astype(np.float32)
        V = V[:, None, :]                                       # (510,1,256)
        return torch.from_numpy(V) if as_tensor else V

    def delta_norms(self, theta):
        """RMS size of the off-manifold part, in units of stock-voice sigma."""
        _, _, c_t, c_p = self.split(theta)
        nt = float(np.sqrt((c_t ** 2).sum() / max(len(c_t), 1)))
        npp = float(np.sqrt((c_p ** 2).sum() / max(len(c_p), 1)))
        return nt, npp

    def describe_theta(self, theta, top=4):
        a_t, a_p, c_t, c_p = self.split(theta)
        w_t, w_p = self.softmax(a_t), self.softmax(a_p)
        def fmt(w):
            o = np.argsort(w)[::-1][:top]
            return ", ".join(f"{self.names[i]}:{w[i]:.2f}" for i in o if w[i] > 0.01)
        nt, npp = self.delta_norms(theta)
        return (f"timbre[{fmt(w_t)}] |dt|={nt:.2f}sd  "
                f"prosody[{fmt(w_p)}] |dp|={npp:.2f}sd")
