"""Compact CMA-ES (Hansen's (mu/mu_w, lambda) variant), numpy only.

Written out rather than pip-installed so the whole search stays inside the
kit with no extra dependencies. Standard formulation: rank-based recombination,
cumulative step-size adaptation, rank-one + rank-mu covariance update.

Why CMA-ES rather than the random walk in starter/search.py: our search space
is ~38 correlated parameters (blend logits interact strongly with the PCA
delta coefficients). A random walk with one isotropic step size has to pick a
step that is simultaneously right for the logits and for the deltas, and it
throws away every rejected sample. CMA-ES learns the covariance — including
those cross-terms — and uses the whole population's ranking each generation.
"""
import numpy as np


class CMAES:
    def __init__(self, x0, sigma0=0.6, popsize=None, seed=0, bounds=None):
        self.n = n = len(x0)
        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.sigma = float(sigma0)
        self.rng = np.random.default_rng(seed)
        self.bounds = bounds                      # (lo, hi) arrays or None

        self.lam = int(popsize or (4 + np.floor(3 * np.log(n))))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)

        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.ds = (1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1)
                   + self.cs)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1,
                       2 * (self.mueff - 2 + 1 / self.mueff) /
                       ((n + 2) ** 2 + self.mueff))
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))

        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.gen = 0
        self._eig_gen = 0

    def _update_eigen(self):
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        vals, self.B = np.linalg.eigh(self.C)
        vals = np.maximum(vals, 1e-20)
        self.D = np.sqrt(vals)

    def ask(self):
        if self.gen - self._eig_gen > max(1, self.n // 10):
            self._update_eigen()
            self._eig_gen = self.gen
        self.z = self.rng.standard_normal((self.lam, self.n))
        self.y = (self.z * self.D) @ self.B.T
        X = self.mean + self.sigma * self.y
        if self.bounds is not None:
            lo, hi = self.bounds
            X = np.clip(X, lo, hi)
        self.X = X
        return X

    def tell(self, fitnesses):
        """fitnesses: higher is better (we negate internally)."""
        f = -np.asarray(fitnesses, dtype=np.float64)
        idx = np.argsort(f)[:self.mu]
        # recompute y from the (possibly clipped) points so bound handling
        # does not corrupt the covariance update
        y_sel = (self.X[idx] - self.mean) / self.sigma
        yw = self.w @ y_sel
        self.mean = self.mean + self.sigma * yw

        Cinv_yw = self.B @ ((self.B.T @ yw) / self.D)
        self.ps = ((1 - self.cs) * self.ps
                   + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinv_yw)
        ps_norm = np.linalg.norm(self.ps)
        self.gen += 1
        hsig = (ps_norm / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen))
                / self.chiN) < (1.4 + 2 / (self.n + 1))
        self.pc = ((1 - self.cc) * self.pc
                   + (np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
                      if hsig else 0.0))

        rank_mu = (y_sel * self.w[:, None]).T @ y_sel
        delta_h = (1 - hsig) * self.cc * (2 - self.cc)
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + delta_h * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= np.exp((self.cs / self.ds) * (ps_norm / self.chiN - 1))
        self.sigma = float(np.clip(self.sigma, 1e-4, 10.0))
        return idx[0]
