"""Two personalized-aggregation baselines from the literature, adapted to our hospital graphs (torch-free so they can be tested).

``fedamp_weights``  HeurFedAMP (Huang et al., AAAI 2021, arXiv 2007.03797, eq. 8): hospital i keeps a fixed share
    ``self_weight`` of its own model and spreads the rest over the other hospitals by a softmax of the COSINE
    similarity between flattened model parameters, ``xi_ij = exp(sigma cos(w_i, w_j)) / sum_{h != i} exp(sigma cos(w_i, w_h))
    * (1 - self_weight)``. (The paper also trains each client with a proximal pull toward its personalized cloud model;
    the strategy sets ``proximal_mu`` for that.)

``fedgta_*``  FedGTA (Li et al., PVLDB 2023, github.com/xkLi-Allen/FedGTA), adapted. In the official code every client, after local
    training, (1) takes its model's softmax outputs as soft labels for the unlabeled nodes and the true labels for the training
    nodes, (2) runs non-parametric label propagation for ``lp_prop`` steps (alpha 0.5, symmetric-normalised adjacency with self
    loops), (3) uploads the origin moments of the propagated label distribution (``num_moments`` of them) and a degree-weighted
    information-entropy confidence. The server weights client j for client i by that confidence if cos(moments_i, moments_j) >
    ``gm_alpha`` and averages (``federated/fedgta/fedgta_server.py``). DEVIATIONS here: our supervised unit is a (patient, organism,
    antibiotic) test, not a node, so the "nodes" are the organism-antibiotic PAIRS of a hospital (two pairs are adjacent when they
    share an organism or an antibiotic); a pair's label is the mean of its train labels (true) and its validation predictions (soft);
    the propagation is dense because a hospital has a few hundred pairs; test rows are never used.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- HeurFedAMP
def flatten(weights) -> np.ndarray:
    return np.concatenate([np.asarray(w, dtype=np.float64).ravel() for w in weights])


def fedamp_weights(models, self_weight: float = 0.5, sigma: float = 10.0) -> np.ndarray:
    """Row-stochastic (n, n) mixing matrix from the cosine similarity of the hospitals' parameters (see module doc)."""
    n = len(models)
    if n == 1:
        return np.ones((1, 1))
    if not 0.0 <= self_weight <= 1.0:
        raise ValueError(f"self_weight must be in [0, 1], got {self_weight}")
    V = np.stack([flatten(m) for m in models])
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    C = V @ V.T
    W = np.zeros((n, n))
    for i in range(n):
        z = sigma * C[i]
        z[i] = -np.inf
        z = z - z[np.isfinite(z)].max()
        e = np.exp(z)
        W[i] = (1.0 - self_weight) * e / e.sum()
        W[i, i] = self_weight
    return W


# -------------------------------------------------------------------- FedGTA
def pair_adjacency(org, abx):
    """(symmetric-normalised adjacency with self loops, neighbour counts) over organism-antibiotic pair nodes: pairs sharing an
    organism or an antibiotic are neighbours. ``org`` / ``abx`` are the integer ids of each pair node."""
    org, abx = np.asarray(org), np.asarray(abx)
    A = ((org[:, None] == org[None, :]) | (abx[:, None] == abx[None, :])).astype(np.float64)   # includes the diagonal
    d = A.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return A * dinv[:, None] * dinv[None, :], d - 1.0


def label_propagation(adj: np.ndarray, y0: np.ndarray, steps: int = 5, alpha: float = 0.5) -> np.ndarray:
    """FedGTA's non-parametric propagation: ``Y <- alpha * A Y + (1 - alpha) * Y0`` repeated ``steps`` times."""
    y = y0.copy()
    for _ in range(steps):
        y = alpha * (adj @ y) + (1.0 - alpha) * y0
    return y


def moments_and_confidence(adj: np.ndarray, deg: np.ndarray, y0: np.ndarray, steps: int = 5, alpha: float = 0.5,
                           num_moments: int = 13, temperature: float = 20.0):
    """(moment vector, confidence) of one hospital, as the official FedGTA client computes them.
    ``y0`` is (n_pairs, 2): the soft label distribution of every pair node."""
    out = label_propagation(adj, y0, steps, alpha)
    dist = out / np.maximum(out.sum(1, keepdims=True), 1e-12)                      # propagated label distribution
    mom = np.concatenate([(dist ** k).mean(axis=0) for k in range(1, num_moments + 1)])
    z = out / temperature
    z = np.exp(z - z.max(1, keepdims=True))
    dis = z / z.sum(1, keepdims=True)                                               # tempered softmax (confidence only)
    conf = deg.sum() * dis.shape[1] * np.exp(-1.0) + float((deg * (dis * np.log(dis + 1e-8)).sum(1)).sum())
    return mom, float(conf)


def fedgta_weights(moments, confidences, gm_alpha: float = 0.65, threshold: str = "fixed") -> np.ndarray:
    """Row-stochastic mixing matrix: hospital i averages the hospitals j with cos(m_i, m_j) > threshold, each weighted by its
    confidence. ``threshold='fixed'`` uses ``gm_alpha`` (the published default 0.65); ``'median'`` uses the median
    off-diagonal similarity of the round, so roughly half of the other hospitals are accepted (a variant that does not
    depend on the scale of the similarities). Hospital i always accepts itself."""
    M = np.stack([np.asarray(m, dtype=np.float64) for m in moments])
    n = len(M)
    c = np.asarray(confidences, dtype=np.float64)
    c = np.where(np.isfinite(c) & (c > 0), c, 0.0)
    if n == 1:
        return np.ones((1, 1))
    Mn = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    S = Mn @ Mn.T
    off = S[~np.eye(n, dtype=bool)]
    thr = float(np.median(off)) if threshold == "median" else float(gm_alpha)
    W = np.zeros((n, n))
    for i in range(n):
        accept = (S[i] > thr) | (np.arange(n) == i)
        w = np.where(accept, c, 0.0)
        if w.sum() <= 1e-12:                                   # no usable confidence: equal weights over the accepted set
            w = accept.astype(np.float64)
        W[i] = w / w.sum()
    return W
