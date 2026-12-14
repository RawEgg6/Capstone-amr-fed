"""Offline tests for the FedAMP-style / FedGTA-style weights and the rule-only split (numpy only): python tests/test_pfl_baselines.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from amr_fed.data_loader import ABX, ORG, PK
from amr_fed.federated import shift_runs as S
from amr_fed.federated.pfl_baselines import (fedamp_weights, fedgta_weights, label_propagation, moments_and_confidence,
                                             pair_adjacency)


def _models():
    rng = np.random.default_rng(0)
    base = [rng.normal(size=(6, 4)), rng.normal(size=5)]
    near = [b + 0.01 * rng.normal(size=b.shape) for b in base]
    far = [-b for b in base]
    return [base, near, far]


def test_fedamp_rows_sum_to_one_and_self_weight() -> None:
    W = fedamp_weights(_models(), self_weight=0.5, sigma=10.0)
    assert np.allclose(W.sum(1), 1.0) and np.allclose(np.diag(W), 0.5) and (W >= 0).all()


def test_fedamp_prefers_similar_models() -> None:
    W = fedamp_weights(_models(), self_weight=0.5, sigma=10.0)
    assert W[0, 1] > W[0, 2]          # model 1 is a near copy of 0, model 2 is its negative


def test_fedamp_sigma_zero_is_equal_neighbours() -> None:
    W = fedamp_weights(_models(), self_weight=0.4, sigma=0.0)
    assert np.allclose(W[0, 1], W[0, 2]) and np.allclose(W[0, 1], 0.3)


def test_pair_adjacency_and_propagation() -> None:
    adj, deg = pair_adjacency([0, 0, 1], [0, 1, 1])      # pairs (0,0) (0,1) (1,1): 0~1 share org, 1~2 share abx, 0~2 share nothing
    assert np.allclose(adj, adj.T) and deg.tolist() == [1.0, 2.0, 1.0]
    y0 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    out = label_propagation(adj, y0, steps=3)
    assert np.allclose(out.sum(1), out.sum(1)[0], atol=0.6) and out.shape == (3, 2)


def test_moments_fixed_length_and_confidence_finite() -> None:
    rng = np.random.default_rng(1)
    for n in (5, 40):
        org = rng.integers(0, 4, n)
        adj, deg = pair_adjacency(org, np.arange(n))
        p = rng.random(n)
        m, c = moments_and_confidence(adj, deg, np.stack([1 - p, p], 1), num_moments=13)
        assert m.shape == (26,) and np.isfinite(c)


def test_fedgta_weights_threshold_and_confidence() -> None:
    moms = [np.array([1.0, 0.0]), np.array([0.99, 0.1]), np.array([0.0, 1.0])]
    W = fedgta_weights(moms, [1.0, 3.0, 1.0], gm_alpha=0.65)
    assert np.allclose(W.sum(1), 1.0)
    assert W[0, 2] == 0.0 and np.isclose(W[0, 1], 0.75)       # hospital 2 rejected, 1 has three times the confidence
    Wm = fedgta_weights(moms, [1.0, 1.0, 1.0], threshold="median")
    assert np.allclose(Wm.sum(1), 1.0) and (np.diag(Wm) > 0).all()


def test_rule_only_split_flips_only_group_one_and_keeps_case_mix() -> None:
    rng = np.random.default_rng(2)
    rows = [{PK: f"p{p}", ORG: "o", ABX: a, "label": int(rng.random() < 0.3)} for p in range(400) for a in ("a0", "a1", "a2", "a3")]
    df = pd.DataFrame(rows)
    out = S.rule_df(df, 0.5)
    g = S._patient_group(df[PK])
    changed = (out["label"].to_numpy() != df["label"].to_numpy())
    assert not changed[g == 0].any() and changed[g == 1].any()
    assert changed.sum() == int((g == 1).sum() / 2)                           # half of the 4 antibiotics inverted for group 1
    assert (out[[PK, ORG, ABX]].to_numpy() == df[[PK, ORG, ABX]].to_numpy()).all()
    d2, part = S.build("rule25", df)
    assert S.kind("rule25") == "concept" and len(d2) == len(df)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
