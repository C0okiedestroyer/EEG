"""Representational similarity analysis (RSA) of the nine possible rounds, such as Rock against Paper."""

from itertools import combinations

import numpy as np
import pandas as pd

import config
from pipeline.utils import save_npz

STATES = tuple(f"{own}-{opp}" for own in "RPS" for opp in "RPS")
STATE_PAIRS = tuple(combinations(range(len(STATES)), 2))
WINS = {"R-S", "P-R", "S-P"}


def build_model_rdms():
    """Say for every two kinds of round whether they differ (1) or match (0) in own move, opponent move, and result."""
    own = [s[0] for s in STATES]
    opp = [s[2] for s in STATES]
    result = ["Draw" if s[0] == s[2] else ("Win" if s in WINS else "Loss") for s in STATES]
    return {
        name: np.array([labels[i] != labels[j] for i, j in STATE_PAIRS], dtype=float)
        for name, labels in (("Own Move", own), ("Opponent Move", opp), ("Game Outcome", result))
    }


def _state_patterns(X, states):
    """Average the rounds of each kind and remove the pattern that all nine kinds share."""
    patterns = np.array([X[states == s].mean(axis=0) if np.any(states == s) else np.full(X.shape[1], np.nan) for s in STATES])
    return patterns - np.nanmean(patterns, axis=0)


def compute_neural_rdm(X, states, blocks):
    """Return how different the scalp patterns of every two kinds of round are (1 minus correlation).

    One pattern always comes from even blocks and the other from odd blocks. Noise that only one half contains
    therefore cannot make two kinds of round look alike.
    """
    even = _state_patterns(X[blocks % 2 == 0], states[blocks % 2 == 0])
    odd = _state_patterns(X[blocks % 2 == 1], states[blocks % 2 == 1])
    corr = np.corrcoef(even, odd)[: len(STATES), len(STATES) :]
    return np.array([1.0 - (corr[i, j] + corr[j, i]) / 2.0 for i, j in STATE_PAIRS])


def score_models(rdm, models):
    """Return how much more alike two kinds of round are when they share a property than when they share nothing.

    Two different kinds of round share the own move, the opponent move, the result, or nothing, and never two of
    these. So each property can be compared with the same pairs that share nothing.
    """
    shares_nothing = np.all(list(models.values()), axis=0)
    return [np.nanmean(rdm[shares_nothing]) - np.nanmean(rdm[model == 0]) for model in models.values()]


def run(pair_id, player, force=False):
    """Score the three models in every 250 ms bin for one player."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    out_path = p_dir / f"{pair_id}_{player}_rsa.npz"
    if not force and out_path.exists():
        print(f"[rsa] Skipping {pair_id}/{player} (cached).")
        return

    meta = pd.read_csv(p_dir / f"{pair_id}_{player}_trial_metadata.csv")
    with np.load(p_dir / f"{pair_id}_{player}_binned.npz") as data:
        X = data["X_binned"].astype(float)
    states, blocks = meta["joint_state"].to_numpy(), meta["block"].to_numpy()

    rdms = np.array([compute_neural_rdm(X[:, :, b], states, blocks) for b in range(X.shape[2])])
    models = build_model_rdms()
    scores = np.array([score_models(rdm, models) for rdm in rdms]).T
    save_npz(out_path, rdms=rdms, scores=scores, model_names=np.array(list(models)))
    print(f"[rsa] Done {pair_id}/{player}.")
