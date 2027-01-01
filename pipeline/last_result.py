"""Can the EEG still tell a won from a lost round while the player decides on the next move?"""

import mne
import numpy as np

import config
from pipeline.decode import bin_phase_epochs, decode_target
from pipeline.utils import build_trial_metadata, load_events, save_npz

WIN, LOSS = 1, 2
N_BINS = config.N_BINS_FEEDBACK + config.N_BINS_DECISION
CHANCE = 50.0


def label_results(meta):
    """Mark every round as won (1) or lost (2). Draws and rounds without a move get 0 and are left out."""
    own, opp = meta["own_resp"].to_numpy(), meta["opp_resp"].to_numpy()
    played = (own > 0) & (opp > 0)
    # Rock 1, Paper 2, Scissors 3: each move beats the one before it, and Rock beats Scissors.
    labels = np.select([(own - opp) % 3 == 1, (own - opp) % 3 == 2], [WIN, LOSS], default=0)
    return np.where(played, labels, 0)


def create_epochs(raw, meta):
    """Cut from the result on screen to the end of the next decision.

    The next Decision phase starts directly after Feedback, so a baseline just before it would already contain the
    result. We use the 200 ms before the result appears instead.
    """
    feedback_onsets = meta["onset"].to_numpy() + 4.0
    samples = raw.first_samp + np.round(feedback_onsets * raw.info["sfreq"]).astype(int)
    events = np.column_stack([samples, np.zeros(len(samples), dtype=int), np.ones(len(samples), dtype=int)])
    return mne.Epochs(
        raw, events, tmin=-0.2, tmax=3.02, baseline=(None, 0.0),
        preload=True, reject_by_annotation=False, verbose=False,
    )


def run(pair_id, player, force=False):
    """Decode win against loss for one player, always testing on two blocks the LDA has not seen."""
    p_dir = config.get_player_deriv_dir(pair_id, player)
    out_path = p_dir / f"{pair_id}_{player}_last_result.npz"
    if not force and out_path.exists():
        print(f"[last_result] Skipping {pair_id}/{player} (cached).")
        return

    meta = build_trial_metadata(load_events(pair_id), player)
    labels = label_results(meta)
    labels[meta["is_block_start"].shift(-1, fill_value=True).to_numpy()] = 0  # a break follows, not a decision
    with mne.use_log_level("WARNING"):
        raw = mne.io.read_raw_fif(p_dir / f"{pair_id}_{player}_clean_raw.fif", preload=True, verbose=False)
        X = bin_phase_epochs(create_epochs(raw, meta), N_BINS)
    blocks = meta["block"].to_numpy()
    save_npz(
        out_path,
        accuracy=decode_target(X, labels, blocks),
        accuracy_shuffled=decode_target(X, labels, blocks, shuffle=True),
        n_wins=(labels == WIN).sum(),
        n_losses=(labels == LOSS).sum(),
    )
    print(f"[last_result] Done {pair_id}/{player}.")
