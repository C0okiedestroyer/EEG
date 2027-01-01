"""Sanity checks for one player. The figures across all players are in check_figures.py."""

import mne
import numpy as np

import config
from pipeline import decode
from pipeline.last_result import LOSS, WIN, label_results
from pipeline.preprocess import is_valid_ica, preprocess_base
from pipeline.utils import load_events, save_npz

SHUFFLE_TARGETS = ("own_resp", "opp_resp")
BLINK_CHANNELS = ("Fp1", "Fp2")


def check_trials(pair_id, meta):
    """Stop if the trial table does not match the experiment or labels point to the wrong round."""
    own, opp, block = (meta[key].to_numpy() for key in ("own_resp", "opp_resp", "block"))
    assert len(meta) == 480, f"{pair_id}: expected 480 rounds, found {len(meta)}"
    assert (np.bincount(block) == 40).all(), f"{pair_id}: every block should have 40 rounds"
    assert set(own) | set(opp) <= {0, 1, 2, 3}, f"{pair_id}: unknown move code"
    for now, prev in ((own, meta["own_prev_resp"].to_numpy()), (opp, meta["opp_prev_resp"].to_numpy())):
        same_block = block[1:] == block[:-1]
        assert (prev[1:][same_block] == now[:-1][same_block]).all(), f"{pair_id}: previous move is not the last round"
        assert (prev[1:][~same_block] == 0).all() and prev[0] == 0, f"{pair_id}: previous move crosses a break"


def check_results(pair_id, player, meta):
    """Stop if our win and loss labels disagree with the score in the data set."""
    labels = label_results(meta)
    won, lost = (2, 3) if player == "player1" else (3, 2)
    played = (meta["own_resp"] > 0) & (meta["opp_resp"] > 0)
    for label, code in ((WIN, won), (LOSS, lost)):
        assert ((labels == label) == (played & (meta["outcome"] == code))).all(), f"{pair_id}/{player}: wrong results"


def check_signal(name, raw, phase_epochs):
    """Stop if the cleaned recording is incomplete, damaged, or not referenced as described."""
    data = raw.get_data(picks="eeg")
    assert data.shape[0] == 64 and raw.info["sfreq"] == config.RESAMPLE_SFREQ, f"{name}: wrong channels or rate"
    assert np.isfinite(data).all() and (data.std(axis=1) > 0).all(), f"{name}: missing values or a flat channel"
    assert np.abs(data.mean(axis=0)).max() < 1e-7, f"{name}: average reference is off by more than 0.1 uV"
    for phase, ep in phase_epochs.items():
        assert len(ep) == 480, f"{name}: lost rounds in {phase}"
        before = ep.get_data(picks="eeg")[:, :, ep.times <= 1e-6]
        assert np.abs(before.mean(axis=2)).max() < 1e-9, f"{name}: baseline of {phase} is not zero"


def check_folds(name, y, blocks):
    """Stop if a fold misses a move or if a held-out block also appears in training."""
    played = y > 0
    y = y[played]
    fold_ids = decode.make_balanced_folds(y) if blocks is None else decode.make_block_folds(blocks[played])
    for f in np.unique(fold_ids):
        test = fold_ids == f
        assert set(y[test]) == set(y[~test]) == {1, 2, 3}, f"{name}: a move is missing in fold {f}"
        if blocks is not None:
            assert not set(blocks[played][test]) & set(blocks[played][~test]), f"{name}: block in training and test"


def _peak_to_peak(ep, picks):
    """Return the peak-to-peak range in uV for each round and channel."""
    return np.ptp(ep.get_data(picks=picks), axis=2) * 1e6


def run(pair_id, player, force=False):
    """Check one player and save the shuffled LDA, average ERPs, and noise measures."""
    name = f"{pair_id}_{player}"
    p_dir = config.get_player_deriv_dir(pair_id, player)
    out_path = p_dir / f"{name}_checks.npz"
    if not force and out_path.exists():
        print(f"[checks] Skipping {pair_id}/{player} (cached).")
        return

    with mne.use_log_level("WARNING"):
        events_df = load_events(pair_id)
        raw = mne.io.read_raw_fif(p_dir / f"{name}_clean_raw.fif", preload=True, verbose=False)
        phase_epochs = decode.create_phase_epochs(raw, events_df, player)
        before, _ = preprocess_base(mne.io.read_raw_fif(p_dir / f"{name}_split_raw.fif", preload=True, verbose=False))
        before_epochs = decode.create_phase_epochs(before, events_df, player)
    meta = phase_epochs["decision"].metadata
    check_trials(pair_id, meta)
    check_results(pair_id, player, meta)
    check_signal(name, raw, phase_epochs)
    ica = mne.preprocessing.read_ica(p_dir / f"{name}-ica.fif", verbose="ERROR")
    assert is_valid_ica(ica), f"{name}: the ICA broke down and damages the signal"

    results = {}
    for _, version, slices, shrinkage, hold_out in decode.LDA_VERSIONS:
        X = decode.bin_all_phases(phase_epochs, slices=slices)
        blocks = meta["block"].to_numpy() if hold_out else None
        for key in SHUFFLE_TARGETS:
            check_folds(f"{name} {key}", meta[key].to_numpy(), blocks)
            results[f"shuffled/{version}/{key}"] = decode.decode_target(
                X, meta[key].to_numpy(), blocks, shrinkage, shuffle=True
            )

    # The paper's recipe has no notch filter and no ICA. Comparing it with ours shows what the cleaning changes.
    X = decode.bin_all_phases(before_epochs)
    for key, _ in decode.DECODING_PANELS:
        results[f"uncleaned/{key}"] = decode.decode_target(X, meta[key].to_numpy())

    for phase, ep in phase_epochs.items():
        data = ep.get_data(picks="eeg") * 1e6
        results[f"erp/{phase}"] = data.mean(axis=0)
        results[f"erp_odd/{phase}"] = data[::2].mean(axis=0)
        results[f"erp_even/{phase}"] = data[1::2].mean(axis=0)
        results[f"times/{phase}"] = ep.times
    results["blink_range_before"] = _peak_to_peak(before_epochs["decision"], BLINK_CHANNELS).max(axis=1)
    results["blink_range_after"] = _peak_to_peak(phase_epochs["decision"], BLINK_CHANNELS).max(axis=1)
    # Many pipelines drop rounds with more than 150 uV in any channel. We only count them, since the paper keeps all.
    results["max_range_after"] = _peak_to_peak(phase_epochs["decision"], "eeg").max(axis=1)
    results["range_after"] = np.median(_peak_to_peak(phase_epochs["decision"], "eeg"), axis=1)
    save_npz(out_path, **results)
    print(f"[checks] Done {pair_id}/{player}.")
