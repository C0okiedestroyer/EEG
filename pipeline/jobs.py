"""Check inputs and run the notebook steps one player at a time."""

import config
from pipeline import decode, group, outcomes, preprocess, report, rsa, split, validation
from pipeline.utils import run_step_isolated

STEPS = ("Split", "ICA", "LDA", "RSA", "HTML report", "Group", "Muscle removal", "Outcomes")
REFERENCE_STEPS = ("Split", "LDA", "HTML report", "Group")


def select_pairs(text):
    """Accept 01, 02 or the full pair names. Keep the study order."""
    if text == "all":
        return config.ALL_VALID_PAIRS
    names = {item.strip().removeprefix("sub-").zfill(2) for item in text.split(",")}
    pairs = tuple(p for p in config.ALL_VALID_PAIRS if p[4:] in names)
    if len(pairs) != len(names):
        raise ValueError("Check the pair numbers. The study excludes 10, 23 and 24.")
    return pairs


def check_selection(steps, pair, player, run_for):
    """Validate the notebook settings before writing any files."""
    if pair not in config.ALL_VALID_PAIRS or player not in config.PLAYERS:
        raise ValueError("Check PAIR and PLAYER.")
    if run_for not in ("This player", "Both players", "Selected group"):
        raise ValueError("RUN_FOR must be 'This player', 'Both players' or 'Selected group'.")
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"Unknown steps: {sorted(unknown)}")
    if config.AUTHOR_MODE and set(steps) - set(REFERENCE_STEPS):
        raise ValueError("Paper mode only supports Split, LDA, HTML report and Group.")


def preview(steps, pair, player, group_pairs, run_for, *, refit=False, only_missing=False):
    """Check all settings first. Recheck dependencies after earlier jobs have run."""
    check_selection(steps, pair, player, run_for)
    group.folder_for(group_pairs)
    config.phase_bins()
    players = (player,) if run_for == "This player" else config.PLAYERS
    plans = {}
    for step in steps:
        pairs = group_pairs if step == "Group" or run_for == "Selected group" else (pair,)
        action = "Update" if only_missing else "Recompute"
        if step == "ICA":
            action = "Fit new ICA" if refit else "Reapply saved ICA"
        plans[step] = plan(step, pairs, players, action)
    return plans


def check_example(pair, will_split):
    """Stop before opening EEG when the selected example is unavailable."""
    for path in config.get_pair_paths(pair).values():
        if not path.is_file():
            raise FileNotFoundError(f"Check RPS_BIDS_ROOT. Missing {path}")
    if not will_split:
        for player in config.PLAYERS:
            reason = split.cache_issue(pair, player)
            if reason:
                raise ValueError(f"{pair}/{player} · {reason}. Set RERUN_SPLIT = True for this pair in Step 2.")


def player_status(pair):
    """Summarise the individual steps for the two players side by side."""
    status = {}
    for step in (REFERENCE_STEPS if config.AUTHOR_MODE else STEPS):
        if step in ("Group", "Muscle removal", "Outcomes"):
            continue
        tasks = plan(step, (pair,), config.PLAYERS)
        labels = {"Reuse": "Saved", "HTML report": "Set RERUN_REPORT", "LDA": "Set RERUN_LDA",
                  "RSA": "Set RERUN_RSA", "Split": "Set RERUN_SPLIT"}
        actions = [labels.get(action, action) for _, _, action in tasks]
        status[step] = actions * 2 if step == "Split" else actions
    return status


def run_selected(steps, pair, player, group_pairs, run_for, *, refit=False, only_missing=False):
    args = (pair, player, group_pairs, run_for)
    options = dict(refit=refit, only_missing=only_missing)
    plans = preview(steps, *args, **options)
    for i, step in enumerate(steps):
        tasks = plans[step] if i == 0 else preview([step], *args, **options)[step]
        print(step, "·", len(tasks), "planned")
        run(step, tasks)


def action_for(step, pair, player, action):
    """Use the pipeline's own cache checks when preparing the preview."""
    if step == "Split":
        return "Reuse" if action == "Update" and split.is_cached(pair) else "Split"
    if not split.is_cached(pair):
        return "Needs Split"
    if step == "ICA":
        if action == "Fit new ICA":
            return action
        state = preprocess.cache_action(pair, player)
        if state == "skip" and action == "Update":
            return "Reuse"
        if state == "review":
            return "Needs review of saved ICA exclusions"
        if state == "fit":
            return "Needs a new ICA fit"
        return "Reapply saved ICA"

    if not config.AUTHOR_MODE and preprocess.cache_action(pair, player) != "skip":
        return "Needs ICA"
    if step == "LDA":
        saved = decode.is_cached(pair, player)
    elif step == "RSA":
        saved = rsa.is_cached(pair, player)
    elif not decode.is_cached(pair, player):
        return "Needs LDA"
    elif step == "Group":
        return "Ready"
    elif step == "HTML report":
        saved = report.is_cached(pair, player)
    elif step == "Outcomes":
        saved = outcomes.is_cached(pair, player)
    elif step == "Muscle removal":
        if not validation.has_muscle_pair(pair):
            return "No complete muscle pair"
        saved = validation.is_cached(pair, player)
    else:
        raise ValueError(f"Unknown step {step}")
    return "Reuse" if action == "Update" and saved else step


def plan(step, pairs, players, action="Update"):
    if step not in (REFERENCE_STEPS if config.AUTHOR_MODE else STEPS):
        raise ValueError(f"{step} is unavailable in this mode.")
    if not pairs or not players or not set(players) <= set(config.PLAYERS):
        raise ValueError("Choose at least one pair and one player.")
    group.folder_for(pairs)
    if step == "Group":
        players = config.PLAYERS
    if step == "Split":
        players = ("both",)
    return [(p, player, action_for(step, p, player, action)) for p in pairs for player in players]


def run(step, jobs, progress=print):
    """Check all recordings for this step before processing the first one."""
    for pair, player, task in jobs:
        if task.startswith("Needs"):
            raise ValueError(f"{step} for {pair}/{player} cannot run. {task}.")
    if step == "Group":
        pairs = tuple(dict.fromkeys(pair for pair, _, _ in jobs))
        progress(f"Calculating group results for {len(pairs)} pairs.")
        group.run(pairs)
        progress(f"Saved to {group.folder_for(pairs)}")
        return

    for i, (pair, player, task) in enumerate(jobs, 1):
        progress(f"{i}/{len(jobs)}   {pair}   {player}   {task}")
        if task in ("Reuse", "No complete muscle pair"):
            continue
        if task == "Split":
            split.run(pair, force=True)
        elif task in ("Reapply saved ICA", "Fit new ICA"):
            preprocess.run_isolated(pair, player, force=task == "Fit new ICA",
                                    reapply_only=task == "Reapply saved ICA")
        elif task == "LDA":
            decode.run_isolated(pair, player, force=True)
        elif task == "RSA":
            rsa.run_isolated(pair, player, force=True)
        elif task == "HTML report":
            report.run(pair, player, force=True)
        elif task == "Muscle removal":
            run_step_isolated("validation", pair, player)
        elif task == "Outcomes":
            run_step_isolated("outcomes", pair, player)
        else:
            raise ValueError(f"Unknown action {task}")
