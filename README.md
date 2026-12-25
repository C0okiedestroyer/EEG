# Rock-Paper-Scissors EEG replication (Team Zugvoegel)

**Maximilian Wohlfarth, Jost Klink and Patrick Ng · Milestone 3**

We use the recordings from [Moerel et al. (2025)](https://doi.org/10.1093/scan/nsaf101) to ask when a player's EEG carries information about their own move and their opponent's move. The timing matters. The opponent's choice appears on screen during Feedback. Reading it from EEG at that point tells us little about anticipating the choice.

Open [M3_Klink_Wohlfarth_Ng.ipynb](M3_Klink_Wohlfarth_Ng.ipynb). Choose your settings in the first code cell, then follow the numbered steps or use **Run All**. The defaults read saved results, preprocess one round and repeat one LDA window in memory. Steps 9 and 10 compare the pipelines and explore how long the previous outcome remains visible in EEG.

## Folder layout

The raw [OpenNeuro dataset ds006761](https://doi.org/10.18112/openneuro.ds006761.v1.0.0) and the files we generate sit next to the Git repository.

```text
Projekt/
├── data/ds006761/                    Raw BDF recordings, events and participants.tsv
├── derivatives/
│   ├── zugvoegel/
│   │   ├── sub-01/                   One folder per pair
│   │   │   ├── player1/              EEG, ICA, decoding, figures and HTML report
│   │   │   └── player2/
│   │   ├── validation/               Binned EEG and results of the checks
│   │   │   ├── features/             Retained rounds, EEG means and baselines
│   │   │   ├── without_muscle/       Feedback scores after removing muscle ICs
│   │   │   └── outcomes/             Baseline and win versus loss scores per player
│   │   ├── group/                    Group plots, tables and arrays
│   │   │   ├── group_samples.json    Pair IDs, player order, roles and muscle choices
│   │   │   └── subsets/              Separate results for selected pairs
│   │   └── archive_lda_v1/           Earlier team results, if available
│   ├── moerel_paper/                 Paper reconstruction with averages in training and testing
│   │   └── sub-01/player1/          Independent paper means and trial IDs (*_binned.npz)
│   └── moerel_author/                Earlier local run with single-trial training
└── EEG/
    ├── M3_Klink_Wohlfarth_Ng.ipynb
    ├── .gitignore
    ├── README.md
    ├── config.py                     Paths, included pairs and analysis settings
    ├── requirements.txt
    └── pipeline/
        ├── __init__.py
        ├── jobs.py                   Check inputs and run the selected steps
        ├── split.py                  Separate the two BioSemi boxes
        ├── preprocess.py             Reference, bad channels and blink removal
        ├── features.py               Epochs, baselines and time windows
        ├── lda.py                    Fit LDA and score held-out trials
        ├── decode.py                 Apply LDA to each player's four targets
        ├── rsa.py                    Compare the nine combinations of moves
        ├── rsa_variants.py           Repeat the RSA without baseline, without draws and with all models together
        ├── report.py                 Individual quality checks and HTML reports
        ├── group.py                  Group curves, paired comparisons and Bayes factors
        ├── validation.py             Compare saved decoders and check muscle activity
        ├── outcomes.py               Follow an outcome from Feedback to the next Decision
        └── utils.py                  Events, labels and per-player processes
```

## Pipeline summary

Each pair played 480 rounds. We divide each round into Decision (0 to 2 s), Response (2 to 4 s) and Feedback (4 to 5 s). We decode each player's own move and their opponent's move separately. We repeat the analysis with the moves from the previous round.

| Step | Our reconstruction of Moerel et al. (2025) | Team Zugvoegel | Why we made this choice |
|---|---|---|---|
| Split the recording | Box 2 belongs to player 1 and Box 1 to player 2. | Keep 64 scalp channels per player, apply the BioSemi montage and work at 256 Hz. | Separating the players keeps one person's EEG out of the other person's reference. |
| Bad channels and reference | Apply the common average reference (CAR), then interpolate bad channels. | Interpolate channels listed in `participants.tsv` before CAR. | This includes an estimate for each flagged channel in the reference. |
| Filtering and blinks | Use unfiltered EEG without ICA. | Fit JAMICA on a 1 to 100 Hz copy with 50 Hz line noise reduced by ZapLine. Exclude up to three blink components with ICLabel probability ≥ 0.80. Filter scalp EEG between 0.1 and 30 Hz for analysis. | Blinks can coincide with screen changes. We keep the cleaned recording unfiltered to examine muscle components separately. |
| Trials and baseline | Subtract the mean voltage from the 200 ms before each phase. | Keep those baselines. Label previous moves before rejecting trials, and reset them after breaks. | Dropping round 167 must not make round 166 the previous move for round 168. |
| Large artifacts | Keep trials with a valid target label. | For LDA, reject trials above both 250 µV peak-to-peak and the median plus six scaled median absolute deviations. Cap rejection at 15%. | A large voltage swing can dominate an average of just four trials. |
| LDA features | One mean per channel in each 250 ms window, with regularization 0.01. | Keep four 62.5 ms means per channel. Estimate noise across channels and across time separately. | A rise and fall can cancel in one long average. We want to keep their order and still make one prediction per window. |
| Training and testing | Within each of ten folds, form 20 four-trial averages per class for training and testing. | Train on individual trials. Score 500 four-trial averages per class in each held-out fold. Also hold out two whole blocks at a time. | We can check how much the result depends on sharing blocks between training and testing. |
| Group analysis | Compare all players with chance and winners with their opponents. | Keep the Cauchy prior (scale 0.707, minimum effect magnitude 0.5). Compare decoder changes within each pair. | Testing whether two methods differ asks a separate question from testing whether one beats chance. |
| Extension | The replication focuses on moves. | Compare the nine move combinations with representational similarity analysis (RSA). Decode the previous outcome with and without baseline subtraction, then exclude draws. | The baseline can contain the last Feedback screen. Removing draws tests whether EEG distinguishes winning from losing. |

### Which comparison answers which question?

- **Can we reproduce the pattern in the study?** The notebook's *Paper-style* column uses four-trial averages in both training and testing. Our Python reconstruction can differ from the original MATLAB analysis in preprocessing, folds and random draws.
- **Did our change help?** The original Zugvoegel decoder averaged the accuracies of four separate classifiers. The current decoder combines all four slices in one prediction. It uses a spatial penalty of 0.05 and temporal penalties of 1.0 during Decision and Response and 0.1 during Feedback. Test draws are also shared across time windows now. When the original results are available, `group/group_lda_change.csv` compares the same pairs and phases. We chose the settings on 15 pairs and checked them on the other 16. Earlier work used the full dataset, so we treat this as exploratory.
- **What else could explain the result?** We check opponent decoding before Feedback and hold out entire blocks. For the muscle check we test the same pairs using muscle components alone and again after removing them from scalp EEG. The four-trial averages require known labels, so the accuracy describes an offline analysis.

## Setup and usage

Open `EEG/` in WSL and select the `jamica-gpu` kernel. For a fresh environment, install the packages once.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Optional GPU support for fitting ICA in WSL
python -m pip install "jamica[gpu]"
```

We tested the saved-data workflow in single-threaded Windows Python 3.12.10 with MNE 1.13.2, NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.1 and scikit-learn 1.9.1. The notebook kept its WSL kernel settings. Verification used the existing ICA models and RSA results. Fitting JAMICA or calculating neural dissimilarities from scratch needs the corresponding packages in `requirements.txt`.

The default paths are `../data/ds006761` and `../derivatives`. Set `RPS_BIDS_ROOT` and `RPS_DERIV_ROOT` before launching Jupyter if your folders differ.

### Run only the RSA from the raw recordings

`python run_rsa.py --pairs 02` tests one pair, `python run_rsa.py` runs all 31. The script downloads each recording, splits it, fits the ICA and calculates the RSA with its three variants. It skips finished steps when you start it again. Allow about 84 GB for the recordings and 30 GB for the results.

### Choose the pipeline and recordings

Edit the first code cell, then choose **Run All**. Check the printed analysis, recordings and output folder before a long run. Set the rerun flags back to `False` afterwards.

| Flag | What it controls |
|---|---|
| `AUTHOR_MODE = False` | Use Zugvoegel, including the muscle check and extension. |
| `AUTHOR_MODE = True` | Use our Python reconstruction of the paper. Skip ICA, the team bandpass and trial rejection. Train and test on 20 four-trial averages per move per fold. |
| `PAIR`, `PLAYER` | Choose the example and the default recording to process. |
| `GROUP_PAIRS` | Use `"all"` or a list such as `"01, 02"`. This selects the group tables and figures. |
| `RUN_FOR` | Apply individual steps to `"This player"`, `"Both players"` of the example pair or both players of every pair in `"Selected group"`. |
| `RERUN_SPLIT` | Rebuild both players from the BDF. This changes a shared input to both pipelines. |
| `REAPPLY_ICA`, `REFIT_ICA` | Apply the saved exclusions or explicitly fit a new model. Choose at most one. |
| `RERUN_LDA`, `RERUN_RSA` | Calculate the move curves in Step 6 or the team similarity analysis in Step 7. |
| `RERUN_REPORT`, `RERUN_GROUP` | Rebuild the individual HTML report or combine both players of every selected pair. |
| `RERUN_MUSCLE` | Repeat the Step 9 removal check for eligible pairs. |
| `RERUN_OUTCOMES = True` | Repeat the Step 10 baseline and win versus loss analyses using the saved Zugvoegel features. The default reads saved scores. |
| `RERUN_RSA_VARIANTS = True` | Step 11. Calculate the RSA without baseline for both players of every pair in `GROUP_PAIRS`. The other two variants reuse the saved RSA. |
| `ONLY_MISSING = True` | Reuse current files in the selected steps. Explicit ICA actions and group calculations still run. |
| `CHECK_LDA = True` | Repeat the team comparisons of time resolution and fold assignment for the selected group. The results stay in memory. |

The [authors' scripts](https://doi.org/10.17605/OSF.IO/YJXKN) use MATLAB, FieldTrip and CoSMoMVPA. Our paper mode uses Python and MNE. We resample before channel repair. Interpolation, fold assignments and random draws can differ. The older `moerel_author/` run used single-trial training and 500 test averages. We keep it separate from `moerel_paper/`.

Steps 1–5 load the recording and events, separate the players, demonstrate preprocessing on one round, inspect blink removal and assign trial labels.

Change `inspect_rounds` in the first cell to inspect trial rejection in Step 6 and baseline timing in Step 10. For `sub-01`, `player1`, round 167 failed the artifact check. The opponent's move still counts in round 168. Under **Choose one prediction to repeat**, edit the example and run the following cells to see the four test rounds, their average, the LDA scores and the accuracy for one window.

Step 7 runs RSA. Step 8 collects the player reports and group results. Step 9 reads the two sets of LDA scores from Step 6 and checks held-out blocks and muscle activity. To update the paper comparison, run Step 6 in paper mode for the selected group.

Step 9 shows two muscle checks. The original rule takes all ICLabel muscle components at or above 0.80. If a player has muscle labels but none reach the threshold, the original rule uses all of that player's muscle labels. The strict check excludes the entire pair in that case. Both checks need muscle components for both players. Compare the three signals within each row. The `Muscle BF10` column uses a single average per pair.

**Step 10 follows one win or loss across two rounds.** We match Feedback to the very next Decision within the same block. Both EEG rounds must pass cleaning. The earlier round needs two valid moves, two recorded response times and a decisive outcome. A draw during the following round is fine. We fit a separate LDA for each 250 ms window, keeping the held-out blocks and four-trial averages identical across windows. The figure separates the three-class task (33.33% chance) from the binary task (50% chance).

**Step 11 checks the RSA with three variants.** Each changes one thing: no baseline subtraction, no draws, or all three models in one regression. `compare` collects them, `table` tests the three main findings and `plot` shows them next to the original.

### Rerun a step

Set `RERUN_LDA = True` to replace decoding results for the chosen recordings. Add `RERUN_GROUP = True` to rebuild plots for `GROUP_PAIRS`. Group requires both players in each selected pair. A subset such as `"01, 02"` writes to `group/subsets/01_02/`. Individual steps still write to each player's folder.

To repeat Step 10 for all 31 pairs, set `AUTHOR_MODE = False`, `GROUP_PAIRS = "all"`, `RUN_FOR = "Selected group"` and `RERUN_OUTCOMES = True`. Keep the other rerun flags off. This reads the cached EEG from Step 6. The outcome tables, figure and findings update for the selected pairs.

For new recordings, `RERUN_SPLIT` processes both players and both pipelines share the split. Team mode needs ICA before LDA or RSA. `REAPPLY_ICA` uses the saved model and `*_ica_exclude.json`. Only `REFIT_ICA` requests a new model. If the exclusions were edited manually, the code stops before overwriting them. Save them separately before a deliberate refit. Component numbers can change with the model. Use `RERUN_MUSCLE` for muscle removal and `RERUN_REPORT` for player reports.

Run the first two code cells to check your selection. Each job starts when you reach its numbered step. Use **Interrupt Kernel** to stop a long run. To resume, keep the desired rerun flags on and set `ONLY_MISSING = True`. Turn off `REFIT_ICA` and `REAPPLY_ICA` unless you intend to run them again.

### How saved results are checked

- Both pipelines verify the recording, player box, participant bad channels and sampling rate. The two 2048 Hz splits for `sub-01` remain usable. Both analyses work at 256 Hz.
- Paper means live in `moerel_paper/<pair>/<player>/*_binned.npz`. Before replacing older team feature files, we copy the paper means and trial IDs and check both arrays for equality. Rebuilding the team features then leaves the paper means intact.
- A change to the LDA seed, folds or penalties requires fresh LDA scores and downstream results. `ICA_SEED` is separate. Changing the RSA permutation count invalidates RSA and summaries that include it. Earlier files use the known original settings for fields they did not store.
- The notebook previews the selected work before processing. If the example split is missing, check the dataset location and use Step 2. A missing model requires an explicit fit. Edited exclusions require reapplication. A missing group plot for a subset needs `RERUN_GROUP`, which writes to that subset's own folder.
- NumPy files are replaced only after a complete write. A step with several output files writes its completion metadata last. `ONLY_MISSING` checks the files again when the step starts. `group_samples.json` records the actual pair IDs, player order, match roles and, in team mode, the component choices. Tied matches remain in overall scores and are left out of winner–loser comparisons.

We process one player at a time with single-threaded numerical libraries. The largest LDA solve is 64 × 64.
