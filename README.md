# Rock, Paper, Scissors in the EEG (Team Zugvoegel)

We replicate Moerel et al. (2025) on OpenNeuro dataset `ds006761` and add two small analyses of our own. In the experiment, 31 pairs played 480 rounds of Rock, Paper, Scissors while both players' EEG was recorded. The main question is which move can be read from the EEG, and when.

## Run it

1. Install Python 3.12 and the packages.

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Put the data set in `../data/ds006761`. Results go to `../derivatives/zugvoegel_m4`. To use other folders, set `RPS_BIDS_ROOT` and `RPS_DERIV_ROOT`.
3. Open `RPS_EEG_Zugvoegel.ipynb` and run all cells.

Finished steps are read from disk, so an interrupted run continues where it stopped. No graphics card is needed. On Linux and WSL the code uses two processor cores at low priority. Set `RPS_MAX_CORES` to allow more.

## Files

The notebook calls the steps in this order. All settings are in `config.py`.

| File in `pipeline/` | Works on | What it does |
| :--- | :--- | :--- |
| `split.py` | pair | Cuts the shared recording into one file per player |
| `preprocess.py` | player | Repairs channels, sets the reference, removes hum and blinks |
| `decode.py` | player | Cuts rounds and decodes the moves with LDA |
| `checks.py` | player | Tests data, labels, folds, and ICA, and decodes shuffled moves |
| `rsa.py` | player | Compares the EEG patterns of the nine kinds of round |
| `last_result.py` | player | Decodes whether the last round was won or lost |
| `check_figures.py` | everyone | Draws the sanity check figures |
| `group.py` | everyone | Averages all players, adds Bayes factors, draws the result figures |
| `report.py` | player | Collects the figures of one player in an HTML page |
| `utils.py` | | Small helpers that several steps share |

## Our pipeline next to the paper

`=` same, `≈` similar, `≠` different on purpose.

| Step | Moerel et al. (2025) | We | | Why |
| :--- | :--- | :--- | :---: | :--- |
| Players | 31 pairs, 62 players | The same | = | |
| Sampling rate | Reduced to 256 Hz | The same, already when splitting | ≈ | Files become eight times smaller. |
| Bad channels | Interpolated, list in the data set | The same list, interpolated before the average reference | ≈ | A broken channel would otherwise leak into every other channel through the average. The paper's text names the other order, the published code ours. |
| Reference | Average of all channels | The same | = | Also what ICLabel expects. |
| Band filter | None | None | = | A filter can smear activity into earlier time points, which matters when we ask *when* information appears. |
| 50 Hz hum | Kept | Notch filter at 50 and 100 Hz | ≠ | 42 of 62 players had clear hum. The notch removes it and hardly changes the decoding. We also tried ZapLine, but it changed other frequencies in a third of the players. |
| ICA | None | Extended Infomax, fitted on the 480 rounds only. Remove eye blinks only (ICLabel, at least 80% sure, at most three components) | ≠ | Blinks are not brain activity. We keep everything we are unsure about, including muscle components, because removing signal is worse than leaving some noise. |
| Bad rounds | All kept | All kept | = | We count rounds above 150 µV instead of dropping them, see `check_noise.json`. |
| Rounds | Decision, Response, and Feedback, each with the 200 ms before as baseline | The same | = | |
| Decoding | LDA, 250 ms bins, 10 mixed folds, averages of 4 rounds | The same | = | This is the version to compare with the paper. |
| Test on new blocks | None | The same LDA on two whole blocks it never saw | ≠ | The buttons for the moves change between blocks. In mixed folds the LDA could use the finger instead of the move. |
| Finer time steps | None | Four slices of 62.5 ms per bin | ≠ | An average over 250 ms hides fast responses. The LDA has four times as many inputs, so scikit-learn chooses the shrinkage from the training data. |
| Muscle control | None | The same LDA on muscle components only | ≠ | Shows how much muscles alone could explain. Players without a clear muscle component use the less certain ones. |
| Statistics | Bayes factors, Cauchy prior 0.707, effects from 0.5 | The same | = | |

## Sanity checks

`checks.py` stops with an error if something is wrong. It looks for 480 rounds in 12 blocks, previous moves that really belong to the round before, wins that match the recorded score, 64 intact channels, a baseline of zero, every move in every fold, no block in both training and test, and an ICA that leaves the signal intact.

The ICA check has a reason. The recordings also contain the breaks and the time after the game, where loose electrodes reached up to half a volt. In 23 of the 62 players, this made up more than 99% of the signal power. Our first ICA learned from the whole recording and broke down in three players without a warning. Now the ICA only sees the 480 rounds. `preprocess.py` checks this before every fit, and checks after every fit that the result is usable.

The notebook shows figures for shuffled moves, the effect of our cleaning, ERPs, every removed eye component, and the noise level.

## Our own analyses

**RSA.** There are nine kinds of round, such as Rock against Paper. Two different kinds share your own move, the opponent's move, the result, or nothing, and never two of these. We ask how much more alike the EEG patterns are if two kinds share something than if they share nothing. One pattern always comes from even blocks and the other from odd blocks, so shared noise cannot create a match.

**Last result.** We decode win against loss, from the moment the result appears to the end of the next decision. Draws are left out, because a draw also looks different on the screen. The next round starts directly after Feedback, so the usual baseline would already contain the result. We use the 200 ms before the result appears.

## Results

All numbers are averages across 62 players. Guessing gives 33.3%. BF is the Bayes factor. Above 3 speaks for an effect, below 1/3 against one.

**Which move can be read from the EEG?** Mean accuracy per phase. The first two columns use four slices, the last one uses the paper's decoding.

| | Mixed folds | New blocks | Paper's decoding |
| :--- | :--- | :--- | :--- |
| Own move, Response | 35.0% | 33.7% | 35.0% |
| Own move, Feedback | 36.5% | 35.1% | 35.3% |
| Opponent's move, Feedback | 37.6% | 35.8% | 35.5% |

* Both moves can be read during Feedback, when both hands are on the screen. This also holds for blocks the LDA has never seen (BF 97 for the own move, above 100,000 for the opponent's).
* The opponent's move cannot be read before Feedback. It should not be, so this is another check.
* The own move can be read during Response in mixed folds only. In new blocks nothing is left (BF below 0.001). This fits the idea that the LDA used the finger or button there and not the move itself.
* The previous moves show small effects in mixed folds and none in new blocks. The paper sees the opponent's previous move only in losers when it looks at both groups separately. We see small effects in both groups and no clear difference between them.

**What does our cleaning change?** With the paper's recipe, the own move peaks at 37.4% early in Response. After our cleaning, the peak there is 35.3%. Notch filter and ICA were tested together, but the notch alone hardly changed the decoding. So a part of this effect probably comes from the eyes. The ICA could also have removed a little brain signal. The opponent's move hardly changes (37.1% and 36.7% in Feedback).

**Is the data set noisy?** Yes, but mostly in ways we can remove. Blinks are large (225 µV in a typical player, 60 µV after the ICA), and 42 players had 50 Hz hum. The ERPs of odd and even rounds still agree well (correlation 0.89 to 0.98). In the typical player, 19% of the rounds still exceed 150 µV on at least one channel. Players differ a lot, from 1% to 98%. The ERPs of three players are unreliable in the decision phase.

**RSA.** Only the result makes two kinds of round more alike, and only from 250 ms after the result appears (correlation 0.10 to 0.14 higher). A shared move alone does not.

**Last result.** Win and loss can be told apart from 500 ms after the result appears until about 500 ms into the next decision, with a peak of 54.0% (guessing gives 50%). After that it is gone. We cannot tell whether this is a memory of the result or the fading response to the picture.

**Does the choice of ICA matter?** We also ran everything with JAMICA on the whole recording. The accuracy per phase differs by at most 0.24 percentage points.
