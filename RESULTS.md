# Zugvoegel | LDA performance and feedback carryover

**The updated Step 3 improves decoding most clearly during Feedback.** Opponent-move accuracy averaged 38.71% across that second, up from 36.04%. Own-move accuracy during Response rose by 0.24 percentage points. Evidence for the smaller change is inconclusive. The muscle control also decoded the opponent's move during Feedback, which limits the interpretation of the scalp result.

This is an exploratory reanalysis of [Moerel et al. (2025)](https://doi.org/10.1093/scan/nsaf101). The team had already inspected the original results. The comparisons below use all 31 pairs, with 28 complete pairs for the muscle control. Accuracy refers to four-trial averages, with 33.33% chance. A classifier does not have access to such label-matched averages during live play.

## Active team decoder

The original Step 3 averaged four classification accuracies per bin. The updated Step 3 estimates separate spatial and temporal noise covariance matrices from the training residuals, then makes one LDA prediction for the bin. It keeps the same cleaned epochs, 250 ms windows, target labels, 10 stratified folds, equal priors and 500 four-trial averages per class and test fold. The new implementation reuses the draw indices across bins. The archive used fresh draws per slice. The comparison therefore evaluates the complete update.

| Target and phase | Original phase mean | Updated phase mean | Paired change in percentage points [95% CI] | BF₁₀ for change |
|---|---:|---:|---:|---:|
| Own, Decision | 34.45% | 34.36% | −0.09 [−0.25, +0.07] | 0.022 |
| Own, Response | 35.37% | 35.61% | +0.24 [+0.06, +0.42] | 2.30 |
| Own, Feedback | 35.51% | 37.03% | +1.51 [+0.89, +2.13] | 1,384 |
| Opponent, Feedback | 36.04% | 38.71% | +2.67 [+1.90, +3.44] | 335,733 |
| Previous own, Decision | 34.70% | 34.78% | +0.08 [−0.06, +0.22] | 0.025 |
| Previous opponent, Decision | 35.22% | 35.38% | +0.16 [+0.002, +0.32] | 0.386 |

The original and updated peaks at 2.375 s for own Response were 35.98% and 36.83%. Feedback peaks at 4.375 s went from 36.25% to 39.01% for own moves and 37.79% to 42.43% for opponent moves. Peaks describe individual bins. The contrasts above average preselected phases.

### Selection and checks

* **Development.** The 15 pairs at indices 1, 3, 5, … in the zero-based project list were used to compare temporal pooling, variance features, regularization, class templates and separate spatial and temporal covariance models. The fixed spatial penalty was 0.05. The temporal penalty was 1.0 in Decision and Response and 0.1 in Feedback. Each phase used the same settings for all targets.
* **Evaluation.** The other 16 pairs were set aside for this model choice. Each player's LDA was still fitted within that player. The full dataset had been inspected in earlier analyses. On these 16 pairs, opponent Feedback improved by 3.25 points [2.17, 4.34] in 16 of 16 pairs, BF₁₀ = 3,032. Own Feedback improved by 1.60 [0.60, 2.61] in 13 of 16 pairs, BF₁₀ = 15.50. Own Response improved by 0.24 [−0.05, 0.53] in 12 of 16 pairs, BF₁₀ = 0.47.
* **Held-out blocks.** Across 31 pairs, opponent Feedback reached 36.65% with the new model versus 34.85% with the clean 250 ms mean model, a paired change of +1.79 points [1.15, 2.43]. It also exceeded the matched unfiltered model by 1.57 points [0.85, 2.29]. Own Response reached 33.92% versus 34.05% for the clean mean model. The latter comparison showed no benefit. All three used identical trials, folds and draws.
* **Controls.** Opponent accuracy before feedback was 33.66% [32.93, 34.40], BF₁₀ = 0.020 against chance. During Feedback, the unfiltered muscle ICs alone reached 34.57% [33.77, 35.36], BF₁₀ = 20.73 across 28 complete pairs. These components may capture a mixture of signals. Classifier performance alone cannot establish a purely neural source.

### Follow-up on the positive muscle control

The same 28 complete pairs were decoded again after projecting out exactly the components used for the muscle control. The classifier, test averages and folds were held fixed. This is a post hoc sensitivity check.

| Feedback target and CV | Before removal | After removal | Paired change in percentage points [95% CI] |
|---|---:|---:|---:|
| Opponent, stratified | 38.95% | 38.90% | −0.05 [−0.36, +0.26] |
| Opponent, held-out blocks | 36.83% | 36.78% | −0.04 [−0.39, +0.30] |
| Own, stratified | 36.91% | 36.92% | +0.01 [−0.29, +0.30] |
| Own, held-out blocks | 35.15% | 35.47% | +0.32 [+0.04, +0.61] |

On these same pairs the archived opponent Feedback accuracy was 36.09%. After removal the updated model still exceeded it by 2.82 points [1.89, 3.74]. The selected components alone cannot account for this gain. Visual feedback, eye movements, residual muscle activity and cortical responses may all contribute. The result establishes better decoding when the opponent's choice is on screen. It does not show anticipation of that choice.

## Replication

The archived `AUTHOR_MODE` fits individual trials and tests on 500 averages per class and fold. The new paper-style reconstruction forms 20 averages of four trials per class **within each fold before training and testing**. It uses the CoSMoMVPA regularization rule. MNE preprocessing, fold construction, missing-response handling and random draws can differ from the original MATLAB code.

| Target and phase | Highest mean accuracy | Time from decision onset | BF₁₀ at that bin |
|---|---:|---:|---:|
| Own move, Response | 37.52% | 2.375 s | 20,905 |
| Opponent move, Feedback | 38.02% | 4.375 s | 2,284,118 |
| Previous opponent move, Decision | 36.24% | 0.625 s | 14,511 |

These selected peaks describe the **62-player** time courses. Own-move decoding during Decision and previous-own-move decoding across the trial both fell short of BF₁₀ ≥ 3 in every bin. The paper-style winner–loser contrast also stayed below 3 in every bin. A larger BF for one subgroup cannot establish a difference between the groups.

## Earlier spatially pooled model

The Step 7 comparison model estimates a pattern for each class in each of four time slices within a 250 ms bin. It shares one 64-channel spatial covariance across slices and sums their scores before predicting. It omits the temporal covariance used in the active decoder.

| Contrast | Target and phase | First | Second | Paired difference in percentage points [95% CI] | BF₁₀ for difference |
|---|---|---:|---:|---:|---:|
| Pooled vs original team, shuffled 10-fold CV | Own, Response | 35.53% | 35.37% | +0.16 [−0.04, +0.36] | 0.098 |
| Pooled vs original team, shuffled 10-fold CV | Opponent, Feedback | 36.57% | 36.04% | +0.53 [+0.21, +0.85] | 19.71 |
| Pooled vs clean 250 ms mean, held-out blocks | Own, Response | 34.00% | 34.05% | −0.05 [−0.14, +0.03] | 0.029 |
| Pooled vs clean 250 ms mean, held-out blocks | Opponent, Feedback | 35.14% | 34.85% | +0.28 [+0.09, +0.47] | 7.35 |
| Pooled vs unfiltered 250 ms mean, held-out blocks | Opponent, Feedback | 35.14% | 35.08% | +0.06 [−0.51, +0.63] | 0.0014 |

With the earlier spatially pooled model, none of the 12 muscle target-by-phase comparisons showed positive evidence for above-chance decoding. The positive muscle control with the new model shows why the control must be rerun when the classifier changes.

## What changes when the test games come from unseen blocks?

The button mapping was fixed for 40 games at a time. We compared the pooled decoder on six folds of two adjacent blocks with one seeded shuffle of those same fold assignments within each class. Both schedules had exactly the same number of trials of each class in every fold. This follow-up isolates the choice of test games from the change in fold count.

| Target and phase | Mixed blocks | Unseen blocks | Mixed minus unseen, percentage points [95% CI] | BF₁₀ for difference |
|---|---:|---:|---:|---:|
| Own move, Response | 35.18% | 34.00% | +1.18 [+0.43, +1.92] | 11.74 |
| Opponent move, Feedback | 36.25% | 35.14% | +1.12 [+0.45, +1.78] | 19.36 |
| Previous own move, Decision | 34.85% | 33.97% | +0.89 [+0.20, +1.58] | 2.04 |
| Previous opponent move, Decision | 34.94% | 33.74% | +1.20 [+0.52, +1.88] | 33.18 |

For the previous opponent move, 26 of 31 pairs scored higher when blocks were mixed. Across unseen blocks the BF₁₀ against chance was 0.017. The paired winner–loser difference was +0.44 points [−1.26, +2.14], BF₁₀ = 0.003. The claim that losers uniquely track the previous opponent move is unsupported here.

The drop could reflect changing strategies, button assignments, session drift, neighboring trials or combinations of these. The recordings were cleaned and filtered before cross-validation. The design tests offline classifier generalization and cannot identify the cause of the drop.

## Does the baseline import previous feedback into Decision?

Within a block, the previous feedback screen runs up to the next Decision onset. The usual correction subtracts the mean of the last 200 ms from every Decision sample. We kept the filtered EEG, trials, folds and classifier rule fixed and refit the clean 250 ms decoder for each input below.

| Previous target | Baseline alone | Decision with subtraction | Decision without subtraction | Paired change from subtraction [95% CI], percentage points |
|---|---:|---:|---:|---:|
| Opponent move | 33.90% | 33.76% | 33.56% | +0.20 [−0.69, +1.09] |
| Own move | 33.73% | 34.09% | 33.51% | +0.58 [−0.42, +1.58] |
| Win, draw or loss | 44.23% | 43.98% | 38.70% | **+5.28 [+3.99, +6.58]** |

For outcome, the change was positive in **29 of 31 pairs** (BF₁₀ = 7.23 million). Removing one pair at a time left the mean change between +5.09 and +5.53 points. Without baseline subtraction, accuracy was 39.82% in the first second and 37.59% in the final second [36.18, 38.99].

A second check froze the classifier learned on corrected data. On held-out single trials we measured the correct-class score minus the mean of the two competitor scores, weighting classes equally. For a linear classifier this margin splits exactly into two terms. The Decision samples contributed 0.0571 and the negative baseline contributed 0.1464, giving a total of 0.2035. The latter term accounts for **72% of the group mean score margin**. That percentage describes the score scale only. Accuracy and RSA correlations do not decompose this way.

The result supports a measurable contribution from baseline subtraction and continuing outcome information. It cannot distinguish deliberate memory, residual visual processing, slow activity or temporal smearing by the filter. The previous-move controls showed no comparable subtraction effect. See [van Driel et al. (2021)](https://doi.org/10.1016/j.jneumeth.2021.109080) for the timing problem.

## Analysis notes

* The retained EEG comprised 28,602 of 29,760 player-rounds. The outcome analysis used 27,489 eligible rows after excluding block starts and previous games with missing moves. The 500 test draws per class and fold reuse trials. They are never treated as independent participants.
* Outside the replication time courses, each pair contributes one average or one paired difference. Intervals are pointwise 95% t intervals. The BF₁₀ calculations retain the project Cauchy scale of 0.707 and lower effect-size magnitude of 0.5. Accuracy uses a positive alternative against chance. Differences and margins use two-sided alternatives against zero. Comparisons are unadjusted for multiplicity.
* The original nine-state RSA remains available. The outcome analysis here independently decodes three outcomes. It does not estimate how much of the original RSA correlation is due to the baseline.
* See [README.md](README.md) for reproduction instructions and the output files. The first run used the existing split and cleaned recordings, with no ICA refit.
