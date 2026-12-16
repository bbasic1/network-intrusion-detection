# Advanced extension: calibration and cost-sensitive thresholds

Steps 2 and 3 ask *how well* the models separate attacks from benign traffic (F1, PR-AUC) and
*why* (SHAP). A security operations centre (SOC) also needs to know two more things:

1. **Can the score be read as a probability?** The dashboard shows an analyst "P(attack) = 0.93".
   That number is only useful if roughly 93% of such alerts really are attacks.
2. **Where should the alert threshold be?** Step 2 picks the threshold that maximises F1, which
   treats a missed attack and a false alarm as equally bad. In practice a missed intrusion costs far
   more than an analyst spending a few minutes on a false alarm.

The extension answers both on the models already saved by `src/train.py` and `src/shift_test.py`.
Nothing is retrained.

## Code

| File | Purpose |
|---|---|
| `src/calibration.py` | Calibration metrics (Brier, log loss, ECE, MCE), calibrators (Platt, isotonic, prior correction, temperature scaling), reliability diagrams |
| `src/costs.py` | Cost matrix, expected cost, Bayes and min-cost thresholds, cost curves |
| `src/extension.py` | Command-line entry point: runs everything on the saved models and writes `reports/extension/` |
| `tests/test_calibration_costs.py` | Checks on synthetic data (calibrators repair a known distortion, the threshold scan matches brute force, ...) |

## Running

```bash
python tests/test_calibration_costs.py            # quick self-check, a few seconds
python src/extension.py                           # every saved model
python src/extension.py --splits unsw_official --tasks binary
python src/extension.py --main-ratio 20           # one missed attack = 20 false alarms
python src/extension.py --summary-only            # rebuild summary.md from the CSVs
```

| Option | Default | Meaning |
|---|---|---|
| `--splits`, `--tasks`, `--models` | all saved | which saved models to evaluate |
| `--max-rows` | `300000` | cap on validation and test rows per split (stratified sample; keeps the laptop run short) |
| `--n-bins` | `15` | probability bins for ECE and reliability diagrams |
| `--ratios` | `1 2 5 10 20 50 100 200 500 1000` | cost ratios for the cost curves |
| `--main-ratio` | `10` | cost ratio used in the summary tables |

Outputs in `reports/extension/`: `summary.md`, `calibration.csv`, `costs.csv`,
`<split>/<task>/reliability_<model>.png` and `<split>/binary/cost_curves.png`. For every model a
`models/<split>__<task>__<model>__calibration.joblib` is written as well (chosen calibrator and
thresholds per cost ratio), so the dashboard can show calibrated probabilities. It is not committed,
like the models themselves.

## Protocol

The validation rows of each split are split 50/50 (stratified, seed 42):

- **calibration half**: fits the calibrators;
- **selection half**: picks the calibrator with the lowest Brier score and tunes the min-cost
  threshold;
- **test set**: only used for the reported numbers.

So no number in the report is tuned on the rows it is measured on (except the *oracle* row, which is
labelled as a lower bound). One caveat: XGBoost used the same validation rows for early stopping and
step 2 used them for the best-F1 threshold, so its validation scores are very slightly optimistic.

## Calibration

| Metric | Meaning |
|---|---|
| Brier score | mean squared difference between P(attack) and the true label (0/1) |
| log loss | negative log-likelihood; punishes confident mistakes hard |
| ECE | expected calibration error: in 15 equal-width probability bins, the gap between mean predicted probability and observed attack rate, weighted by bin size |
| ECE (quantile) | the same with equal-count bins; more stable when most scores sit near 0 or 1 |
| MCE | maximum calibration error: the worst bin |

Calibrators for the binary task:

- **Platt scaling**: logistic regression on the logit of the score, `q = sigmoid(a * logit(p) + b)`
  (Platt, 1999). Two parameters, smooth, keeps the ranking.
- **Isotonic regression**: a monotone step function from score to probability (Zadrozny & Elkan,
  2002). More flexible, needs more data, can overfit small validation sets.
- **Prior correction**: our models are trained with *balanced* class weights (`src/models.py`), i.e. as
  if attacks were 50% of the traffic. Bayes' rule moves the odds back to the real attack rate pi:
  `odds_real = odds_model * pi / (1 - pi)` (Elkan, 2001). It has no free parameters apart from pi,
  so it tests directly how much of the miscalibration comes from the class weighting.

For the multiclass task, **temperature scaling** divides the log-probabilities by one number T
(Guo et al., 2017). T > 1 means the model was over-confident. The predicted class never changes,
so F1 and accuracy stay the same. Multiclass calibration is measured with top-label ECE
(confidence of the predicted class vs. accuracy) and class-wise ECE (mean one-vs-rest ECE).

Reliability diagrams (`reliability_<model>.png`) plot the observed attack rate against the mean
predicted probability per bin; the diagonal is perfect calibration. The histogram under each plot
shows where the raw scores lie. The diagrams use equal-count bins, the ECE in the legend uses
equal-width bins.

## Cost-sensitive thresholds

The cost matrix (binary task):

|  | predicted benign | predicted attack |
|---|---|---|
| **true benign** | 0 | c_FP = 1 (false alarm) |
| **true attack** | c_FN = ratio (missed attack) | 0 |

The *cost ratio* says how many false alarms one missed attack is worth. The summary uses 10;
the cost curves sweep 1 to 1000, because the right value depends on the organisation.

Policies compared on the test set:

| Policy | Threshold | Needs |
|---|---|---|
| best-F1 | from step 2 (maximises F1 on validation) | nothing new |
| 0.5 | default `predict()` | nothing |
| Bayes, raw | `t = c_FP / (c_FP + c_FN) = 1 / (1 + ratio)` on raw scores | nothing, but assumes calibration |
| Bayes, calibrated | the same threshold on calibrated probabilities | a calibrator |
| min-cost | threshold with the lowest cost on the validation selection half | labelled validation rows |
| oracle | best threshold on the test set itself | test labels: a lower bound, not a real policy |

Costs are reported per 1000 flows and **normalised** by the cheaper of the two trivial policies
("flag nothing" or "flag everything"): 1 means the model is worth nothing at this cost ratio,
0 is perfect. Because it depends on the attack rate, the normalised cost makes splits with different
attack rates comparable.

If the probabilities are calibrated, the Bayes threshold is optimal without any tuning (Elkan,
2001), and it moves automatically when the cost ratio changes. The min-cost threshold works on any
score, because only the ranking matters, but it must be re-tuned for every cost ratio and needs
enough labelled attacks; at large ratios a handful of validation attacks decide the threshold, so it
can overfit.

## Calibration under distribution shift

For the cross-dataset models from `src/shift_test.py` (`cross_cic_to_unsw`, `cross_unsw_to_cic`)
calibrators and thresholds are fitted on the **source** dataset's validation rows and evaluated on
the **target** dataset. A calibration map is a statement about one data distribution: when the
score distribution and the attack rate change, there is no reason for it to hold. This section
measures how far it breaks, i.e. whether a SOC could take a model *and* its calibration to a new
network.

## Findings

Numbers from `reports/extension/summary.md` (test sets, at most 300k rows per set, cost ratio 10
unless stated otherwise).

**1. Where training and test data come from the same distribution, the models are already
calibrated.** On `cic_random` the tree models and the MLP have ECE of 0.001 or less, and their mean
P(attack) (0.170-0.171) matches the attack rate (0.170). The balanced class weights did *not* distort
them noticeably, so the prior correction has nothing to fix. Logistic Regression is the exception:
it over-predicts attacks (mean P 0.187, ECE 0.017), and isotonic regression repairs it (ECE 0.001,
Brier 0.0115 -> 0.0078, log loss 0.045 -> 0.030). The CIC-IDS2017 multiclass models are also
calibrated (top-label ECE 0.002-0.008). Random Forest and XGBoost are slightly *under*-confident
there (temperature 0.58 and 0.79); temperature scaling lowers their log loss (RF 0.014 -> 0.008,
XGBoost 0.009 -> 0.007).

**2. Under a temporal or prior shift, calibration fitted on validation rows does not help.**
- `cic_time` (train/validate on Monday-Wednesday, test on Thursday-Friday): Random Forest and MLP
  *under*-predict attacks on the new days (mean P 0.120 and 0.125 vs. an attack rate of 0.176,
  ECE 0.056 and 0.051), because Thursday and Friday contain attack types the models have not seen.
  No calibrator fitted on Monday-Wednesday fixes that; Platt and the prior correction even make RF
  worse (ECE 0.059 and 0.117).
- `unsw_official`: every model predicts a mean P(attack) of about 0.49-0.50 while the test attack
  rate is 0.36, ECE 0.13-0.14 before *and* after calibration. The official UNSW-NB15 training file
  has a higher attack rate than the testing file (all UNSW rows together have 0.444, the test file
  0.360), so the validation rows carved out of the training file have a different prior than the
  test set. Calibration learned on one prior cannot be right on another. The same holds without the
  TTL features (`unsw_official-nottl`).
- UNSW-NB15 multiclass models are over-confident (mean confidence 0.77-0.85 vs. accuracy 0.60-0.68).
  Temperature scaling helps the models that the validation rows can correct (MLP: T = 1.53, ECE
  0.221 -> 0.151; Logistic Regression: T = 1.34, ECE 0.172 -> 0.113) but leaves Random Forest
  unchanged (T = 1.00, ECE 0.134).

Averaged over all binary runs, ECE goes only from 0.078 to 0.075: the in-distribution runs had
little to fix, and the shifted ones cannot be fixed from validation data.

**3. A cost-based threshold beats the F1 threshold.** With a missed attack worth 10 false alarms,
the Bayes threshold on calibrated probabilities (t = 1/11 = 0.09) is cheaper than the best-F1
threshold from step 2 in 88% of the in-domain runs, with a median cost reduction of 17%. Examples:
Logistic Regression on `cic_random` 53.5 -> 34.0 per 1000 flows (-37%), MLP on `unsw_official`
331.8 -> 270.1 (-19%), MLP on `cic_time` 493.3 -> 312.2 (-37%). On `cic_random` it comes within about
10% of the *oracle* (the best threshold chosen on the test set itself), without any tuning. The
exceptions are Random Forest on UNSW-NB15 with and without TTL, where the best-F1 threshold is
cheaper (246.4 vs. 266.4 and 267.6 vs. 268.0), again a consequence of the prior shift above.

**4. On UNSW-NB15, a cost-aware detector must flag almost everything.** At ratio 10 every Bayes-
calibrated UNSW model reaches a recall of 0.99-1.00 at a false-positive rate of 0.41-0.50. Benign and
attack flows overlap so much that catching nearly all attacks is only possible by also flagging
four to five in ten benign flows. A normalised cost of about 0.42 (0.54 for Logistic Regression
without TTL; oracle 0.38-0.54) means the models save a bit more than half of what the best
trivial policy ("flag everything") would cost, a far more sober picture than the F1 scores from
step 2 suggest. The cost curves show the same for every ratio.

**5. Under a temporal shift the threshold from the past is too strict.** On `cic_time` the oracle
is far cheaper than any policy that only uses Monday-Wednesday data (Random Forest: oracle 35.9 vs.
165.6 Bayes-calibrated and 192.0 best-F1; XGBoost 60.0 vs. 180.8). The scores still rank the new
attacks reasonably, but many new attacks get lower scores than the old ones did, so a lower
threshold would be needed. Interestingly, the Bayes rule on *raw* scores is cheaper than on calibrated ones
here (RF 103.8 vs. 165.6), because the balanced class weights push raw scores up and so flag more,
which happens to be the right direction on the new days.

**6. Calibration does not survive the cross-dataset shift.** Calibrated on the source dataset, the
models reach ECE 0.000-0.011 on held-out source rows, but 0.31-0.61 on the target (mean 0.439), and
the source calibration makes the target ECE *worse* than the raw scores for all four CIC -> UNSW
models (e.g. XGBoost 0.400 -> 0.419).
- CIC-IDS2017 -> UNSW-NB15: the models predict a mean P(attack) of 0.04-0.13 while 44% of the
  target flows are attacks. With the Bayes threshold they miss most attacks and cost 6-7 times as
  much as simply flagging every flow (normalised cost 5.9-7.1; best-F1 threshold 6.9-8.0).
- UNSW-NB15 -> CIC-IDS2017: the opposite. Mean P(attack) 0.38-0.74 against an attack rate of
  0.17, so the models raise mostly false alarms; normalised cost 0.81-1.31.
- Even the oracle threshold on the target is no better than a trivial policy (normalised 0.97-1.00)
  for every model except Logistic Regression and MLP from UNSW to CIC (0.88 and 0.80). Here no
  threshold helps, because the ranking itself does not carry over (see `docs/shift_test.md`).

**Conclusion.** Calibration and cost-sensitive thresholds pay off when the deployment data look
like the validation data: a threshold derived from the cost ratio is cheaper than the F1 threshold
in most runs and needs no tuning. They do not repair a shift. A new time period, a different attack
rate or a different network each break the calibration, and the cost-optimal threshold with it. For
a SOC this means the probability shown to an analyst, and the alert threshold, must be re-calibrated
on a small labelled sample from the network where the detector runs, and monitored over time
(for instance by comparing the mean predicted P(attack) with the confirmed attack rate).

## References

- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. KDD.
- Elkan, C. (2001). The foundations of cost-sensitive learning. IJCAI.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML.
