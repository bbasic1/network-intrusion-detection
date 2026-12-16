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

To be filled in after the run on the full models (`reports/extension/summary.md`).

## References

- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. KDD.
- Elkan, C. (2001). The foundations of cost-sensitive learning. IJCAI.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML.
