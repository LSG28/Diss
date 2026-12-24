# Bayesian model of daily injury risk: first draft

Code: `bayesian_injury_model.py`. Section numbers refer to the literature review.

## Model

For player *i* on a day *d* when they are at risk:

```
onset[i,d]  ~ Bernoulli(h[i,d])
logit h[i,d] = a + b·x[i,d] + sigma·z[i]        z[i] ~ Normal(0, 1)
```

The 7-day risk is `1 − (1 − h)^7` (3.2), holding today's predictors fixed for the
week, because future load and wellness are not known.

| Choice | What the draft does | Why |
|---|---|---|
| Outcome | First day of a self-reported episode; a report more than 14 days after the last one is new | Repeated reports of one problem are not new events (1.3). A 7-day gap is a sensitivity check |
| Risk set | Drops days within an injury episode, days with no wellness report in the past week, and each player's first week | Injured and absent days leave the risk set (3.2, 4.4) |
| Load | Mean daily load over days 1–7 and days 8–28, as separate terms | Avoids the ACWR and shared days (3.1) |
| Wellness | Last week's fatigue, soreness, sleep quality and mood, each against the player's own *earlier* average and SD | Whole-period standardisation leaks (2.3, 3.1) |
| History | Whether the player has had an earlier recorded episode | Time-varying covariate (4.4) |
| Players | Random intercept | Partial pooling (4.2) |
| Team | Fixed effect | Only two teams (4.2) |

All predictors use data up to the day before the outcome. There is no
rebalancing of the classes (3.3). A higher wellness score is assumed to mean a
better state on every scale; check this against the PmSys documentation.
Where a player has too little wellness history (4% of days), they are assumed to
be at their usual level.

## Priors

| Parameter | Prior | Reason |
|---|---|---|
| Baseline `a` | 50:50 mixture of Normal(logit 0.78%, 0.50) and Normal(logit 0.78%, 2) | Robust prior (4.1). The first part has 5.2 and 14.2 injuries per 1000 h at ±1 SD, covering the time-loss, health-problem and medical-attention rates in Table 1, converted using the 0.92 h recorded per player-day at risk. The second lets the data override it |
| Load and wellness | Normal(0, 0.5) per SD | Odds ratios of roughly 0.4–2.7 |
| Prior injury, team | Normal(0, 1.5) | Allows the odds ratios of 5–12 reported for previous injury (3.1) |
| Player spread `sigma` | Half-t(3 df, scale 0.5) | Half-t, as in 4.2 |

This is a simplified robust prior, not a full meta-analytic-predictive one,
which would need standard errors for each study.

**This departs from the review in one place.** The review cites the
Cauchy(0, 2.5) default of Gelman et al. (2008) for coefficients. Simulating from
the prior before fitting showed it implies thousands of injuries in this
dataset, against about 160 at the published rates, so the draft uses the
narrower normal prior above. The Cauchy version is reported as a sensitivity check.

## Results

18 onsets in 10 of 50 players over 20,198 player-days at risk: about 1.0 per
1000 recorded hours, against 5–14 in the published studies.

**How precisely can risk be estimated? Not precisely.** The typical 7-day risk is
0.34%, with a 95% credible interval of 0.05% to 1.3%. For a typical player-day
the top of the interval is 27 times the bottom.

**Effects** (odds ratio, 95% credible interval; `effects.csv`):

| Predictor | Odds ratio |
|---|---|
| Injured before | 2.25 (0.59–6.06) |
| Sleep quality, +1 own SD | 1.95 (1.00–3.83) |
| Fatigue score, +1 own SD | 1.52 (0.80–2.92) |
| Soreness score, +1 own SD | 0.77 (0.43–1.39) |
| Mood, +1 own SD | 1.05 (0.59–1.86) |
| Load, last 7 days, +1 SD | 1.07 (0.67–1.70) |
| Load, days 8–28, +1 SD | 0.94 (0.60–1.51) |

Almost every interval includes no effect. The sleep result says *better* reported
sleep goes with *more* injuries, which is the opposite of what would be expected.
Its interval only just excludes 1 and it weakens under tighter priors, so do not
interpret it without further checks.

**Prior sensitivity** (`prior_sensitivity.csv`). Using only the published baseline
nearly doubles the typical 7-day risk (0.64%) and halves the effect of previous
injury (odds ratio 1.1). The robust prior gives nearly the same answer as a vague
one, so the data have overridden the published rates. No load or mood effect is
clear under any prior.

**Posterior predictive check** (`posterior_check.csv`). The model reproduces the
total onsets, players injured, most onsets for one player, onsets after a previous
injury, and team split. With so few events this is a weak test.

**Validation** (`validation.csv`). Log-score gain is relative to a model with only
an overall rate; positive is better.

| Model | New players: 7-day AUC (95% interval) | Log-score gain (SE) | 2021: 7-day AUC | Log-score gain (SE) |
|---|---|---|---|---|
| Player effects | 0.52 (0.38–0.64) | +2.4 (2.1) | 0.65 (0.36–0.88) | −0.4 (2.0) |
| + prior injury | 0.59 (0.42–0.72) | −1.7 (3.6) | 0.49 (0.25–0.83) | −5.9 (3.1) |
| Full, no player effects | 0.64 (0.46–0.78) | +3.1 (4.0) | 0.60 (0.25–0.83) | +0.7 (1.9) |
| **Full model** | 0.60 (0.41–0.75) | 0.0 (4.0) | 0.45 (0.20–0.65) | −6.8 (3.3) |
| Random forest | 0.63 (0.53–0.73) | – | 0.58 (0.41–0.73) | – |

- The full model does not beat a constant rate on new players, and is worse on 2021.
- No model is clearly better than another.
- It over-predicts: 24 onsets expected against 18 for new players, and 25 against 7
  in 2021. Even the constant-rate model expects 19 in 2021, so most of that gap is
  the fall in recorded injuries between seasons, whether in injuries or in reporting.

**Convergence.** Main fit: r-hat at most 1.003, effective sample size at least
2,100, no divergences. Validation: r-hat at most 1.015 over 80 fits.

## Limits, and decisions for the next draft

1. **Reporting.** The model estimates the risk of a *reported* onset. Staff
   confirmed that players reported only a small share of injuries (2.2), which may
   explain much of the gap from published rates. A reporting probability could be
   added, but this data cannot separate it from the injury rate without outside
   information.
2. **History and player effects compete.** Both describe players who are injured
   repeatedly, and the results suggest the data cannot support both. Consider
   keeping one, or using time since the last injury.
3. **Season.** Consider a season or slowly changing baseline, given 2021.
4. **Load is linear.** The review asks for flexible load terms (3.3). Splines were
   left out because 18 onsets cannot support them.
5. **Event definition.** A 7-day gap gives 26 onsets and similar effects.
6. **Priors were narrowed** after simulating from them, as in 4.1, but this was done
   after one early fit had been seen. Report this if the priors are kept.
