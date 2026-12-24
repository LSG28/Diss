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
