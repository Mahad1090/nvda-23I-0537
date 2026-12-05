# Individual challenge: 23I-0537: what the model predicted and why

The instructor's exercise: state what the model predicted and why. All numbers below come from the shipped artifacts: `models/nvda-v3` (the serving model, also served by the Azure deployment) and `evidence/demo_replay/`. They can be recomputed from `models/registry.json` and `data/nvda.csv`.

## 1. Prediction on the latest available data
| Field | Value |
|---|---|
| as_of (last visible session) | 2018-02-07 (close 228.80) |
| Forecast | **UP**: P(next close > 228.80) = **0.569937** |
| Model | `nvda-v3` (sha256 `172f2004…`), BaselineBlend, w = 0.75, C = 0.001, trained through 2018-02-07 on DVC `data-v2` |
| Drift | not detected (vol ratio 1.15 < 2.0, mean-return z 0.26 < 3, volume shift 0.14 < 2) |

This is the exact envelope returned by `GET /prediction/latest` in offline mode (`reason_code: OK`).

## 2. Why: how 0.5699 is produced
The model blends two parts:

    p = 0.75 × p_LR + 0.25 × up60 = 0.75 × 0.5710 + 0.25 × 0.5667 = 0.5699

- **up60 = 0.5667:** NVDA closed higher on 34 of the last 60 labelled sessions. This is the instructor's baseline and the anchor that keeps the forecast calibrated.
- **p_LR = 0.5710:** the logistic regression starts from its intercept (0.164 → 0.541, the historical UP rate in training). It then adds the standardized-feature contributions below (log-odds):

| Feature (past-only) | Value on 2018-02-07 | z-score | Contribution |
|---|---|---|---|
| vol10: 10-day return volatility | 3.91% | +1.84 | **+0.041** |
| r2: 2-day return | +5.41% | +2.35 | **+0.030** |
| range: today's high−low / close | 3.61% | +0.82 | +0.023 |
| vol20: 20-day volatility | 2.90% | +0.99 | +0.023 |
| r5: 5-day return | −7.17% | −1.69 | −0.012 |
| vz: volume z-score | +1.10 | +1.05 | +0.009 |
| others (ma20, body, up60, r20, r1) | | | +0.008 net |

**Reading:**
- **The setup:** the week before as_of was a sharp sell-off (233.52 → 213.70 on 2018-02-05) followed by a two-day rebound (+5.4%) on high volatility and above-average volume.
- **What the model learned:** in 2013–2017 NVDA tended to close up slightly more often after such high-volatility rebounds, so volatility and the 2-day return push the forecast up. The 5-day loss pulls it back a little.
- **How strong it is:** the net effect moves the forecast only from 0.541 to 0.571. A strong regularisation (C = 0.001) keeps every coefficient small, by design. The model's out-of-sample edge is calibration, not discrimination: holdout Brier 0.2460 vs baseline 0.2499, AUC 0.49. So the correct reading is "**slightly more likely UP than not**", not a confident call.

## 3. Predictions in the replay rehearsal (`make demo`, mock instructor API)
| Event | as_of → target | Decision | p(up) | Model | Why |
|---|---|---|---|---|---|
| evt-0001 | 01-30 → 01-31 | UP | 0.5667 | nvda-v2 | nvda-v3 was trained through 2018-02-07, after as_of, so it must not be used (no future data); the newest earlier promoted model (baseline-equivalent, w = 0) serves: p = up60 |
| evt-0002 | 01-31 → 02-01 | UP | 0.5833 | nvda-v2 | same; the 60-day UP rate rose |
| evt-0003 | 02-01 → 02-02 | UP | 0.5667 | nvda-v2 | same |
| evt-0004 | 02-02 → 02-05 | **ABSTAINED** | null | – | the as_of bar had a null close: INVALID_DATA, no fabricated value; Slack alert fired |
| evt-0005 | 02-05 → 02-06 | UP | 0.5333 | nvda-v2 | injected 4× volatility shift detected, so automatic retrain requested, then nvda-v4 passed the gate and was promoted |
| evt-0006 | 02-06 → 02-07 | UP | 0.5627 | nvda-v4 | the newly promoted model serves from the next event |

Result on the 5 predicted events: accuracy 0.60, Brier 0.2516 vs baseline 0.2539 (`evidence/demo_replay/performance.json`). The data is synthetic, so this demonstrates behaviour, not skill.

## 4. Live deployment
- **Azure URL:** https://nvda-23i-0537.wittywave-48e89af7.centralindia.azurecontainerapps.io
- **How it starts:** the popup takes the instructor API URL; `POST /connect` switches the running agent to replay mode against it. From then on each event's forecast and reason appear on the page and at `/prediction/latest`.
- **Evidence:** the 16-field envelope sent to the instructor carries `model_version`, `model_sha256`, `trained_through`, `data_sha256` and `drift_detected`, so every live prediction can be traced back to the exact model and data snapshot that produced it.
