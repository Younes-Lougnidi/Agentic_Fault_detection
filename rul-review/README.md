# Independent review of the proposed RUL and RAG improvements

**Decision.** Keep the released model as the benchmark. Trial a development-calibrated, deliberately conservative estimate alongside it in shadow mode. Prioritize earlier warning with a measured false-alert burden, then demonstrate that the expert can answer asset-specific questions using current telemetry and an applicable document or work order. The available evidence supports neither autonomous replacement timing nor a conversion from laboratory minutes to plant days.

### What the external result means

I reproduced 47.9 minutes mean absolute error (MAE) on FEMTO when each forecastable bearing gets equal weight, and 76.7 when each reading gets equal weight. The training-median constant scored 41.0 under equal bearing weights. In the final ten minutes, the model predicted 73.3 minutes on FEMTO when the actual average was 4.7. On the internal test it predicted 27.9 when the actual average was 5.5. Claude's criticism holds. Saying that three internal test bearings establish enterprise readiness would be unwarranted.

The original split was held back for model selection. Both Claude and this review have now examined it. Every new comparison below is **retrospective**. The 24-recipe search and the development-stage addition of a blend make development scores selection estimates. A second pass over the original test sets cannot create another independent validation. All tests here used the same component identities and verified the released model hash. No deployed model or scheduling rule was changed.

### 1. Calibration helps, and the choice of loss changes the winner

I used the original project's illustrative loss of two units per minute overestimated and one per minute underestimated. “Late” averages the positive part of prediction minus truth, including zeros. “Loss” is MAE plus late error. These are hypothetical minute penalties. No observed maintenance costs enter the table.

| Method | Internal MAE | Internal late | External MAE | External late | External loss |
|---|---:|---:|---:|---:|---:|
| Released blend | 24.3 | 11.5 | 47.9 | 39.0 | 86.9 |
| Training median, constant 30 min | 35.1 | 9.9 | 41.0 | 16.0 | 57.0 |
| Claude's illustrative 0.6 multiplier | 26.3 | 3.7 | 34.5 | 18.5 | 53.0 |
| Development ratio quantile, multiplier 0.509 | 28.0 | 2.5 | 32.7 | 14.4 | 47.1 |
| Development minute-loss optimum, multiplier 0.614 | 26.1 | 3.9 | 34.9 | 19.1 | 54.0 |
| Cost-matched training constant, 17 min | 36.2 | 3.9 | 38.1 | 8.0 | 46.0 |

The 0.6 result reproduces. It misses Claude's example external late-error ceiling of 16 minutes. The 0.509 candidate meets all three suggested ceilings on the already-seen cohorts. Yet the 17-minute constant slightly beats it on the external loss the calibration was intended to minimize. On internal MAE it still beats that constant by eight minutes. This is a candidate worth testing with new bearings, with a simple comparator kept in the trial. [Calibration results](results/calibration.csv)

For per-minute marginal costs, the optimal unconstrained action is the conditional quantile at `q = early_cost / (early_cost + late_cost)`. With a positive current forecast `p`, true time `y`, and one common multiplier `s`, the minute error contains a factor of `p`, because `abs(s*p - y) = p * abs(s - y/p)`. The exact empirical optimum therefore uses the q-quantile of the ratios with weights proportional to **bearing weight times prediction**. Claude's proposed equal-bearing-weight quantile of the ratios minimizes a relative-error objective. Taking logs then exponentiating gives the same ratio quantile. The distinction explains the two different development factors. The ratio of the total costs of two shutdowns supplies neither marginal cost per minute on its own.

I also held out each entire development operating condition and refit the calibration on inner leave-one-bearing-out predictions from the remaining conditions. Equal-bearing MAE across the resulting outer predictions was 32.2 for the released blend, 37.7 for ratio calibration and 38.6 for minute-loss calibration. Mean late error fell from 12.2 to 2.8 and 5.1 respectively. The minute-loss factors ranged from 0.36 to 0.76. A genuine tradeoff and unstable factors are both visible before considering FEMTO. The recipe itself had previously seen these development bearings during selection. [Fold and asset details](results/calibration_by_asset.csv)

### 2. Replacing the uncertainty band would make some of the worst cases worse

| External FEMTO | Fixed additive band | Proposed ratio band |
|---|---:|---:|
| Coverage, every bearing weighted equally | 65.5% | 34.9% |
| Coverage, every reading weighted equally | 37.1% | 71.6% |
| Mean width, every reading weighted equally | 85.8 min | 271.2 min |
| Coverage on the 56 readings with five minutes or less left | 66.1% | 7.1% |

The ratio band uses the 10th and 90th percentiles of development out-of-fold ratios with equal total bearing weight. Longer trajectories drive the improvement in row coverage. Short trajectories can spend most of their forecastable time near the endpoint, where a positive multiplicative lower bound often overshoots the truth. Claude correctly reports about 29–37% external row coverage for the original band in the three buckets above five minutes. The quoted near-end band of roughly 0–70 minutes fits the **internal** data. The average external limits in that bucket are 22.9 and 100.4. The score file includes both realized-horizon buckets for retrospective diagnosis and forecast-horizon buckets available to a live user. [Band results](results/bands.csv)

Keep the internal evidence at the level of three individual improvements over the original forest, 18.3, 9.5 and 16.8 minutes. A three-unit bootstrap mostly recycles those three observations. The external rig has 17 bearings, **14 forecastable**. Report all 17 for alarm coverage and use the 14 paired errors for external model comparisons. Pooling three same-rig and 14 external test errors obscures the transfer question. The original external bootstrap interval for improvement over the forest already spans zero.

### 3. Threshold crossing is a useful target with its own failure modes

I tested first confirmed crossings of 4×, 6× and 8× commissioning RMS at the project's one-minute decision cadence. An event requires three successive above-threshold readings. Only post-alarm forecasts preceding the first crossing qualify. At 4×, 8/17 FEMTO bearings crossed during observation. At 6× and 8×, only 3/17 crossed at each level. Some crossings coincide with the first alarm, leaving no advance decision. A run ending without a crossing provides no observed time to a later crossing.

Two complementary tests expose what gets lost:

- **Uncapped time to an observed crossing.** A log-target Extra Trees regressor trained on XJTU scored 12.3, 8.4 and 11.6 minutes MAE at 4×, 6× and 8× on FEMTO, respectively. The corresponding training constants scored 15.1, 13.1 and 15.2. These estimates cover just 7, 3 and 3 external bearings with observable pre-crossing forecasts. At 4× external signed bias was −10.3 minutes. The appealing absolute errors reflect a different, highly selected target. [Observed-crossing results](results/threshold_complete_cases.csv)
- **Time to crossing capped at 30 minutes.** An observed crossing within 30 minutes gives the actual time. A full 30 minutes of observation without a crossing gives 30. Runs stopping sooner without a crossing have an unknown label. Equal-bearing external MAE was 6.5 versus 11.2 for the constant at 4×, 9.0 versus 14.6 at 6×, and 7.3 versus 6.7 at 8×. At 4×, only 523 of 579 eligible post-alarm readings had a known bounded outcome. [Bounded-target results](results/threshold_scores.csv) · [Event and censoring counts](results/threshold_inventory.csv)

This supports a trial of “time to a specified measurement limit.” It does not establish failure time or a transferable plant trip setting. Define the units, bandwidth, axis, location, duty point, confirmation delay and authority for the limit first. A multiple of baseline acceleration RMS does not directly implement an ISO vibration zone. Machine and measurement applicability matter. [ISO 20816-3 scope](https://www.iso.org/standard/89922.html)

### 4. Detection, transfer and abstention

Nine of 17 FEMTO bearings had six minutes or less of hard-alarm warning, including three with no alarm. The hard alarm provided 30 minutes on 7/17. Waiting for a post-alarm point forecast of 30 minutes or less provided that much warning on only 3/17. This is partly structural. A predictor that starts at an alarm cannot issue an earlier warning. Later alerts could still reduce the burden of investigating early alarms. That question requires healthy operating exposure and an explicit intervention policy.

**Full-run waveform test.** I retrieved the original two-channel FEMTO recordings for all 4,155 one-minute decision points, including the period before the hard alarm. Every selected ZIP member passed its CRC check and both RMS values matched the existing archive. I applied the existing watch's settings without tuning them to FEMTO: 20 commissioning readings, robust log-feature deviations, an EWMA with span 5, and three successive scores above 4. The spectral watch used band energies, envelope modulation above a 2 kHz carrier cutoff, and a high-frequency fourth-moment statistic across short, overlapping frames. This is one detector configuration on a previously examined rig.

| FEMTO warning rule | Any advance warning | At least 30 min | First warning within first 35% of run |
|---|---:|---:|---:|
| Original 2× RMS alarm | 14/17 | 7/17 | 4/17 |
| Existing time-domain multi-feature watch | 16/17 | 12/17 | 8/17 |
| New full-band spectral watch | 16/17 | 12/17 | 7/17 |
| Spectral watch with only two bands below 1.5 kHz | 12/17 | 6/17 | 2/17 |

The full-band watch and the existing multi-feature watch gave 30 minutes on the **same twelve bearings**. Spectrum did change individual warning times. For Bearing1_4 the warning increased from 54.8 to 138.8 minutes. For Bearing3_2 it decreased from 244.7 to 207.7. First-35% triggers quantify a workload proxy. The recordings contain no verified healthy interval or damage-onset time, so calling those triggers false alarms or correct detections would go beyond the evidence. A detector can also game a lead-time-only objective by firing immediately after commissioning. Evaluate alerts per verified healthy operating hour alongside useful lead, and choose lead from the site's actual preparation time. [Per-bearing waveform results](results/waveform_watch.csv) · [Pinned waveform source](https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/tree/129d43e0aa71e1da992bb4c0f69d54fd990c58cf)

The direction of the terminal vibration shift is reproducible, but the numbers depend on which endpoint and signal are used. The trend member uses the median **smoothed** log RMS level at the last positive-RUL, post-alarm decision for each training bearing. On that definition, the back-transformed levels were 10.4× in development and 4.0× on forecastable FEMTO bearings. Using the final available raw ratio of all runs gives 12.8× and 6.5×. The observed shift is consistent with transfer bias. Different acquisition, duty, sample windows and degradation paths also change across rigs. The endpoint comparison cannot isolate a causal stop-rule effect, and the terminal level of a new bearing is unavailable at prediction time.

Claude's quoted disagreement correlations reproduce for **relative** disagreement, computed as absolute member difference divided by the blended prediction. Row-level Spearman correlations with absolute error were −0.43 internal and −0.22 external. For disagreement in raw minutes the same correlations were −0.23 and +0.12. Aggregating a whole run changes the calculation again and uses information unavailable at the first alarm.

I tested a separate, live-available score using distance from the first ten readings' median RMS and kurtosis on both axes to the nearest commissioning reference, scaled using training bearings. I held each development condition out in turn. Its bearing-level rank correlation with error was −0.22, below the proposed +0.3 criterion. A cutoff at the median development score retained 6/11 development bearings, 0/3 internal and 4/14 external. External MAE among those four was 39.1 versus 47.9 on all 14. The internal coverage and development correlation rule this score out as a release gate. Selecting the lowest-scoring half of each test rig afterward would mask the coverage failure. [Bearing checks](results/bearing_checks.csv)

**Few-shot result.** Holding out each of FEMTO's six learning bearings in turn, a fixed blend trained on the other five scored 25.2 minutes MAE, versus 45.0 with XJTU alone and 28.3 for the local median constant. Local fitting helped 5/6 versus XJTU. Pooling the other five with XJTU scored 29.0. The earlier experiment on a different subset likewise suggested a benefit from local examples. These are completed accelerated runs from one rig. Five local failures are a substantial data requirement and do not establish an onboarding guarantee. [Few-shot comparisons](results/few_shot.csv)

### 5. Delivery, RAG and the shutdown calculator

| Proposed change | Decision and reason |
|---|---|
| Refit at startup, loosen dependency ranges | I reproduced the failure. All eight handoff tests passed under the pinned scikit-learn 1.10.0. In an isolated 1.9.1 installation, deserialization failed before the first test. Ship the pinned environment, verify its model hash and run a golden replay when building the release. Train and version any replacement artifact separately. A restart-time refit breaks traceability to the tested artifact, and a dependency range does not establish compatibility. [scikit-learn persistence guidance](https://scikit-learn.org/stable/model_persistence.html) |
| Build and evaluate a thin RAG | High priority for the demo. A tested, callable telemetry tool, temporal evidence store, access checks and planner exist. A running document index, answer generator and evaluated end-user interface are absent. The 24-case answer suite has no run results. Several cases have answerable factual content, including units, sensor bandwidth and pump terminology, although only one is labelled “explanation.” A generic refusal should fail those cases. |
| Add answerable, multilingual, exact-part and work-order questions | Use a clearly fictional asset dossier for demo records and an approved source for maintenance guidance. Hold out paraphrases, include wrong-component and stale records, and compare with always-refuse and no-retrieval baselines. Score document/asset hit rate, supported claims, useful answer coverage and correct abstention separately. French and Darija evaluations need proficient reviewers. An API key is optional for retrieval tests and human grading. Blindly chunking DOC-01–07 conflicts with the source register, which marks all 16 entries unapproved for production ingestion. |
| Link the price model and offer an act-by date | Link the calculator to **already feasible and authorized** outage windows. For a risk-based economic decision, estimate a time-dependent failure distribution, distinguish failure before the window from planned work while the asset survives, and account for duty, production margin, repair duration and the cost of deferral. The existing financial workbook uses assumptions. Price alone does not establish lost contribution or the cost of one minute of timing error. A lab-minutes-to-plant-days slider supplies no validation and is a poor basis for an operational date. [Local financial assumptions](../ocp-financial-analysis/OCP-business-and-financial-analysis.md) |
| Lead with a decision story | Demonstrate what the expert knows about a specific asset, the evidence it used and the next appropriate decision. Show the cross-rig baseline beside the selected model. An independently approved work-order deadline is already a valid basis for illustrating scheduling. |

If the proposed hardware is the ADXL335, its selectable bandwidth extends to 1.6 kHz on X/Y and 550 Hz on Z. The installed capacitors can lower those limits. A 25.6 ksample/s ADC cannot establish sensitivity above the sensor and analog front end's passband. The project's previous source audit already identified this issue. The lab detector's band-limited variant is a feature restriction on research recordings, not a validation of the installed sensor. [Analog Devices ADXL335](https://www.analog.com/en/products/adxl335.html)

### Evidence and reproduction

Run `python outputs/rul-review/check_review.py` with the [study's pinned dependencies](../rul-study/requirements.txt). The script writes its own result tables. It checks the release hash, refits the two blend members against saved predictions, uses equal bearing weight for point scores, and records the selected cutoffs' consequences on each bearing. Repeated readings supply useful timing information but do not constitute independent failure cases.

Run `python outputs/rul-review/waveform_watch.py PATH_TO_FEMTO_ZIP` to reproduce the full-trajectory warning comparison. The reader stops after verifying every selected full-run recording. The duplicate truncated challenge files are unnecessary. This review used additional waveform measurements of the existing FEMTO bearings. It introduces no new independent fleet.

**Delivery order.** First package the pinned replay and connect it to a demonstrable, source-citing expert using a labelled local dossier. In parallel, retain the existing multi-feature watch as the simple challenger and collect verified healthy exposure and maintenance outcomes. Next evaluate the 0.509 calibration and the cost-matched constant prospectively, with acceptance limits fixed from site needs. Trial time-to-threshold only where a site owns the threshold and its measurement definition. Add economic ranking once the feasible outage windows, costs and duty schedule are independently available. The proposed ratio bands, commissioning abstention gate and lab-to-calendar conversion do not meet the evidence needed for release.
