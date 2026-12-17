# Bearing remaining-life study

The selected model reduced mean absolute error from 39.1 to **24.3 minutes on three reserved XJTU bearings**. On the independent FEMTO rig it scored **47.9 minutes**. A constant prediction learned from the training bearings scored 41.0 there. The model is suitable for a lab demonstration and for exercising a maintenance assistant. The evidence does not establish a replacement deadline for an installed machine.

## What the forecast predicts

A prediction estimates the minutes from the current vibration reading to the final recorded snapshot of a complete accelerated bearing experiment. FEMTO uses the full learning and full test trajectories at one-minute decision intervals. Original challenge submissions used truncated test trajectories. These results concern the full-run endpoint defined in the supplied project. [XJTU-SY experiment](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) · [PRONOSTIA experiment](https://publiweb.femto-st.fr/tntnet/entries/1528/documents/author/data)

The first ten readings establish each axis's commissioning RMS. Three consecutive readings above twice the reference on the more elevated axis start numerical forecasting at the third reading. The first three readings above 1.3 times reference provide an earlier marker. Each predictor uses only observations available at its decision time. Predictors exclude endpoint, identity, run length, hindsight failure mode and percentage of total lifetime.

The model gives equal weight to two estimates. Extra Trees learns log remaining minutes from the earlier marker onward, using elapsed alarm times, smoothed RMS growth, kurtosis and axis imbalance. A second estimate projects the remaining distance to a typical terminal log RMS level using recent growth, with a correction toward historical warning duration when growth is weak. Both the typical endpoint level and warning duration come entirely from training bearings. The live model consumes eight time-domain statistics per minute across two axes and computes its own history features.

## Accuracy and uncertainty

Each bearing with a forecast gets the same weight. All models in this table were scored at identical post-alarm times. The primary comparisons keep the original uncapped target. Endpoint rows are excluded. A bearing with no alarm counts in coverage and contributes no numerical error.

| Evaluation | Bearings forecast | Scored readings | Original forest MAE | Selected MAE | Mean positive error | Worst bearing MAE |
|---|---:|---:|---:|---:|---:|---:|
| Development, hold out each bearing | 11/12 | 1,153 | 43.8 | 30.2 | 11.5 | 87.7 |
| Development, hold out each operating condition | 11/12 | 1,153 | 43.9 | 32.2 | 12.2 | 96.6 |
| Frozen internal XJTU test | 3/3 | 269 | 39.1 | 24.3 | 11.5 | 34.0 |
| Frozen external FEMTO test | 14/17 | 1,090 | 60.5 | 47.9 | 39.0 | 102.0 |

All error columns are minutes. Mean positive error averages the positive part of prediction minus actual and counts underestimates as zero. The score files also include signed bias and loss with double weight on late predictions. Data for individual bearings, first-alarm errors and worst overestimates are in [per_bearing.csv](results/per_bearing.csv).

**The near-end errors matter for planning.** With five or fewer minutes left, the selected model predicted 26.3 minutes on average on the internal test and 56.0 on the external test. Among the development readings in this bucket, the original forest predicted 18.0 versus 25.4 for the selected model. At horizons above 100 minutes, development error improved from 154.4 to 99.1. Choosing the model for lowest overall absolute error therefore trades off against performance in the final minutes. [Horizon errors](results/horizon_errors.csv)

The empirical band adds and subtracts 44.4 minutes, with a floor of zero. The radius is the equal-bearing-weighted 80th percentile of development out-of-fold absolute residuals for the selected recipe. It covered 85.1% on the three internal bearings and 65.5% on the external rig, with mean widths of 78.5 and 80.9 minutes. The returned band is descriptive. It cannot support an individual safe-runtime statement. Selection and radius estimation reused the development folds. The readout includes each rig's observed coverage. [Model evidence](results/model_evidence.json)

The internal improvement appeared on all three bearings. External improvement over the original forest appeared on 10 of 14, with worse worst-bearing error than the forest's 86.9. Resampling whole external bearings gives a descriptive 95% interval of −2.6 to +26.3 minutes for improvement. A constant zero forecast would score 39.1 on FEMTO because many alarms fire near the endpoint. It provides no usable maintenance lead. Row-weighted external MAE is 76.7 for the selected model because longer post-alarm histories have more influence.

## Critical review of Claude's recommendations

| Recommendation or claim | What the experiment found |
|---|---|
| The original model scored 43.8 minutes and transferred diagnostic features hurt | Both reproduced. The original scored 43.81 and the pump fault-plus-severity variant scored 49.47 on held-out development bearings. The diagnostic fields still have a role as separately attributed diagnostic evidence. |
| Log target, earlier onset and Extra Trees explain a roughly 20% gain | The sequence scored 41.0 for log forest, 37.3 with the soft clock, 36.0 for Extra Trees, and 35.5 with earlier training. This supports the direction and size of Claude's 35.2 result. The proposed multi-feature detector was a separate experiment. |
| Earlier alarms solve the problem | The original alarm covered 11/12, with median warning 74 min among those detected. The 1.3× rule covered the same 11 with a median of 95 min. A 20-reading robust multi-feature EWMA watch covered 12/12 with a median of 93.5 min. Scoring from those earlier markers gave 124.7 and 88.1 min MAE respectively for their own regressors. All runs end in an event, so the experiment cannot measure the false-alert burden on a healthy fleet. The RAG receives the exploratory watch flag separately. |
| Raw spectrum is the only route to earlier warning | Waveforms added measurable information. Adding 14 relative spectral, envelope and crest features improved hard-alarm history Extra Trees from 37.1 to 35.6. The time-domain multi-feature detector also flagged the previously missed development bearing. The experiment establishes neither the physical onset of its fault nor operational false-alarm performance. |
| Naive history features hurt | Their value depends on representation and training. A compact history model scored 32.0 and the trend projection alone scored 32.8. Their average scored 30.2. A clock-only tree scored 49.8. |
| Cap the label, use operating conditions, use a hybrid model | Capping training RUL at 120 min scored 35.7 against actual uncapped outcomes. Adding known RPM to compact Extra Trees scored 33.0 versus 32.0. The simple trend/tree hybrid was tested directly. A particle filter's added complexity and distributional assumptions have no measured benefit here. |
| Conformal intervals, 24-hour risk, augmentation and pooling all 32 runs | Claude's reported conformal algorithm and smoothing implementation were unavailable for exact replication. The measured loss of band coverage on FEMTO confirms a transfer problem. A 24-hour event probability would be uninformative for many of these short runs. Synthetic rows cannot supply new independent failures. Evaluation bearings were reserved for the frozen comparison. |

Twenty-four candidate recipes and baselines were compared. The winner minimized the average of bearing-held-out and condition-held-out development MAE. The final equal-weight blend was added after observing complementary development results. These are development selection scores, and repeated folds reuse the same small set of bearings. The held-back error metrics were computed after freezing. [All development scores](results/development_scores.csv) · [Frozen scores](results/final_scores.csv) · [Alarm inventory](results/final_alarms.csv)

**Using local rig data helped in a retrospective check.** On the 8 forecastable bearings among the 11 FEMTO full-test runs, the frozen recipe trained on XJTU scored 50.1. Refitting its parameters on the six FEMTO learning bearings scored 42.0. Pooling those six with XJTU development scored 41.2. This follow-up used a rig whose errors had already been examined. The shipped artifact remains the model from the original frozen comparison. [Adaptation experiment](results/retrospective_FEMTO.csv)

## Reproduction

From this folder, using Python 3.12 and the pinned dependencies, run the following commands. The bundled CSVs support the complete model comparison offline. The development command refits the artifact and updates the manifest.

```powershell
python -m pip install -r requirements.txt
python rul/experiment.py development
python rul/experiment.py final
python rul/audit_results.py
python rul/test_handoff.py -v
python rul/demo_handoff.py
```

The archive's baseline code and readme are preserved under `rul/`. The eight original time statistics and their hashes are traceable to the [pinned feature repository](https://github.com/bhavjeetsinghh/bearing-early-warning-transfer/tree/85b244f6e39668836a9bd1f601b5ff2cd1f439d9). To rebuild the optional waveform features, run `rul/waveforms.py development` and `rul/waveforms.py test` on Windows with curl available. XJTU is streamed in byte ranges. For FEMTO, provide the ZIP with `rul/waveforms.py external --femto-zip PATH`. The script matches every selected snapshot against both archived channel RMS values and checks its length. The extracted tables contain 1,284 development, 302 internal and 1,263 external snapshots, comprising commissioning and hard-alarm decisions. This experiment tested waveform features for post-alarm regression. Spectral detection before the alarm requires additional waveform extraction. [Pinned XJTU mirror](https://huggingface.co/datasets/DavidNguyen/XJTU-SY_Bearing_Datasets/tree/274226336036cd8deb2c40b4ba323af2d11a7290) · [Pinned FEMTO ZIP](https://codeload.github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset/zip/129d43e0aa71e1da992bb4c0f69d54fd990c58cf)

The RAG handoff includes a read-only tool, a local replay, and an independent work-order scheduling example. [RAG integration](../motor-fault-rag/RUL-integration.md)
