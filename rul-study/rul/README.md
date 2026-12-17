# Bearing RUL prototype

The target is minutes from a vibration reading to the final recorded snapshot of a complete laboratory bearing run. Forecasts start at the first confirmed alarm. The alarm is an operational proxy for detectable degradation. The physical onset of damage is unknown.

## Reproduce from the project directory

```powershell
.\.venv\Scripts\python.exe rul/fetch.py
.\.venv\Scripts\python.exe rul/prepare.py
.\.venv\Scripts\python.exe rul/validate.py
```

The downloaded feature CSVs and their SHA-256 manifest live in `data/raw/rul_datasets`. With those files present the last two commands run offline. The dataset contains published snapshot statistics. A future model that uses frequency bands or raw waveforms will need the original signals. The extraction code and CSVs come from this [pinned feature repository](https://github.com/bhavjeetsinghh/bearing-early-warning-transfer/tree/85b244f6e39668836a9bd1f601b5ff2cd1f439d9). Attribute the original [XJTU-SY experiment](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) and [FEMTO/PRONOSTIA experiment, NASA item 10](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) as well. The feature tables have been checked for structural consistency. Re-extraction from the original waveforms remains an independent verification opportunity.

## What a row means

`data/processed/bearing_rul` holds one CSV per split and an inventory by bearing. Each row is one forecast opportunity at a nominal one-minute cadence. XJTU-SY records a snapshot every minute. For FEMTO the pipeline takes every sixth ten-second snapshot. The label still uses the original final snapshot, including a fractional minute if the run ended between forecast opportunities. The FEMTO inputs cover the complete learning and full test trajectories. Labels here use the final recorded snapshot and can differ from published challenge answers. The two rigs have different acquisition windows and operating conditions.

A provisional alarm uses the first ten minute-spaced readings as a commissioning reference. Three successive readings above twice the reference RMS on the more elevated of the two normalized axes trigger an alarm at the third reading. A quiet bearing has no RUL forecast. A bearing with damage already present during commissioning may give a misleading reference. Rows at the endpoint are excluded from fitting and scoring. `FEATURES` in `prepare.py` lists the permitted predictor columns. Always select those columns explicitly. The target, bearing identity, split, filenames and run length belong outside the predictor matrix.

## Model development and acceptance

The development set contains XJTU-SY bearings 1 through 4 in each condition. Bearing 5 in each condition forms the internal test set. All FEMTO bearings form the external test set. Source features and run completeness can be inspected, but use only development RUL errors to choose settings. The default evaluator tests each unseen bearing and separately holds out each entire speed/load condition. Keep any future tuning, feature selection, scaling, or interval calibration inside each training fold. Use inner folds grouped by bearing for tuning. The elapsed-time baseline uses the median training-bearing life remaining at alarm, counted down from that point. The forest uses equal total sample weight per bearing.

`outputs/bearing_rul/development_per_bearing.csv` records alarm coverage, lead time, first-alarm error, mean positive overestimate and error by bearing. Summary MAE averages bearing errors equally across bearings with forecasts. Missed alarms are retained in the denominator for detection coverage. The baseline interval uses training-bearing 10th and 90th percentiles of life at alarm. Its coverage and width are diagnostics for the countdown baseline only. Model-specific intervals still need independent bearing-level calibration and testing. With only 12 development bearings, individual misses can materially change coverage.

After freezing the model, alarm, preprocessing and interval rules, run `rul/validate.py --final` with the same Python interpreter to score the three internal and 17 external bearings separately. Compare the candidate with the countdown baseline, check missed alarms and the worst overestimate, and report coverage alongside interval width. Agree on an acceptable overestimate and maintenance lead time with the operator before interpreting results as operationally useful. To translate a lab result into plant hours requires vibration histories from the target machine with operating hours, speed/load, and documented failure or replacement events. Preventive replacements require a censoring policy.

## Fault and severity experiment

Run `.\.venv\Scripts\python.exe rul/fault_severity.py` after preparing the original splits. The script refits the transfer classifier described in `tataset-main.zip` (`prep/rtf_validate.py`) on the local pump `vibration_dataset.csv`. It implements its balanced multiclass LightGBM recipe on the four shared statistics (centered RMS, Pearson kurtosis, skewness and peak-to-peak). It standardizes each channel against its operating baseline and uses the channel with the largest mean of its three strongest absolute deviations. For the bearing rigs, centered RMS is derived from the published variance. Each target bearing supplies its first ten minute-spaced readings for commissioning. Those readings have no diagnostic predictions.

The augmented splits live in `data/processed/bearing_rul/fault_severity`. The forest consumes `fault_score` (one minus the healthy class score), `bearing_fault_score` (bearing class score) and `severity_index`. The index follows the attachment's TopZ/S2 method, using the three strongest deviations across eight axis-specific measurements divided by the commissioning 99th percentile estimated with four held-out time blocks. With ten reference readings this threshold has substantial sampling uncertainty. `predicted_family` records the classifier's top class for inspection. All diagnostic outputs are estimates. The RUL datasets provide no per-minute fault-family or physical-damage labels for validating these estimates. The attachment's spectral rules require additional waveform inputs.

`models/bearing_rul` contains the fitted pump classifier, the 14-feature RUL forest and its ordered input schema. To predict from an augmented CSV, select a post-alarm row and pass its `schema.json` feature columns in order to the saved forest's `predict` method. Output is minutes to the recorded endpoint. The frozen internal and external test splits have been enriched for future evaluation. The comparison in `outputs/bearing_rul/fault_severity_summary.csv` uses development folds only. It includes original, fault-only, severity-only and combined variants. The augmented forest had higher mean absolute error under both validation protocols.
