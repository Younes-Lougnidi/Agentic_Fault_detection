"""Grouped validation for forecasts made after the vibration alarm."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from prepare import FEATURES, OUT, ROOT

RESULTS = ROOT / 'outputs/bearing_rul'


def fit_forest(training, features=FEATURES):
    train = training.dropna(subset=['minutes_since_alarm']).query('rul_min > 0')
    weights = 1 / train.groupby('asset').asset.transform('size')
    model = RandomForestRegressor(n_estimators=100,min_samples_leaf=8,max_features=0.8,random_state=72,n_jobs=2)
    return model.fit(train[features],train.rul_min,sample_weight=weights)


def evaluate(training, evaluation, protocol, fold, features=FEATURES):
    if set(training.asset) & set(evaluation.asset):
        raise ValueError('A bearing appears on both sides of a fold')
    train = training.dropna(subset=['minutes_since_alarm']).query('rul_min > 0')
    durations = train.groupby('asset').rul_min.max().to_numpy()
    model = fit_forest(training, features)
    records = []
    for asset, trajectory in evaluation.groupby('asset'):
        part = trajectory.dropna(subset=['minutes_since_alarm']).query('rul_min > 0')
        base = dict(protocol=protocol,fold=fold,asset=asset,condition=trajectory.condition.iloc[0],decisions=len(part))
        if part.empty:
            records.append(base)
            continue
        # Training-run percentiles at alarm time, carried forward as a countdown.
        age = part.minutes_since_alarm.to_numpy()
        low, median, high = np.maximum(0,np.quantile(durations,[.1,.5,.9])[:,None]-age)
        actual = part.rul_min.to_numpy()
        prediction = model.predict(part[features])
        error = prediction - actual
        records.append(dict(**base,lead_min=actual[0],mae_min=np.abs(error).mean(),baseline_mae_min=np.abs(median-actual).mean(),
                            first_alarm_error_min=error[0],overestimate_min=np.maximum(0,error).mean(),
                            baseline_interval_coverage=((low<=actual)&(actual<=high)).mean(),baseline_interval_width_min=(high-low).mean()))
    return records


def main(final):
    dev = pd.read_csv(OUT / 'development.csv')
    records = []
    if final:
        for split in ['test','external']:
            records.extend(evaluate(dev,pd.read_csv(OUT / f'{split}.csv'),split,'frozen'))
    else:
        for key in ['asset','condition']:
            for value in dev[key].unique():
                held = dev[key].eq(value)
                records.extend(evaluate(dev[~held],dev[held],f'hold_out_{key}',value))
    metrics = pd.DataFrame(records)
    RESULTS.mkdir(parents=True,exist_ok=True)
    stage = 'final' if final else 'development'
    metrics.to_csv(RESULTS / f'{stage}_per_bearing.csv',index=False)
    summary = metrics.groupby('protocol').agg(bearings=('asset','size'),forecasted=('mae_min','count'),mae_min=('mae_min','mean'),
        baseline_mae_min=('baseline_mae_min','mean'),mean_overestimate_min=('overestimate_min','mean'),worst_bearing_mae_min=('mae_min','max'),
        baseline_interval_coverage=('baseline_interval_coverage','mean'),baseline_interval_width_min=('baseline_interval_width_min','mean'))
    summary.to_csv(RESULTS / f'{stage}_summary.csv')
    print(summary.round(2).to_string())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--final',action='store_true',help='Evaluate the frozen recipe on internal and external test bearings')
    main(parser.parse_args().final)
