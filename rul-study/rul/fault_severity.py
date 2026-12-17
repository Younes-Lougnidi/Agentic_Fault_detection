"""Reduced-input implementation of tataset-main/prep/rtf_validate.py and Stage 3 S2."""
import json
import hashlib

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from prepare import ROOT, RAW, OUT, FEATURES
from validate import RESULTS, evaluate, fit_forest

PUMP_STATS = ['rms','kurtosis','skewness','p2p']
RIG_STATS = ['centered_rms','kurtosis_pearson','skewness','peak2peak']
EXTRA = ['fault_score','bearing_fault_score','severity_index']
MODEL_DIR = ROOT / 'models/bearing_rul'


def transform(values):
    return np.sign(values) * np.log1p(np.abs(values))


def standardize(values, reference):
    return (values-reference.mean(axis=0))/(reference.std(axis=0)+1e-6)


def top3(z):
    return np.sort(np.abs(z),axis=-1)[...,-3:].mean(axis=-1)


def strongest_axis(z):
    return z[np.arange(len(z)),top3(z).argmax(axis=1)]


def train_classifier():
    src = pd.read_csv(ROOT/'vibration_dataset.csv',low_memory=False)
    features, labels = [], []
    for _,g in src.loc[src.qc_ok].groupby(['setup','speed_pct']):
        raw = np.stack([g[[f'ch{ch}_{f}' for f in PUMP_STATS]].to_numpy() for ch in (1,2,4,5)],axis=1)
        x = transform(raw)
        baseline = ((g.fault_family=='healthy') & (g.condition!='healthy noise')).to_numpy()
        z = standardize(x,x[baseline])
        for day in g.loc[baseline,'condition'].unique():
            session = (g.condition==day).to_numpy()
            z[session] = standardize(x[session],x[baseline & ~session])
        features.append(strongest_axis(z))
        labels.extend(g.fault_family)
    families,y = np.unique(labels,return_inverse=True)
    weights = len(y)/(len(families)*np.bincount(y)[y])
    params = dict(objective='multiclass', num_class=len(families), learning_rate=.05,num_leaves=15,min_data_in_leaf=20,feature_fraction=.5,
                  bagging_fraction=.8,bagging_freq=1,lambda_l2=1,seed=7,deterministic=True,force_col_wise=True,num_threads=2,verbosity=-1)
    booster = lgb.train(params,lgb.Dataset(np.concatenate(features),label=y,weight=weights),num_boost_round=300)
    return booster, list(families)


def enrich(g,booster,classes):
    g = g.sort_values('elapsed_min').copy()
    x = transform(np.stack([g[[f'{f}_{axis}' for f in RIG_STATS]].to_numpy() for axis in 'HV'],axis=1))
    # Fixed commissioning horizon. No run length or future endpoint enters any predictor.
    ref = x[:10]
    z = standardize(x,ref)
    blocks = np.arange(10)*4//10
    calibration = np.concatenate([top3(standardize(ref[blocks==b],ref[blocks!=b]).reshape(-1,8)) for b in range(4)])
    limit = np.quantile(calibration,.99)
    if not np.isfinite(limit) or limit<=0:
        raise ValueError('Invalid commissioning reference')
    probs = booster.predict(strongest_axis(z),num_threads=2)
    g['fault_score'] = 1-probs[:,classes.index('healthy')]
    g['bearing_fault_score'] = probs[:,classes.index('bearing')]
    g['severity_index'] = top3(z.reshape(-1,8))/limit
    g['predicted_family'] = np.array(classes)[probs.argmax(axis=1)]
    g.loc[g.index[:10],EXTRA+['predicted_family']] = np.nan
    return g.drop(columns=['centered_rms_H','centered_rms_V'])


def main():
    dest = OUT/'fault_severity'
    for directory in (dest,MODEL_DIR,RESULTS): directory.mkdir(exist_ok=True,parents=True)
    booster,classes = train_classifier()
    variance = []
    for rig in ['xjtu','femto']:
        t = pd.read_csv(RAW/f'{rig}_features.csv',usecols=['axis','bearing','snapshot','variance'])
        t['asset'] = rig+'/'+t.bearing
        wide = t.pivot(index=['asset','snapshot'],columns='axis',values='variance')
        variance.append(np.sqrt(wide).add_prefix('centered_rms_'))
    centered = pd.concat(variance)
    for split in ['development','test','external']:
        source = pd.read_csv(OUT/f'{split}.csv').join(centered,on=['asset','snapshot'],validate='one_to_one')
        if source[['centered_rms_H','centered_rms_V']].isna().any().any(): raise ValueError('Missing centered RMS')
        table = pd.concat([enrich(g,booster,classes) for _,g in source.groupby('asset')],ignore_index=True)
        if table.loc[table.minutes_since_alarm.notna(),EXTRA].isna().any().any(): raise ValueError('Missing prediction input')
        table.to_csv(dest/f'{split}.csv',index=False)
        if split=='development': dev=table
    booster.save_model(str(MODEL_DIR/'pump_fault_classifier.txt'))
    spec = dict(families=classes,features=FEATURES+EXTRA,calibration_minutes=10, pump_csv_sha256=hashlib.sha256((ROOT/'vibration_dataset.csv').read_bytes()).hexdigest())
    (MODEL_DIR/'schema.json').write_text(json.dumps(spec,indent=2))
    joblib.dump(fit_forest(dev, FEATURES+EXTRA),MODEL_DIR/'fault_severity_forest.joblib')
    records = []
    for key in ['asset','condition']:
        for fold in dev[key].unique():
            held = dev[key].eq(fold)
            for variant,extra in [('original',[]),('fault_only',EXTRA[:2]),('severity_only',EXTRA[2:]),('fault_and_severity',EXTRA)]:
                rows = evaluate(dev[~held],dev[held],f'hold_out_{key}',fold,FEATURES+extra)
                records.extend(dict(variant=variant,**r) for r in rows)
    metrics = pd.DataFrame(records)
    metrics.to_csv(RESULTS/'fault_severity_per_bearing.csv',index=False)
    scores = metrics.groupby(['protocol','variant']).agg(forecasted=('mae_min','count'),bearings=('asset','size'),mae_min=('mae_min','mean'),worst_mae_min=('mae_min','max'),mean_overestimate_min=('overestimate_min','mean'),worst_first_overestimate_min=('first_alarm_error_min','max'))
    scores.to_csv(RESULTS/'fault_severity_summary.csv')
    print(scores.round(2).to_string())

if __name__=='__main__':
    main()
