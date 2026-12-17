"""Choose on development bearings, then score a frozen artifact on the two test rigs."""
import argparse
import hashlib
import json
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from prepare import OUT, ROOT
from prognosis import DIAG, RECIPES, Recipe, fit, forecast, trajectory
from waveforms import TARGET

RESULT= ROOT / 'results'
KEY= ['asset','snapshot']
MODEL= RESULT / 'bearing_model.joblib'


def load(split):
    data= pd.read_csv(OUT / f'{split}.csv')
    diag= pd.read_csv(OUT / 'fault_severity' / f'{split}.csv',usecols=KEY+DIAG)
    wave= pd.read_csv(TARGET / f'{split}.csv')
    data= data.merge(diag,on=KEY,validate='1:1').merge(wave,on=KEY,how='left',validate='1:1')
    return pd.concat([trajectory(g) for _, g in data.groupby('asset')],ignore_index=True)


def score(recipe, model, held, protocol, gate='hard'):
    part= held[(held[gate+'_age'] >= 0) & (held.rul_min > 0)]
    out= part[['asset','condition','elapsed_min','rul_min']].copy()
    out['prediction']= forecast(recipe,model,part) if len(out) else np.nan
    out['model']= recipe.name
    out['protocol']= protocol
    out['gate']= gate
    return out


def errors(rows):
    err= rows.prediction-rows.rul_min
    return rows.assign(abs_error=abs(err),positive_error=err.clip(lower=0),bias=err,
                       asymmetric_loss=abs(err)+err.clip(lower=0))


def summarize(rows):
    keys= ['protocol','gate','model']
    metrics= ['abs_error','positive_error','bias','asymmetric_loss']
    units= errors(rows).groupby(keys+['asset'])[metrics].mean()
    return units.groupby(keys).mean().assign(bearings=units.groupby(keys).size(),
                 worst_bearing=units.abs_error.groupby(keys).max()).reset_index()


def detectors(data):
    records= []
    for asset, g in data.groupby('asset'):
        for gate in ['hard','soft','multi']:
            part= g[(g[gate+'_age']>=0) & (g.rul_min>0)]
            lead= part.rul_min.iloc[0] if len(part) else np.nan
            records.append(dict(asset=asset,gate=gate,decisions=len(part),lead_min=lead,
                                lead_fraction=lead/g.rul_min.max(),endpoint_min=g.rul_min.max()))
    return pd.DataFrame(records)


def evaluate(training, held, recipes, protocol):
    if set(training.asset) & set(held.asset):
        raise ValueError('Asset overlap')
    rows= []
    for recipe in recipes:
        model= fit(recipe,training)
        rows.append(score(recipe,model,held,protocol))
        if recipe.name in ['early_training','multi_training']:
            rows.append(score(recipe,model,held,protocol,recipe.gate))
    return pd.concat(rows,ignore_index=True)


def development():
    dev= load('development')
    rows= []
    for key in ['condition','asset']:
        for name, held in dev.groupby(key):
            print(key, name, flush=True)
            rows.append(evaluate(dev.loc[~dev[key].eq(name)],held,RECIPES,key))
    pred= pd.concat(rows,ignore_index=True)
    freeze(dev,pred)


def freeze(dev,pred):
    metrics= summarize(pred)
    metrics.to_csv(RESULT/'development_scores.csv',index=False)
    detectors(dev).to_csv(RESULT/'development_alarms.csv',index=False)
    pred.to_csv(RESULT/'development_predictions.csv.gz',index=False)
    ranking= metrics[metrics.gate.eq('hard')].groupby('model').abs_error.mean().sort_values()
    best= next(r for r in RECIPES if r.name == ranking.index[0])
    # Use the same weight per bearing in the cross-validated residual distribution.
    res= errors(pred[(pred.model == best.name) & (pred.protocol == 'asset') & (pred.gate == 'hard')])
    res= res.sort_values('abs_error')
    weights= 1/res.groupby('asset').asset.transform('size')
    radius= float(res.abs_error.iloc[np.searchsorted(weights.cumsum(),.8*weights.sum())])
    bundle= dict(recipe=asdict(best),model=fit(best,dev),radius_min=radius,sklearn=sklearn.__version__,
                 assets=sorted(dev.asset.unique()), columns=best.columns)
    joblib.dump(bundle,MODEL,compress=3)
    manifest= {k:v for k,v in bundle.items() if k != 'model'}
    manifest['selection']= 'Lowest average of hard-gate bearing-macro MAE in leave-one-bearing and leave-one-condition-out development folds'
    manifest['sha256']= hashlib.sha256(MODEL.read_bytes()).hexdigest()
    (RESULT/'freeze.json').write_text(json.dumps(manifest,indent=2))
    print(ranking.to_string(),flush=True)


def final():
    manifest= json.loads((RESULT/'freeze.json').read_text())
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Frozen artifact mismatch')
    bundle= joblib.load(MODEL)
    best= Recipe(**bundle['recipe'])
    dev= load('development')
    records, alarms= [], []
    for split in ['test','external']:
        data= load(split)
        if set(data.asset) & set(bundle['assets']):
            raise ValueError('Training overlap')
        refs= [r for r in RECIPES if r.name in {'original_forest','alarm_countdown','training_median'}-{best.name}]
        records.extend([evaluate(dev,data,refs,split),score(best,bundle['model'],data,split)])
        alarms.append(detectors(data).assign(split=split))
    rows= pd.concat(records,ignore_index=True)
    selected= rows.model.eq(best.name)
    rows.loc[selected,'low']= (rows.loc[selected,'prediction']-bundle['radius_min']).clip(lower=0)
    rows.loc[selected,'high']= rows.loc[selected,'prediction']+bundle['radius_min']
    rows.to_csv(RESULT/'final_predictions.csv.gz',index=False)
    pd.concat(alarms).to_csv(RESULT/'final_alarms.csv',index=False)
    scores= summarize(rows)
    scores.to_csv(RESULT/'final_scores.csv',index=False)
    print(scores.to_string(index=False))


if __name__ == '__main__':
    parser= argparse.ArgumentParser()
    parser.add_argument('stage',choices=['development','final'])
    args= parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        (development if args.stage == 'development' else final)()
