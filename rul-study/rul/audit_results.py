"""Summarize paired errors and empirical interval performance at the bearing level."""
import hashlib
import json

import numpy as np
import pandas as pd

from experiment import RESULT, KEY, load, fit, forecast, Recipe, score, summarize, errors


def summarize_results():
    manifest= json.loads((RESULT/'freeze.json').read_text())
    best= manifest['recipe']['name']
    dev= pd.read_csv(RESULT/'development_predictions.csv.gz')
    final= pd.read_csv(RESULT/'final_predictions.csv.gz')
    data= pd.concat([dev[dev.protocol.eq('asset')],final],ignore_index=True)
    rows= errors(data[data.model.isin([best,'original_forest']) & data.gate.eq('hard')]).copy()
    rows['horizon']= pd.cut(rows.rul_min,[0,5,30,100,np.inf],labels=['0–5','>5–30','>30–100','>100'])
    slices= rows.groupby(['protocol','model','horizon'],observed=True)
    slices.agg(decisions=('abs_error','size'),bearings=('asset','nunique'),row_mae=('abs_error','mean'),
               row_bias=('bias','mean'),average_prediction=('prediction','mean')).to_csv(RESULT/'horizon_errors.csv')
    units= rows.groupby(['protocol','model','asset']).agg(mae=('abs_error','mean'),bias=('bias','mean'),
              decisions=('bias','size'),positive_error=('positive_error','mean'),first_error=('bias','first'),
              max_overestimate=('bias','max')).reset_index()
    units.to_csv(RESULT/'per_bearing.csv',index=False)
    inventory= pd.concat([pd.read_csv(RESULT/'development_alarms.csv').assign(split='asset'),
                           pd.read_csv(RESULT/'final_alarms.csv')])
    evidence= dict(sha256=manifest['sha256'])
    rng= np.random.default_rng(2026)
    for split, name in [('asset','development_XJTU'),('test','internal_XJTU'),('external','external_FEMTO')]:
        a= rows[rows.protocol.eq(split) & rows.model.eq(best)].copy()
        a['low']= (a.prediction-manifest['radius_min']).clip(lower=0)
        a['high']= a.prediction+manifest['radius_min']
        a['covered']= a.rul_min.between(a.low,a.high)
        a['width']= a.high-a.low
        means= a.groupby('asset')[['covered','width','abs_error','positive_error','rul_min']].mean()
        by_model= units[units.protocol.eq(split)].pivot(index='asset',columns='model',values='mae')
        gain= by_model.original_forest-by_model[best]
        alarms= inventory[(inventory.split == split) & (inventory.gate == 'hard')]
        ci= np.quantile(rng.choice(gain,size=(20000,len(gain)),replace=True).mean(axis=1),[.025,.975])
        evidence[name]= dict(forecasted_bearings=len(means),total_bearings=len(alarms),decisions=len(a),
            macro_mae_min=means.abs_error.mean(),row_mae_min=a.abs_error.mean(),
            original_forest_macro_mae_min=by_model.original_forest.mean(),zero_forecast_macro_mae_min=means.rul_min.mean(),
            mean_positive_error_min=means.positive_error.mean(),paired_wins=int((gain>0).sum()),
            bootstrap_gain_interval_min=ci.tolist(),worst_bearing_mae_min=means.abs_error.max(),
            interval_coverage=means.covered.mean(),mean_interval_width_min=means.width.mean(),
            median_warning_among_forecasted_min=alarms.lead_min.median(),
            five_or_fewer_minutes_mean_prediction=a.loc[a.rul_min<=5,'prediction'].mean())
    (RESULT/'model_evidence.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    print(json.dumps(evidence,indent=2))


def retrospective():
    # Requested after the frozen transfer evaluation. Keep the original model and scores intact.
    dev= load('development')
    external= load('external')
    train= external.asset.str.endswith(('_1','_2'))
    local, held= external[train], external[~train]
    recipe= Recipe(**json.loads((RESULT/'freeze.json').read_text())['recipe'])
    rows= []
    for source, training in [('XJTU',dev),('six_FEMTO_learning',local),('pooled',pd.concat([dev,local]))]:
        for r in [recipe,Recipe('training_median','median'),Recipe('zero_horizon','zero')]:
            rows.append(score(r,fit(r,training),held,source))
    summarize(pd.concat(rows)).to_csv(RESULT/'retrospective_FEMTO.csv',index=False)


if __name__ == '__main__':
    summarize_results()
    retrospective()
