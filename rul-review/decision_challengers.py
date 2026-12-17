"""Evaluate fixed candidates on whole bearings, with all fitted parameters local to training."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from check_review import BLEND, HERE, MODEL, OUT, RESULT, WEIGHT_LATE, load, quantile, weights

Q= 1/(1+WEIGHT_LATE)


def evaluate(train, held, split, fold):
    assert set(train.asset).isdisjoint(held.asset)
    tr= train[(train.soft_age>=0)&(train.rul_min>0)]
    test= held[(held.hard_age>=0)&(held.rul_min>0)].copy()
    hard= train[(train.hard_age>=0)&(train.rul_min>0)]
    model= HistGradientBoostingRegressor(loss='quantile',quantile=Q,max_iter=100,
            max_leaf_nodes=9,l2_regularization=5,early_stopping=False,random_state=72)
    predicted= []
    if len(test):
        constant= quantile(hard.rul_min,weights(hard),Q)
        candidates= [('cost_constant',constant)]
        for name,training in [('direct_quantile',tr),('hard_quantile',hard)]:
            mass= weights(training)
            model.fit(training[BLEND.columns],training.rul_min,sample_weight=mass/mass.mean())
            candidates.append((name,model.predict(test[BLEND.columns]).clip(min=0)))
        for name,p in candidates:
            predicted.append(test[['asset','elapsed_min','rul_min']].assign(prediction=p,model=name,split=split,fold=fold))
    # Five-minute change in smoothed log RMS. Use a fixed early time window as a reference.
    # This supplies an alert-burden proxy, since physical damage onset is unknown.
    ref= train[train.elapsed_min.between(20,39)&train.rate.notna()]
    threshold= quantile(ref.rate,weights(ref),.99)
    alarm_rows= []
    for asset,g in held.groupby('asset'):
        rate= (g.rate.gt(threshold)&g.elapsed_min.ge(20)).rolling(2).sum().eq(2)
        for name,flag in [('multi',g.multi_age>=0),('rate',rate),('multi_or_rate',(g.multi_age>=0)|rate)]:
            part= g[flag & g.rul_min.gt(0)]
            lead= part.rul_min.iloc[0] if len(part) else np.nan
            alarm_rows.append(dict(split=split,fold=fold,asset=asset,model=name,threshold=threshold,
                   lead_min=lead,lead30=bool(lead>=30),early35=bool(len(part) and
                   part.elapsed_min.iloc[0]<.35*g.elapsed_min.max())))
    return predicted,alarm_rows


def main():
    data= {s:load(s) for s in ('development','test','external')}
    for frame in data.values():
        frame['rate']= frame.groupby('asset').log_level.diff(5)/5
    dev= data['development']
    folds= [('hold_condition',c,dev[dev.condition!=c],g) for c,g in dev.groupby('condition')]
    # Each repeat holds out one bearing per speed/load condition in each of four folds.
    for seed in [17,31,72]:
        rng= np.random.default_rng(seed)
        groups= [rng.permutation(sorted(g.asset.unique())) for _,g in dev.groupby('condition')]
        for i,ids in enumerate(zip(*groups)):
            mask= dev.asset.isin(ids)
            folds.append((f'grouped_{seed}',str(i),dev[~mask],dev[mask]))
    folds.extend((s,'frozen',dev,data[s]) for s in ('test','external'))
    rows,alarms= [],[]
    for split,fold,train,held in folds:
        p,a= evaluate(train,held,split,fold)
        rows.extend(p)
        alarms.extend(a)
    pd.DataFrame(alarms).to_csv(OUT/'rate_watch.csv',index=False)
    oof= pd.read_csv(RESULT/'development_predictions.csv.gz').query("model==@BLEND.name and protocol=='asset' and gate=='hard'")
    frozen= pd.read_csv(RESULT/'final_predictions.csv.gz').query("model==@BLEND.name")
    factors= {}
    for offset in (0,1):
        ratio= (oof.rul_min+offset)/(oof.prediction+offset)
        for name,q in [('median',.5),('conservative',Q)]:
            method= f'{name}_offset{offset}'
            factor= quantile(ratio,weights(oof),q)
            factors[method]= factor
            rows.append(frozen.assign(model=method,prediction=((frozen.prediction+offset)*factor-offset).clip(lower=0),
                                      split=frozen.protocol,fold='frozen'))
    rows.append(frozen.assign(model='released',split=frozen.protocol,fold='frozen'))
    pred= pd.concat(rows,ignore_index=True)
    error= pred.prediction-pred.rul_min
    pred= pred.assign(mae=abs(error),late=error.clip(lower=0),loss=abs(error)+error.clip(lower=0))
    per_asset= pred.groupby(['split','model','asset'])[['mae','late','loss']].mean()
    per_asset.to_csv(OUT/'challengers_by_bearing.csv')
    summary= per_asset.groupby(['split','model']).mean()
    summary.to_csv(OUT/'challengers.csv')
    pred[pred.rul_min.le(10)].groupby(['split','model']).agg(
        readings=('asset','size'),bearings=('asset','nunique'),mean_prediction=('prediction','mean'),
        mean_actual=('rul_min','mean'),row_late=('late','mean')).to_csv(OUT/'challengers_last10.csv')
    decisions= []
    for split in ('test','external'):
        for method,group in pred[pred.split.eq(split)].groupby('model'):
            action= group[group.prediction.le(30)].sort_values('elapsed_min').groupby('asset').first()
            decisions.append(dict(split=split,method=method,total_bearings=data[split].asset.nunique(),
                     alerts=len(action),lead_at_least_30=int(action.rul_min.ge(30).sum()),
                     late_alerts=int(action.rul_min.lt(30).sum()),
                     mean_lead_min=action.rul_min.mean()))
    pd.DataFrame(decisions).to_csv(OUT/'action_at_30.csv',index=False)
    sha= hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha!=json.loads((RESULT/'freeze.json').read_text())['sha256']:
        raise ValueError('Model hash mismatch')
    card=dict(model_sha256=sha,method='development_bearing_weighted_ratio_quantile',
              quantile=Q,factor=factors['conservative_offset0'],target='minutes to the recorded laboratory endpoint',
              usage='retrospective lab comparison only', scoring='late minutes weighted twice as heavily as early minutes',
              comparison={s:{m:summary.loc[(s,m)].to_dict() for m in ['released','conservative_offset0','cost_constant','direct_quantile']}
                          for s in ('test','external')})
    (OUT/'shadow_calibration.json').write_text(json.dumps(card,indent=2,allow_nan=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
