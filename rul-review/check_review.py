"""Retrospective checks of the December review. The released model is read-only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

HERE= Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rul-study'/'rul'))
from experiment import MODEL, RESULT, load, score
from prognosis import RECIPES, fit, forecast

BLEND= next(r for r in RECIPES if r.method=='blend')
WEIGHT_LATE= 2  # The original study already reported this per-minute loss.
OUT= HERE/'results'


def weights(rows):
    return 1/rows.groupby('asset').asset.transform('size').to_numpy()


def quantile(values, mass, q):
    order= np.argsort(values)
    cumulative= np.cumsum(np.asarray(mass)[order])
    return np.asarray(values)[order][np.searchsorted(cumulative,q*cumulative[-1])]


def fitted_predictions(train, held):
    assert set(train.asset).isdisjoint(held.asset)
    return score(BLEND,fit(BLEND,train),held,'fold')


def audit_calibration(cal, held, split, measures, intervals):
    mass= weights(cal)
    ratio= cal.rul_min/cal.prediction
    assert (cal.prediction > 0).all()
    q= 1/(1+WEIGHT_LATE)
    radius= quantile(abs(cal.prediction-cal.rul_min),mass,.8)
    lower,upper= [quantile(ratio,mass,p) for p in (.1,.9)]
    factors= {'frozen':1.,'Claude_0.6':.6,'ratio_quantile':quantile(ratio,mass,q),
              'minute_loss_optimal':quantile(ratio,mass*cal.prediction,q)}
    alternatives= {name:held.prediction*factor for name,factor in factors.items()}
    alternatives.update(median_constant=quantile(cal.rul_min,mass,.5),cost_constant=quantile(cal.rul_min,mass,q))
    for name,estimate in alternatives.items():
        diff= estimate-held.rul_min
        measures.append(held[['asset','elapsed_min','rul_min']].assign(split=split,model=name,
                factor=factors.get(name,np.nan),prediction=estimate,mae=abs(diff),late=diff.clip(lower=0),
                loss=abs(diff)+(WEIGHT_LATE-1)*diff.clip(lower=0),bias=diff))
    for name,lo,hi in [('additive',(held.prediction-radius).clip(lower=0),held.prediction+radius),
                       ('multiplicative',held.prediction*lower,held.prediction*upper)]:
        intervals.append(held[['asset','rul_min','prediction']].assign(split=split,band=name,
            hit=held.rul_min.between(lo,hi),width=hi-lo,low=lo,high=hi))


def calibration(dev, baseline, final):
    measures,intervals= [],[]
    for condition, held in dev.groupby('condition'):
        train= dev[dev.condition!=condition]
        inner= pd.concat([fitted_predictions(train[train.asset!=a],g) for a,g in train.groupby('asset')])
        audit_calibration(inner,fitted_predictions(train,held),'nested_'+condition,measures,intervals)
    for split,g in final.groupby('protocol'):
        audit_calibration(baseline,g,split,measures,intervals)
    rows= pd.concat(measures)
    rows['evaluation']= rows.split.where(~rows.split.str.startswith('nested'),'nested_condition')
    by_asset= rows.groupby(['evaluation','split','model','asset']).agg(
        mae=('mae','mean'),late=('late','mean'),loss=('loss','mean'),bias=('bias','mean'),factor=('factor','first'))
    by_asset.to_csv(OUT/'calibration_by_asset.csv')
    by_asset[['mae','late','loss','bias']].groupby(['evaluation','model']).mean().to_csv(OUT/'calibration.csv')
    bands= pd.concat(intervals)
    bands['evaluation']= bands.split.where(~bands.split.str.startswith('nested'),'nested_condition')
    tables= []
    for group in ['all','rul_min','prediction']:
        bins= 'all' if group=='all' else pd.cut(bands[group],[-np.inf,5,30,100,np.inf],labels=['<=5','5-30','30-100','>100'])
        groups= ['evaluation','band','bucket']
        b= bands.assign(bucket=bins)
        per_asset= b.groupby(groups+['asset'],observed=True)[['hit','width','low','high']].mean()
        row= b.groupby(groups,observed=True).agg(rows=('hit','size'),assets=('asset','nunique'),
                        row_coverage=('hit','mean'),row_width=('width','mean'),row_lo=('low','mean'),row_hi=('high','mean'))
        tables.append(row.join(per_asset.groupby(groups,observed=True).mean().add_prefix('macro_')).assign(grouping=group))
    pd.concat(tables).to_csv(OUT/'bands.csv')


def diagnostics(data, predicted, dev):
    rows= []
    components= []
    for split,frame in data.items():
        for asset,g in frame.groupby('asset'):
            alarm= g[(g.hard_age>=0)&(g.rul_min>0)]
            multi= g[(g.multi_age>=0)&(g.rul_min>0)]
            group= predicted[predicted.asset.eq(asset)]
            row= dict(split=split,asset=asset,terminal_raw=g.rms_ratio.iloc[-1],forecast_rows=len(group))
            for gate,subset in [('hard',alarm),('multi',multi),('p_le_30',group[group.prediction<=30])]:
                row[gate+'_lead']= subset.rul_min.iloc[0] if len(subset) else np.nan
                row[gate+'_early35']= bool(len(subset) and subset.elapsed_min.iloc[0] < .35*g.elapsed_min.iloc[-1])
            if len(alarm):
                row['trend_terminal']= np.exp(alarm.log_level.iloc[-1])
            if len(group):
                train= dev[dev.asset.ne(asset)]
                compact,trend= fit(BLEND,train)
                a= forecast(next(r for r in RECIPES if r.name=='compact_et'),compact,alarm)
                b= forecast(next(r for r in RECIPES if r.name=='trend_projection'),trend,alarm)
                assert np.allclose((a+b)/2,group.prediction)
                err= abs(group.prediction-group.rul_min)
                row['mae']= err.mean()
                row['disagreement']= abs(a-b).mean()
                row['pred_last10']= group.loc[group.rul_min<=10,'prediction'].mean()
                row['true_last10']= group.loc[group.rul_min<=10,'rul_min'].mean()
                row['row_disagreement_error_corr']= spearmanr(abs(a-b),err).statistic if len(group)>1 else np.nan
                group= group.assign(disagreement=abs(a-b),relative_gap=abs(a-b)/group.prediction,abs_error=err)
                components.append(group[['asset','elapsed_min','abs_error','disagreement','relative_gap']].assign(split=split))
            rows.append(row)
    pd.concat(components).to_csv(OUT/'component_errors.csv.gz',index=False)
    return pd.DataFrame(rows)


def commissioning(group):
    ref= group.iloc[:10][['rms_H','rms_V','kurtosis_pearson_H','kurtosis_pearson_V']].median()
    return np.log(ref.to_numpy())


def shift_scores(data, units):
    refs= {a:commissioning(g) for frame in data.values() for a,g in frame.groupby('asset')}
    dev= data['development']
    def distance(asset, available):
        others= np.stack([refs[a] for a in available])
        scale= np.maximum(np.quantile(others,.75,axis=0)-np.quantile(others,.25,axis=0),.05)
        return np.linalg.norm((others-refs[asset])/scale,axis=1).min()
    scores= []
    for split,frame in data.items():
        for asset,g in frame.groupby('asset'):
            eligible= dev[dev.condition.ne(g.condition.iloc[0])] if split=='development' else dev
            scores.append(dict(asset=asset,shift=distance(asset,eligible.asset.unique())))
    units= units.merge(pd.DataFrame(scores),on='asset',validate='1:1')
    dev_pred= pd.read_csv(RESULT/'development_predictions.csv.gz')
    outer= dev_pred.query("model=='trend_tree_average' and protocol=='condition' and gate=='hard'").copy()
    condition_mae= (outer.prediction-outer.rul_min).abs().groupby(outer.asset).mean()
    units['shift_eval_mae']= units.asset.map(condition_mae).fillna(units.mae)
    available= units[units.shift_eval_mae.notna()]
    limit= available.loc[available.split.eq('development'),'shift'].median()
    units['shift_keep']= units['shift']<=limit
    return units


def capped_crossings(frame, threshold, horizon=30):
    parts,coverage= [],[]
    for asset,g in frame.groupby('asset'):
        cross= g.rms_ratio.gt(threshold).rolling(3).sum().eq(3)
        at= g.elapsed_min[cross].min()
        part= g[(g.hard_age>=0)&(g.rul_min>0)&(g.elapsed_min<at if np.isfinite(at) else True)].copy()
        # A stopped run with insufficient follow-up has an unknown future crossing time.
        known= np.isfinite(at) | (part.elapsed_min+horizon<=g.elapsed_min.iloc[-1])
        coverage.append(dict(asset=asset,crossed=bool(np.isfinite(at)),eligible=len(part),known=int(known.sum())))
        part= part[known].copy()
        part['cross_target']= np.minimum(at-part.elapsed_min,horizon) if np.isfinite(at) else horizon
        parts.append(part)
    return pd.concat(parts),coverage


def threshold_test(data):
    rows,coverage,uncapped= [],[],[]
    features= BLEND.columns
    for level in (4,6,8):
        parts= {}
        for split,frame in data.items():
            parts[split],inventory= capped_crossings(frame,level)
            coverage.extend(dict(split=split,level=level,**r) for r in inventory)
        train= parts['development']
        folds= [('development',train[train.asset!=a],held) for a,held in train.groupby('asset')]
        folds+= [(s,train,parts[s]) for s in ('test','external')]
        for split,tr,held in folds:
            for target in ('cross_target','rul_min'):
                y= tr[target].clip(upper=30)
                model= ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,max_features=.8,n_jobs=1,random_state=72)
                model.fit(tr[features],y,sample_weight=weights(tr))
                for method,estimate in [('ET',model.predict(held[features])),('constant',quantile(y,weights(tr),.5))]:
                    err= estimate-held[target].clip(upper=30)
                    rows.append(held[['asset']].assign(split=split,level=level,target=target,method=method,mae=abs(err),bias=err))
        # Show the selection effect if only trajectories with an observed crossing are scored.
        events= {}
        for split,frame in data.items():
            confirmed= frame.groupby('asset').rms_ratio.transform(lambda x:x.gt(level).rolling(3).sum().eq(3))
            at= frame[confirmed].groupby('asset').elapsed_min.min()
            part= parts[split].copy()
            part['time_to_crossing']= part.asset.map(at)-part.elapsed_min
            events[split]= part.dropna(subset='time_to_crossing')
        training= events['development']
        comparisons= [('development',training[training.asset.ne(a)],h) for a,h in training.groupby('asset')]
        comparisons+= [(s,training,events[s]) for s in ('test','external')]
        for split,tr,h in comparisons:
            reg= ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,max_features=.8,n_jobs=1,random_state=72)
            y= tr.time_to_crossing
            reg.fit(tr[features],np.log1p(y),sample_weight=weights(tr))
            for method,estimate in [('ET',np.expm1(reg.predict(h[features]))),('constant',quantile(y,weights(tr),.5))]:
                err= estimate-h.time_to_crossing
                uncapped.append(h[['asset']].assign(split=split,level=level,method=method,mae=abs(err),bias=err))
    pd.DataFrame(coverage).to_csv(OUT/'threshold_inventory.csv',index=False)
    pd.concat(rows).groupby(['split','level','target','method','asset'])[['mae','bias']].mean().groupby(
        ['split','level','target','method']).mean().to_csv(OUT/'threshold_scores.csv')
    keys= ['split','level','method']
    units= pd.concat(uncapped).groupby(keys+['asset']).agg(mae=('mae','mean'),bias=('bias','mean'),n=('mae','size'))
    units.groupby(keys).agg(mae=('mae','mean'),bias=('bias','mean'),assets=('n','size'),rows=('n','sum')).to_csv(OUT/'threshold_complete_cases.csv')


def few_shot(data):
    local= data['external'][data['external'].asset.str.endswith(('_1','_2'))]
    rows= []
    for asset,held in local.groupby('asset'):
        five= local[local.asset.ne(asset)]
        for source,train in [('XJTU',data['development']),('five_local',five),('pooled',pd.concat([five,data['development']]))]:
            for recipe in [BLEND,next(r for r in RECIPES if r.name=='training_median')]:
                result= score(recipe,fit(recipe,train),held,'retrospective')
                err= result.prediction-result.rul_min
                rows.append(dict(asset=asset,source=source,model=recipe.name,decisions=len(held[held.hard_age.ge(0)&held.rul_min.gt(0)]),
                                 mae=abs(err).mean(),late=err.clip(lower=0).mean()))
    pd.DataFrame(rows).to_csv(OUT/'few_shot.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True)
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest()==json.loads((RESULT/'freeze.json').read_text())['sha256']
    data= {s:load(s) for s in ('development','test','external')}
    dev= pd.read_csv(RESULT/'development_predictions.csv.gz').query("model=='trend_tree_average' and protocol=='asset' and gate=='hard'")
    final= pd.read_csv(RESULT/'final_predictions.csv.gz').query("model=='trend_tree_average'")
    calibration(data['development'],dev,final)
    units= diagnostics(data,pd.concat([dev,final]),data['development'])
    shift_scores(data,units).to_csv(OUT/'bearing_checks.csv',index=False)
    threshold_test(data)
    few_shot(data)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
