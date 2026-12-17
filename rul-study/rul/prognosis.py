"""Causal features and model recipes for one-minute bearing histories."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from prepare import FEATURES, online
from waveforms import NAMES

STATS= FEATURES[:8]
DIAG= ['fault_score','bearing_fault_score','severity_index']
SPECTRUM= [f'{name}_{a}' for name in NAMES for a in 'HV']
CLOCK= ['hard_age','soft_age']
HISTORY= ['age_on_soft','rise_time','log_level','log_slow','log_rate','peak_level','impulse','imbalance']


def age_since(flag, elapsed):
    confirmed= flag.rolling(3, min_periods=3).sum().eq(3)
    return elapsed-elapsed.where(confirmed).cummin().ffill()


def trajectory(frame):
    g= frame.reset_index(drop=True).copy()
    numeric= g[STATS+['elapsed_min']].to_numpy(dtype=float)
    if (not len(g) or not np.isfinite(numeric).all() or g.elapsed_min.iloc[0] != 0
        or not np.all(np.diff(g.elapsed_min) == 1) or (g[['rms_H','rms_V']] <= 0).any().any()):
        raise ValueError('Expected one complete, finite, minute-spaced history from commissioning')
    g= online(g)
    g['hard_age']= g.minutes_since_alarm.fillna(-1)
    soft= age_since(g.rms_ratio.gt(1.3), g.elapsed_min)
    g['soft_age']= soft.fillna(-1)
    g['age_on_soft']= (g.elapsed_min-soft).fillna(0)
    g['rise_time']= (soft-g.minutes_since_alarm).fillna(0)
    log_level= np.log(g.rms_ratio.clip(lower=0.01))
    g['log_level']= log_level.ewm(span=5, adjust=False).mean()
    g['log_slow']= log_level.ewm(span=30, adjust=False).mean()
    g['log_rate']= g.log_level-g.log_slow
    g['peak_level']= log_level.cummax()
    g['impulse']= g[['kurtosis_pearson_H','kurtosis_pearson_V']].max(axis=1).rolling(5,min_periods=1).median()
    g['imbalance']= abs(np.log(g.rms_H/g.rms_V))
    # RPM is operating metadata available before a run. Fault location is known only afterwards.
    if 'condition' in g:
        rpm= {'xjtu_1':2100,'xjtu_2':2250,'xjtu_3':2400,'femto_1':1800,'femto_2':1650,'femto_3':1500}
        g['rpm']= g.condition.map(rpm)
    # A separate detector uses a longer reference, and can observe impulsive changes at low RMS.
    cols= ['rms_H','rms_V','peak2peak_H','peak2peak_V','kurtosis_pearson_H','kurtosis_pearson_V']
    signals= np.log(g[cols].clip(lower=1e-8))
    ref= signals.iloc[:20]
    scale= (ref-ref.median()).abs().median().mul(1.4826).clip(lower=.08)
    score= ((signals-ref.median())/scale).max(axis=1)
    score.iloc[:20]= np.nan
    g['multi_age']= age_since(score.ewm(span=5,adjust=False).mean().gt(4),g.elapsed_min).fillna(-1)
    if set(SPECTRUM) <= set(g):
        for col in SPECTRUM:
            g['rel_'+col]= np.log((g[col]+1e-9)/(g[col].iloc[:10].median()+1e-9))
    return g


@dataclass(frozen=True)
class Recipe:
    name: str
    method: str
    inputs: str= 'core'
    gate: str= 'hard'
    log: bool= True

    @property
    def columns(self):
        base= STATS+['rms_ratio','rms_mean_5','hard_age']
        if self.method == 'trend':
            return ['log_level','log_rate']
        if self.inputs == 'core':
            return base
        if self.inputs == 'soft':
            return base+['soft_age']
        if self.inputs == 'diagnostic':
            return base+DIAG
        if self.inputs == 'time':
            return ['hard_age','soft_age','elapsed_min']
        if self.inputs == 'compact':
            return CLOCK+HISTORY
        if self.inputs == 'with_rpm':
            return CLOCK+HISTORY+['rpm']
        full= base+['soft_age']+HISTORY
        if self.inputs == 'spectrum':
            return full+['rel_'+c for c in SPECTRUM]
        return full


RECIPES= [
    Recipe('alarm_countdown','countdown'), Recipe('training_median','median'),
    Recipe('original_forest','rf',log=False), Recipe('log_forest','rf'),
    Recipe('log_forest_soft_clock','rf','soft'), Recipe('extra_soft_clock','et','soft'),
    Recipe('early_training','et','soft','soft'), Recipe('pump_fault_severity','rf','diagnostic',log=False),
    Recipe('clock_only','et','time','soft'), Recipe('history_et','et','history','soft'),
    Recipe('history_forest','rf','history','soft'), Recipe('history_boost','boost','history','soft'),
    Recipe('degradation_ridge','ridge','compact','soft'), Recipe('compact_et','et','compact','soft'),
    Recipe('hard_history_et','et','history'), Recipe('spectral_et','et','spectrum'),
    Recipe('spectral_boost','boost','spectrum'), Recipe('multi_training','et','history','multi'),
    Recipe('rpm_et','et','with_rpm','soft'), Recipe('capped_training','cap','compact','soft'),
    Recipe('scaled_rul','scaled','compact','soft'), Recipe('trend_projection','trend','compact'),
    Recipe('zero_horizon','zero'),
    Recipe('trend_tree_average','blend','compact'),
]


def fit(recipe, data):
    if recipe.method == 'blend':
        return [fit(r,data) for r in RECIPES if r.name in ('trend_projection','compact_et')]
    part= data[(data[recipe.gate+'_age'] >= 0) & (data.rul_min > 0)]
    weights= 1 / part.groupby('asset').asset.transform('size').to_numpy()
    if recipe.method in ('ridge', 'boost'):
        weights/= weights.mean()
    y= part.rul_min.to_numpy()
    if recipe.method == 'zero':
        return 0.
    if recipe.method == 'trend':
        last= part.sort_values('elapsed_min').groupby('asset').tail(1)
        return (float(last.log_level.median()),float(part.groupby('asset').rul_min.max().median()))
    if recipe.method == 'countdown':
        return float(part.groupby('asset').rul_min.max().median())
    if recipe.method == 'median':
        order= np.argsort(y)
        return float(y[order][np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)])
    x= part[recipe.columns].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError(f'Missing {recipe.name} training input')
    scaler= None
    tree= dict(n_estimators=100,min_samples_leaf=8,max_features=.8,random_state=72,n_jobs=2)
    if recipe.method == 'rf':
        model= RandomForestRegressor(**tree)
    elif recipe.method in ('et','cap','scaled'):
        model= ExtraTreesRegressor(**tree)
    elif recipe.method == 'boost':
        model= HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=9,l2_regularization=5,
                                            early_stopping=False,random_state=72)
    else:
        scaler= StandardScaler().fit(x, sample_weight=weights)
        x= scaler.transform(x)
        model= Ridge(alpha=0.05*len(y))
    if recipe.method == 'cap':
        y= np.minimum(y,120)
    if recipe.method == 'scaled':
        y= y/np.sqrt(part.soft_age.clip(lower=0).to_numpy()+10)
    model.fit(x,np.log1p(y) if recipe.log else y,sample_weight=weights)
    return scaler, model, float(part.rul_min.max())


def forecast(recipe, fitted, part):
    if recipe.method == 'blend':
        members= [r for r in RECIPES if r.name in ('trend_projection','compact_et')]
        return np.mean([forecast(r,m,part) for r,m in zip(members,fitted)],axis=0)
    if recipe.method == 'countdown':
        return np.maximum(0, fitted-part.hard_age.to_numpy())
    if recipe.method in ('median','zero'):
        return np.full(len(part),fitted)
    if recipe.method == 'trend':
        terminal, prior= fitted
        # The two EWMAs have lag differences of 12.5 min. Shrink toward the training lifetime.
        rate= np.maximum(part.log_rate.to_numpy()/12.5,0)
        distance= np.maximum(terminal-part.log_level.to_numpy(),0)
        return (distance+1)/(rate+1/prior)
    x= part[recipe.columns].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError('Missing forecast inputs')
    scaler, model, maximum= fitted
    raw= model.predict(x if scaler is None else scaler.transform(x))
    if recipe.method == 'ridge':
        raw= np.minimum(raw,np.log1p(maximum))
    prediction= np.maximum(0,np.expm1(raw) if recipe.log else raw)
    if recipe.method == 'scaled':
        prediction*= np.sqrt(part.soft_age.clip(lower=0).to_numpy()+10)
    return prediction
