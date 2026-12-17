"""Prepare comparable one-minute decision points from two vibration rigs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/rul_datasets'
OUT = ROOT / 'data/processed/bearing_rul'
STATS = ['rms', 'kurtosis_pearson', 'skewness', 'peak2peak']
COUNTS = {'xjtu': [[123,161,158,122,52],[491,161,533,42,339],[2538,2496,371,1515,114]],
          'femto': [[2803,871,2375,1428,2463,2448,2259],[911,797,1955,751,2311,701,230],[515,1637,434]]}
FEATURES = [f'{stat}_{axis}' for stat in STATS for axis in 'HV'] + ['rms_ratio','rms_mean_5','minutes_since_alarm']


def online(frame):
    """Inputs are one run in one-minute order. Warm up for ten readings."""
    result = frame.copy()
    ratio = pd.DataFrame(index=frame.index)
    for axis in 'HV':
        signal = frame[f'rms_{axis}']
        ref = signal.iloc[:10].median() if len(signal) >= 10 else np.nan
        if ref <= 0:
            raise ValueError('Unusable RMS reference')
        ratio[axis] = signal / ref
    ratio.iloc[:10] = np.nan
    result['rms_ratio'] = ratio.max(axis=1)
    result['rms_mean_5'] = result.rms_ratio.rolling(5,min_periods=1).mean()
    alarm = result.rms_ratio.gt(2).rolling(3).sum().eq(3)
    result['minutes_since_alarm'] = np.nan
    if alarm.any():
        onset = result.loc[alarm,'elapsed_min'].iloc[0]
        result['minutes_since_alarm'] = (result.elapsed_min-onset).where(result.elapsed_min >= onset)
    return result


def prepare(rig):
    path = RAW / f'{rig}_features.csv'
    expected = json.loads((RAW / 'manifest.json').read_text())[path.name]['sha256']
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Input hash mismatch for {rig}')
    data = pd.read_csv(path)
    step = 1 if rig == 'xjtu' else 6  # snapshots per minute
    samples = 32768 if rig == 'xjtu' else 2560
    counts = {f'Bearing{i}_{j}': n for i,row in enumerate(COUNTS[rig],1) for j,n in enumerate(row,1)}
    if set(data.bearing) != set(counts) or set(data.dataset) != {rig} or not data.n_rows.eq(samples).all():
        raise ValueError(f'Unexpected inventory for {rig}')
    if not np.isfinite(data[STATS]).all().all() or not data.rms.gt(0).all():
        raise ValueError('Invalid vibration features')
    rows = []
    for bearing, group in data.groupby('bearing'):
        n = counts[bearing]
        wide = group.pivot(index='snapshot', columns='axis', values=STATS)
        if set(group.axis) != {'H','V'} or wide.isna().any().any() or not np.array_equal(wide.index, np.arange(1,n+1)):
            raise ValueError(f'Incomplete trajectory {rig}/{bearing}')
        if rig == 'femto' and not set(group.group) <= {'Learning_set','Full_Test_Set'}:
            raise ValueError('Truncated FEMTO run')
        wide.columns = ['_'.join(col) for col in wide.columns]
        wide = wide.iloc[::step].copy()
        wide['elapsed_min'] = (wide.index-1)/step
        wide = online(wide)
        wide['rul_min'] = (n-wide.index)/step
        wide['asset'] = f'{rig}/{bearing}'
        wide['condition'] = rig+'_'+bearing[7]
        wide['split'] = 'external' if rig == 'femto' else ('test' if bearing.endswith('_5') else 'development')
        rows.append(wide.reset_index())
    return pd.concat(rows,ignore_index=True)

if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    data = pd.concat([prepare('xjtu'),prepare('femto')],ignore_index=True)
    for split,table in data.groupby('split'):
        table.to_csv(OUT / f'{split}.csv',index=False)
    inventory = data.groupby(['split','asset','condition']).agg(decisions=('asset','size'),post_alarm=('minutes_since_alarm','count'),endpoint_min=('rul_min','max'))
    inventory.to_csv(OUT / 'inventory.csv')
    print(inventory.groupby('split').sum().to_string())

