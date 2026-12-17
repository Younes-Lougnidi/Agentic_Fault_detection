"""Replay one-minute FEMTO decision points from commissioning through the end of each run."""
import argparse
import io
import re
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from check_review import OUT, load


def features(raw, expected):
    sep= ';' if b';' in raw.splitlines()[0] else ','
    x= pd.read_csv(io.BytesIO(raw),sep=sep,header=None,usecols=[4,5]).to_numpy()
    if x.shape!=(2560,2) or not np.allclose(np.sqrt((x**2).mean(0)),expected,rtol=1e-5,atol=1e-7):
        raise ValueError('Waveform and archived channel summary disagree')
    x= x-x.mean(0)
    f= np.fft.rfft(x*np.hanning(2560)[:,None],axis=0)
    power= abs(f)**2
    values= {}
    for name,lo,hi in [('low',1,50),('mid',50,150),('upper',200,600),('high',600,1281)]:
        values[name]= np.sqrt(power[lo:hi].sum(0))
    carrier= np.fft.rfft(x,axis=0)
    carrier[:200]= 0
    envelope= abs(hilbert(np.fft.irfft(carrier,axis=0),axis=0))
    modulation= abs(np.fft.rfft(envelope,axis=0))**2
    for lo,hi in [(3,10),(10,25),(25,51)]:
        values[f'env{lo}']= np.sqrt(modulation[lo:hi].sum(0))
    # Compare how bursty each frequency bin is across overlapping 10 ms frames.
    frames= np.stack([x[i:i+256] for i in range(0,len(x)-255,128)])
    p= abs(np.fft.rfft(frames*np.hanning(256)[None,:,None],axis=1))**2
    moments= (p**2).mean(0)/np.maximum(p.mean(0)**2,1e-15)
    values['spectral_fourth_moment']= np.quantile(moments[20:],.95,axis=0)
    return {name+'_'+a:v for name,pair in values.items() for a,v in zip('HV',pair)}


def archive_read(stream, size):
    data= bytearray()
    deadline= time.monotonic()+90
    while len(data)<size:
        chunk= stream.read(size-len(data))
        if chunk:
            data.extend(chunk)
        elif time.monotonic()>deadline:
            raise EOFError('Incomplete waveform archive')
        else:
            time.sleep(1)
    return bytes(data)


def replay(path):
    OUT.mkdir(exist_ok=True)
    frame= load('external')
    needed= frame.set_index(['asset','snapshot'])[['rms_H','rms_V']].T.to_dict('list')
    records= []
    # The pinned GitHub ZIP has sizes and CRCs in the local headers. Stop after the full runs.
    with path.open('rb') as stream:
        while needed:
            header= struct.unpack('<4s5H3I2H',archive_read(stream,30))
            if header[0]!=b'PK\x03\x04' or header[2]&8:
                raise ValueError('Unexpected local header in the pinned archive')
            name= archive_read(stream,header[-2]).decode()
            stream.seek(header[-1],1)
            m= re.search(r'/(?:Full_Test_Set|Learning_set)/(Bearing\d_\d)/acc_(\d+)\.csv$',name)
            key= ('femto/'+m[1],int(m[2])) if m else None
            if key not in needed:
                stream.seek(header[7],1)
                continue
            payload= archive_read(stream,header[7])
            raw= zlib.decompress(payload,-15) if header[3]==8 else payload
            if len(raw)!=header[8] or zlib.crc32(raw)!=header[6]:
                raise ValueError(f'Invalid member checksum for {name}')
            records.append(dict(asset=key[0],snapshot=key[1],**features(raw,needed.pop(key))))
    table= pd.DataFrame(records)
    if len(table)!=len(frame):
        raise ValueError('Incomplete external waveform inventory')
    signal_cols= table.columns.difference(['asset','snapshot'])
    frame= frame[['asset','snapshot','elapsed_min','rul_min','hard_age','multi_age']].merge(
        table,on=['asset','snapshot'],validate='1:1')
    output= []
    for asset,g in frame.sort_values('elapsed_min').groupby('asset'):
        for rule,cols in [('spectral',signal_cols),('below_1.5kHz',[c for c in signal_cols if c.startswith(('low_','mid_'))])]:
            logged= np.log(g[cols].clip(lower=1e-12))
            ref= logged.iloc[:20]
            scale= (ref-ref.median()).abs().median().mul(1.4826).clip(lower=.08)
            score= ((logged-ref.median())/scale).max(axis=1)
            score.iloc[:20]= np.nan
            alert= score.ewm(span=5,adjust=False).mean().gt(4).rolling(3).sum().eq(3)
            time= g.elapsed_min[alert & g.rul_min.gt(0)].min()
            output.append(dict(asset=asset,rule=rule,onset=time,lead=g.rul_min.max()-time,
                               first35=bool(time<.35*g.elapsed_min.max())))
        for rule in ['hard','multi']:
            hits= g[g[rule+'_age'].ge(0)&g.rul_min.gt(0)]
            time= hits.elapsed_min.min()
            output.append(dict(asset=asset,rule=rule,onset=time,lead=g.rul_min.max()-time,
                               first35=bool(time<.35*g.elapsed_min.max())))
    pd.DataFrame(output).to_csv(OUT/'waveform_watch.csv',index=False)


if __name__ == '__main__':
    parser= argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    replay(parser.parse_args().archive)
