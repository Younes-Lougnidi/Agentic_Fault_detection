"""Build comparable frequency features and match each recording to its archived RMS."""
import argparse
import io
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from prepare import OUT, ROOT

REVISION= '274226336036cd8deb2c40b4ba323af2d11a7290'
URL= f'https://huggingface.co/datasets/DavidNguyen/XJTU-SY_Bearing_Datasets/resolve/{REVISION}/XJTU-SY_Bearing_Datasets.zip'
SIZE= 5447931446
TARGET= ROOT / 'data/spectrum'
NAMES= ['low', 'mid', 'high', 'upper', 'envelope_modulation', 'spectral_entropy', 'crest']


def byte_range(start, end):
    result= subprocess.run(['curl.exe', '-fsSL', '--retry', '3', '--max-time', '160',
                            '--range', f'{start}-{end-1}', f'{URL}?range={start}-{end}'],
                           capture_output=True, check=True).stdout
    if len(result) != end-start:
        raise ValueError('The mirror returned an incomplete byte range')
    return result


class ArchiveSlice(io.BytesIO):
    """Expose absolute ZIP offsets while retaining only a small slice in memory."""
    def __init__(self, offset, data):
        super().__init__(data)
        self.offset= offset

    def seek(self, pos, whence=0):
        return super().seek(pos-self.offset if whence == 0 else pos, whence) + self.offset

    def tell(self):
        return super().tell() + self.offset


def measure(raw, key, expected):
    if key[0].startswith('xjtu'):
        data= pd.read_csv(io.BytesIO(raw)).to_numpy()
        count= 32768
    else:
        sep= ';' if b';' in raw.splitlines()[0] else ','
        data= pd.read_csv(io.BytesIO(raw), sep=sep, header=None, usecols=[4, 5]).to_numpy()
        count= 2560
    if data.shape != (count, 2) or not np.allclose(np.sqrt((data**2).mean(0)), expected, rtol=1e-5, atol=1e-7):
        raise ValueError(f'Waveform does not match summary for {key}')
    # Both rigs sample at 25.6 kHz. Equal window lengths give the same frequency bins.
    windows= data[:count//2560*2560].reshape(-1, 2560, 2)
    centered= windows-windows.mean(axis=1, keepdims=True)
    ft= np.fft.rfft(centered * np.hanning(2560)[None, :, None], axis=1)
    energy= (abs(ft)**2).mean(0)
    share= energy / np.maximum(energy.sum(0), 1e-15)
    bands= [np.sqrt(energy[lo:hi].sum(0))/2560 for lo, hi in [(1, 50), (50, 200), (200, 600), (600, 1281)]]
    # Demodulate the upper-frequency carrier and measure 30–500 Hz envelope variation.
    carrier= np.fft.rfft(centered, axis=1)
    carrier[:, :200]= 0
    envelope= abs(hilbert(np.fft.irfft(carrier, axis=1), axis=1))
    mod= abs(np.fft.rfft(envelope, axis=1)[:, 3:51])**2
    features= bands + [np.sqrt(mod.sum(1).mean(0))/2560,
                       -(share*np.log(np.maximum(share, 1e-15))).sum(0),
                       np.abs(centered).max(axis=(0,1))/np.sqrt((centered**2).mean(axis=(0,1)))]
    row= dict(asset=key[0], snapshot=key[1])
    for name, values in zip(NAMES, features):
        row.update({f'{name}_{axis}': value for axis, value in zip('HV', values)})
    return row


def extract(split, local_zip):
    data= pd.read_csv(OUT / f'{split}.csv')
    needed= data.loc[(data.elapsed_min < 10) | data.minutes_since_alarm.notna()]
    targets= needed.set_index(['asset', 'snapshot'])[['rms_H', 'rms_V']].T.to_dict('list')
    femto= split == 'external'
    if femto:
        source= zipfile.ZipFile(local_zip)
    else:
        start= SIZE-2_000_000
        tail= byte_range(start, SIZE)
        source= zipfile.ZipFile(ArchiveSlice(start, tail))
    selected= []
    for info in source.infolist():
        match= re.search(r'/(Bearing\d_\d)/(?:acc_)?(\d+)\.csv$', info.filename)
        if not match or (femto and not any('/'+g+'/' in info.filename for g in ('Full_Test_Set','Learning_set'))):
            continue
        key= (('femto/' if femto else 'xjtu/') + match[1], int(match[2]))
        if key in targets:
            selected.append((info, key))
    if len(selected) != len(targets) or {k for _, k in selected} != set(targets):
        raise ValueError('Waveform inventory mismatch')
    selected.sort(key=lambda item: item[0].header_offset)
    if femto:
        rows= [measure(source.read(i), k, targets[k]) for i, k in selected]
    else:
        batches= []
        for info, key in selected:
            end= info.header_offset + info.compress_size + 512
            if not batches or end-batches[-1][0] > 16_000_000 or info.header_offset-batches[-1][1] > 1_500_000:
                batches.append([info.header_offset, end, []])
            batches[-1][1]= end
            batches[-1][2].append((info, key))

        def batch(items):
            start, end, members= items
            part= ArchiveSlice(start, byte_range(start, end))
            # ZipFile.open verifies the local filename, compression and CRC.
            handle= zipfile.ZipFile(ArchiveSlice(SIZE-len(tail), tail))
            handle.fp= part
            with handle:
                return [measure(handle.read(i), k, targets[k]) for i, k in members]

        with ThreadPoolExecutor(max_workers=5) as pool:
            rows= [r for group in pool.map(batch, batches) for r in group]
    source.close()
    TARGET.mkdir(exist_ok=True, parents=True)
    output= TARGET / f'{split}.csv'
    pd.DataFrame(rows).sort_values(['asset','snapshot']).to_csv(output.with_suffix('.tmp'), index=False)
    output.with_suffix('.tmp').replace(output)
    print(split, len(rows), flush=True)


if __name__ == '__main__':
    parser= argparse.ArgumentParser()
    parser.add_argument('split', choices=['development','test','external'])
    parser.add_argument('--femto-zip', type=Path)
    args= parser.parse_args()
    extract(args.split, args.femto_zip)
