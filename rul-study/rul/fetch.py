"""Fetch the immutable snapshot-feature inputs for the bearing RUL prototype."""
import hashlib
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

import truststore

RAW = Path(__file__).resolve().parents[1] / 'data/raw/rul_datasets'
REV = '85b244f6e39668836a9bd1f601b5ff2cd1f439d9'
BASE = f'https://raw.githubusercontent.com/bhavjeetsinghh/bearing-early-warning-transfer/{REV}/data/'

if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for rig in ['xjtu', 'femto']:
        name = f'{rig}_features.csv'
        url = BASE + name
        with urlopen(url, context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), timeout=90) as response:
            data = response.read()
        if not data.startswith(b'dataset,group,bearing,snapshot,file,axis,'):
            raise ValueError(f'Unexpected input for {name}')
        digest = hashlib.sha256(data).hexdigest()
        manifest[name] = dict(url=url, sha256=digest, bytes=len(data))
        tmp = (RAW / name).with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(RAW / name)
    (RAW / 'manifest.json').write_text(json.dumps(manifest, indent=2))
