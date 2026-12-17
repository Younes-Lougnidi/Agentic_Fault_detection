"""Run two local RAG lookups and a synthetic maintenance-planning example."""
import json
import tempfile
from pathlib import Path

import pandas as pd

from prepare import OUT
from prognosis import STATS
from rag_evidence import observation, plan_window, publish, retrieve


def demo():
    lab= dict(site_id='LAB',asset_id='xjtu/Bearing1_5',component_id='bearing',component_type='rolling_bearing',
              domain='xjtu',quality='verified',sensor_evidence_id='replay-snapshot-41',
              observed_at='2026-12-17T12:40:00Z',fault_status='unknown')
    table= pd.read_csv(OUT/'test.csv')
    history= table.loc[table.asset.eq(lab['asset_id']) & table.elapsed_min.le(40), ['asset','elapsed_min']+STATS]
    plant= dict(lab,site_id='EXAMPLE',asset_id='DEMO-DRIVE',component_id='gear',component_type='gear',
                domain='plant',sensor_evidence_id='synthetic-inspection-12',fault_status='confirmed',
                fault_family='gear_damage',diagnostic_evidence_id='synthetic-workshop-record-12')
    output= {}
    with tempfile.TemporaryDirectory() as directory:
        db= Path(directory)/'example.db'
        for label,meta,samples in [('bearing_replay',lab,history),('synthetic_gear',plant,None)]:
            publish(db,observation(meta,samples))
            output[label]= retrieve(db,meta['site_id'],meta['asset_id'],meta['component_id'],'2026-12-17T12:41:00Z',5)
        job= dict(site_id=plant['site_id'],asset_id=plant['asset_id'],component_id=plant['component_id'],
                 status='approved',work_order_id='synthetic-job-8',preparation_minutes=60,work_minutes=90,
                 finish_by='2026-12-18T18:00:00Z',
                 approved_windows=[dict(start='2026-12-18T14:00:00Z',end='2026-12-18T16:00:00Z')])
        output['synthetic_gear']['work_order_planning']= plan_window(output['synthetic_gear'],job)
    return output


if __name__ == '__main__':
    print(json.dumps(demo(),indent=2,allow_nan=False))
