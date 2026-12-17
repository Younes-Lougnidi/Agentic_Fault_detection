import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import RESULT
from prepare import OUT, prepare
from prognosis import STATS, trajectory
from rag_evidence import bind_tool, instant, observation, plan_window, publish, retrieve


class ForecastHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = pd.read_csv(OUT / 'test.csv')
        cls.asset = 'xjtu/Bearing1_5'
        cls.series = data.loc[data.asset.eq(cls.asset), ['asset','elapsed_min']+STATS].reset_index(drop=True)
        cls.elapsed = 40
        cls.history = cls.series.iloc[:cls.elapsed+1]
        cls.meta = dict(site_id='LAB', asset_id=cls.asset, component_id='bearing', quality='verified',
                        domain='xjtu', component_type='rolling_bearing', sensor_evidence_id='acq-40',
                        observed_at='2026-12-17T12:40:00Z')
        cls.event = observation(cls.meta, cls.history)

    def test_runtime_matches_frozen_heldout_prediction(self):
        predictions = pd.read_csv(RESULT / 'final_predictions.csv.gz')
        expected = predictions[(predictions.asset == self.asset) & (predictions.elapsed_min == self.elapsed)
                               & (predictions.model == 'trend_tree_average')].iloc[0]
        self.assertAlmostEqual(self.event['forecast']['minutes'], expected.prediction,places=5)
        self.assertAlmostEqual(self.event['forecast']['empirical_band_min'][0], expected.low,places=5)
        self.assertIsNone(self.event['replacement_date'])

    def test_lab_comparison_is_read_only_and_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/'test.db'
            publish(db,self.event)
            args = (db,'LAB',self.asset,'bearing')
            default = retrieve(*args,self.meta['observed_at'],5)
            result = retrieve(*args,self.meta['observed_at'],5,lab_comparison=True)
            side = result.pop('lab_comparison')
            self.assertEqual(result,default)
            self.assertAlmostEqual(side['minutes'],default['forecast']['minutes']*side['factor'],places=5)
            self.assertEqual(side['model_sha256'],default['forecast']['model_sha256'])
            self.assertIsNone(side['interval'])
            stale = retrieve(*args,'2026-12-17T12:46:00Z',5,lab_comparison=True)
            self.assertNotIn('lab_comparison',stale)
            plant = observation(self.meta | {'domain':'plant','asset_id':'MP-204'})
            publish(db,plant)
            current = retrieve(db,'LAB','MP-204','bearing',self.meta['observed_at'],5,lab_comparison=True)
            self.assertNotIn('lab_comparison',current)
            self.assertIsNone(current['forecast'])

    def test_prefix_invariance(self):
        cols = json.loads((RESULT/'freeze.json').read_text())['columns']+['multi_age']
        full = trajectory(self.series)
        for n in (1,8,10,11,20,30,41,50):
            prefix = trajectory(self.series.iloc[:n])
            # The forecast can use the baseline only once the commissioning period finishes.
            np.testing.assert_allclose(prefix[cols].iloc[-1],full[cols].iloc[n-1],equal_nan=True)

    def test_archived_labels_and_alarm(self):
        for rig in ('xjtu','femto'):
            rebuilt = prepare(rig)
            for split,g in rebuilt.groupby('split'):
                saved = pd.read_csv(OUT / f'{split}.csv')
                self.assertEqual(g.asset.tolist(), saved.asset.tolist())
                np.testing.assert_allclose(g[['elapsed_min','rul_min','minutes_since_alarm']], saved[['elapsed_min','rul_min','minutes_since_alarm']],equal_nan=True)

    def test_quality_scope_and_warmup(self):
        for change,history,status in [
            ({'quality':'invalid'},self.history,'measurement_quality_unverified'),
            ({'component_type':'gear'},self.history,'outside_lab_validation'),
            ({'component_type':'motor'},self.history,'outside_lab_validation'),
            ({'domain':'plant'},self.history,'outside_lab_validation'),
            ({},self.history.iloc[:10],'awaiting_confirmed_alarm'),
            ({},None,'missing_history')]:
            event = observation(self.meta | change, history)
            self.assertEqual(event['status'],status)
            self.assertIsNone(event['forecast'])

    def test_bad_input_and_diagnosis(self):
        for frame in [self.history.iloc[1:],self.history.drop(5),self.history.assign(rms_H=np.nan),
                      self.history.assign(asset='different')]:
            with self.assertRaises(ValueError):
                observation(self.meta,frame)
        with self.assertRaises((KeyError,ValueError)):
            observation(self.meta | {'fault_status':'confirmed'},self.history)
        confirmed = observation(self.meta | {'fault_status':'confirmed','fault_family':'outer_race',
                                'diagnostic_evidence_id':'inspection-47'},self.history)
        self.assertEqual(confirmed['diagnosis']['evidence_id'],'inspection-47')
        self.assertEqual(self.event['forecast'],confirmed['forecast'])

    def test_temporal_lookup_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/'observations.db'
            publish(db,self.event)
            publish(db,observation(self.meta,self.history))
            newer = observation(self.meta | {'observed_at':'2026-12-17T12:42:00Z','quality':'invalid'})
            publish(db,newer)
            def lookup(minute,site='LAB',asset=self.asset,component='bearing'):
                return retrieve(db,site,asset,component,f'2026-12-17T12:{minute:02d}:00Z',1)
            self.assertEqual(lookup(40)['evidence_id'],self.event['evidence_id'])
            self.assertEqual(lookup(39)['status'],'no_evidence')
            self.assertEqual(lookup(42)['status'],'measurement_quality_unverified')
            self.assertEqual(lookup(45)['status'],'stale')
            for result in [lookup(40,site='other'),lookup(40,component='gear'),lookup(40,asset='other')]:
                self.assertEqual(result['status'],'no_evidence')
            with self.assertRaises(ValueError):
                publish(db,observation(self.meta | {'quality':'invalid'}))

    def test_planning_uses_independent_deadline(self):
        context = self.meta | {'as_of':'2026-12-17T12:40:00Z'}
        job = dict(context,status='approved',work_order_id='WO-42',preparation_minutes=20,work_minutes=30,
                   finish_by='2026-12-17T15:00:00Z',approved_windows=[dict(start='2026-12-17T12:55:00Z',end='2026-12-17T14:00:00Z')])
        plan = plan_window(context,job)
        self.assertEqual(plan['start'],'2026-12-17T13:00:00+00:00')
        self.assertEqual(plan_window(context,job | {'work_minutes':100})['status'],'planner_review_no_feasible_window')
        for changed in ({'component_id':'gear'},{'status':'draft'}):
            with self.assertRaises(ValueError):
                plan_window(context,job | changed)

    def test_host_bound_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/'evidence.db'
            def allowed(site,asset,component):
                return (site,asset,component) == ('LAB',self.asset,'bearing')
            lookup = bind_tool(db,'LAB',allowed,lambda: instant(self.meta['observed_at']),5)
            self.assertEqual(lookup(self.asset,'bearing')['status'],'evidence_store_unavailable')
            with self.assertRaises(PermissionError):
                lookup(self.asset,'other')
            publish(db,self.event)
            self.assertEqual(lookup(self.asset,'bearing')['evidence_id'],self.event['evidence_id'])


if __name__ == '__main__':
    unittest.main()
