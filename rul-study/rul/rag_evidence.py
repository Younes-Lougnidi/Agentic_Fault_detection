"""Publish sensor evidence and retrieve the current component-specific context for a RAG tool."""
import argparse
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

RESULT= Path(__file__).resolve().parents[1] / 'results'
ID= re.compile(r'[A-Za-z0-9][A-Za-z0-9_./:-]{0,159}\Z')
KEY= ('site_id','asset_id','component_id')


def token(value):
    if not isinstance(value,str) or not ID.fullmatch(value):
        raise ValueError('Expected a catalog or evidence identifier')
    return value


def instant(value):
    date= datetime.fromisoformat(value.replace('Z','+00:00'))
    if date.utcoffset() is None:
        raise ValueError('Timestamp needs a UTC offset')
    return date.astimezone(timezone.utc)


def vibration_watch(trend, observed_at):
    """Replay the component's historian advisory using comparable velocity RMS readings."""
    source= token(trend['rule_source_id'])
    threshold= trend['advisory_mm_s']
    required= trend['consecutive_readings']
    def usable(value):
        return type(value) in (float,int) and math.isfinite(value) and value >= 0
    if not usable(threshold) or threshold == 0 or type(required) is not int or required < 1:
        raise ValueError('Invalid advisory rule')
    rows= trend['readings']
    if not rows:
        raise ValueError('Expected historian readings')
    previous= None
    streak= 0
    since= None
    for row in rows:
        timestamp= instant(row['at'])
        value= row['velocity_rms_mm_s']
        if not usable(value) or (previous is not None and timestamp <= previous):
            raise ValueError('Expected finite velocity RMS and increasing observation times')
        previous= timestamp
        streak= streak+1 if value > threshold else 0
        if streak == required:
            since= timestamp.isoformat()
        if not streak:
            since= None
    if previous != instant(observed_at):
        raise ValueError('Historian cutoff differs from the observation timestamp')
    return dict(kind='site_velocity_advisory',rule_source_id=source,channel_id=token(trend['channel_id']),
                advisory_mm_s=threshold,consecutive_readings=required,active=streak>=required,
                confirmed_at=since,first_at=instant(rows[0]['at']).isoformat(),
                first_velocity_rms_mm_s=rows[0]['velocity_rms_mm_s'],latest_velocity_rms_mm_s=value,
                readings=len(rows))


def observation(meta, history=None):
    event= {k:token(meta[k]) for k in (*KEY, 'component_type','domain','sensor_evidence_id')}
    event['observed_at']= instant(meta['observed_at']).isoformat()
    fault= meta.get('fault_status','unknown')
    if fault not in {'unknown','suspected','confirmed'}:
        raise ValueError('Unknown diagnostic status')
    event['diagnosis']= {'status':fault}
    if fault != 'unknown':
        event['diagnosis'].update(family=token(meta['fault_family']), evidence_id=token(meta['diagnostic_evidence_id']))
    event.update(schema_version='1.0',forecast=None, replacement_date=None,quality=meta.get('quality','unknown'),
                 permitted_use='diagnostic review and laboratory benchmarking')
    if event['quality'] not in {'verified','unknown','invalid'}:
        raise ValueError('Unsupported measurement quality')
    event['request_evidence']= ['sensor mounting and quality','speed and load at measurement',
                                'applicable OEM revision','component history and verified maintenance cases']
    if fault == 'unknown':
        event['request_evidence'].append('waveform, spectrum and independent diagnostic review')
    if meta.get('quality') != 'verified':
        event['status']= 'measurement_quality_unverified'
    elif event['component_type'] != 'rolling_bearing' or event['domain'] not in ('xjtu','femto'):
        event['status']= 'outside_lab_validation'
        if 'vibration_trend' in meta:
            event['monitoring']= vibration_watch(meta['vibration_trend'],event['observed_at'])
    elif history is None or len(history) == 0:
        event['status']= 'missing_history'
    else:
        import joblib
        import numpy as np
        from prognosis import STATS, Recipe, forecast, trajectory
        manifest= json.loads((RESULT/'freeze.json').read_text())
        model_path= RESULT/'bearing_model.joblib'
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest['sha256']:
            raise ValueError('Local model differs from frozen manifest')
        bundle= joblib.load(model_path)
        recipe= Recipe(**bundle['recipe'])
        if ('asset' not in history or not history.asset.eq(event['asset_id']).all()
            or not event['asset_id'].startswith(event['domain']+'/') or not set(STATS+['elapsed_min']) <= set(history)):
            raise ValueError('Sensor history must match the requested rig and asset')
        processed= trajectory(history)
        last= processed.tail(1)
        event['monitoring']= dict(minutes_observed=int(last.elapsed_min.iloc[0]),
                                 confirmed_rms_alarm=bool(last.hard_age.iloc[0]>=0),
                                 exploratory_multifeature_watch=bool(last.multi_age.iloc[0]>=0))
        if last.hard_age.iloc[0] < 0:
            event['status']= 'awaiting_confirmed_alarm'
        else:
            value= round(float(forecast(recipe,bundle['model'],last)[0]),6)
            if not np.isfinite(value):
                raise ValueError('Non-finite model output')
            width= bundle['radius_min']
            quality= json.loads((RESULT/'model_evidence.json').read_text())
            if quality['sha256'] != manifest['sha256']:
                raise ValueError('Validation evidence and artifact differ')
            rig= quality['internal_XJTU' if event['domain'] == 'xjtu' else 'external_FEMTO']
            event.update(status='laboratory_forecast',
                         forecast=dict(minutes=value, target='minutes to final recorded rig snapshot',
                                       empirical_band_min=[max(0,value-width),value+width],
                                       band_method='development cross-validation residuals, nominal 80%',
                                       evaluation=rig, model=recipe.name,model_sha256=manifest['sha256'],
                                       elapsed_min=float(last.elapsed_min.iloc[0]),
                                       minutes_since_alarm=float(last.hard_age.iloc[0]),
                                       rms_ratio=float(last.rms_ratio.iloc[0])))
    event['evidence_id']= hashlib.sha256(json.dumps(event,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return event


def publish(database, event):
    payload= json.dumps(event,allow_nan=False,sort_keys=True)
    with closing(sqlite3.connect(database,timeout=15)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS evidence (site TEXT, asset TEXT, component TEXT, observed TEXT, payload TEXT, PRIMARY KEY(site,asset,component,observed))')
        key= (*[event[k] for k in KEY],event['observed_at'])
        db.execute('INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?)',(*key,payload))
        existing= db.execute('SELECT payload FROM evidence WHERE site=? AND asset=? AND component=? AND observed=?',key).fetchone()[0]
        if existing != payload:
            raise ValueError('Conflicting evidence for the same component and observation time')


def retrieve(database, site_id, asset_id, component_id, as_of, freshness_minutes, *, lab_comparison=False):
    # The application supplies site, as-of time and freshness policy from trusted request context.
    ids= tuple(map(token,(site_id,asset_id,component_id)))
    now= instant(as_of)
    if type(freshness_minutes) is not int or freshness_minutes < 0:
        raise ValueError('Freshness must be a nonnegative integer in minutes')
    query= dict(zip(KEY,ids))
    query.update(as_of=now.isoformat(), forecast=None,replacement_date=None,
                 retrieval_filters=dict(site_id=site_id,asset_id=asset_id,component_id=component_id,
                                        approved_for_ingestion=True),
                 planning_basis='applicable approved maintenance decision and CMMS schedule')
    uri= Path(database).resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        hit= db.execute('SELECT payload FROM evidence WHERE site=? AND asset=? AND component=? AND observed<=? ORDER BY observed DESC LIMIT 1',(*ids,now.isoformat())).fetchone()
    if not hit:
        return dict(query,status='no_evidence',next_action='obtain a dated condition measurement')
    event= json.loads(hit[0])
    if now-instant(event['observed_at']) > timedelta(minutes=freshness_minutes):
        return dict(query,status='stale',last_observed_at=event['observed_at'],
                    next_action='request a current measurement before interpreting condition')
    query.update(event)
    if (lab_comparison and event['status']=='laboratory_forecast' and event.get('quality')=='verified'
            and event.get('domain') in ('xjtu','femto') and event.get('component_type')=='rolling_bearing'):
        card= json.loads((RESULT/'shadow_calibration.json').read_text())
        forecast= event['forecast']
        if forecast['model_sha256']==card['model_sha256']:
            split= 'test' if event['domain']=='xjtu' else 'external'
            query['lab_comparison']= dict(minutes=round(forecast['minutes']*card['factor'],6),
                target=card['target'],usage=card['usage'],method=card['method'],factor=card['factor'],
                scoring=card['scoring'],model_sha256=card['model_sha256'],
                evaluation=card['comparison'][split],interval=None)
    if event['status'] == 'measurement_quality_unverified':
        query['next_action']= 'verify acquisition quality and obtain a current measurement'
    elif event['diagnosis']['status'] == 'confirmed':
        query['next_action']= 'retrieve the cited diagnostic evidence and applicable procedure'
    else:
        query['next_action']= 'retrieve matching measurement evidence and investigate the unresolved cause'
    return query


def plan_window(context, approved_job):
    """An optional planner-side calculation using an approved, independently dated CMMS job."""
    if any(context[k] != approved_job.get(k) for k in KEY) or approved_job.get('status') != 'approved':
        raise ValueError('Expected an approved work order for this exact component')
    ref= token(approved_job['work_order_id'])
    deadline= instant(approved_job['finish_by'])
    as_of= instant(context['as_of'])
    lead, duration= (approved_job[k] for k in ('preparation_minutes','work_minutes'))
    if type(lead) is not int or type(duration) is not int or lead < 0 or duration <= 0:
        raise ValueError('Invalid work order durations')
    ready= as_of+timedelta(minutes=lead)
    if 'approved_at' in approved_job and instant(approved_job['approved_at'])>as_of:
        return dict(status='no_approved_job_as_of_query')
    options= []
    checked= []
    for window in approved_job['approved_windows']:
        opens,closes= instant(window['start']),instant(window['end'])
        if closes <= opens:
            raise ValueError('Invalid outage window')
        start= max(ready,opens)
        finish= start+timedelta(minutes=duration)
        cost= window.get('estimated_outage_cost_mad')
        item= dict(window_start=opens.isoformat(),window_end=closes.isoformat())
        if cost is not None:
            if type(cost) is not int or cost < 0:
                raise ValueError('Expected estimated outage cost in whole MAD')
            item.update(estimated_outage_cost_mad=cost,cost_source_id=token(window['cost_source_id']))
        if finish>closes:
            item['status']= 'insufficient_available_time'
        elif finish>deadline:
            item['status']= 'past_completion_deadline'
        else:
            item.update(status='feasible',start=start.isoformat(),finish=finish.isoformat())
            options.append(item)
        checked.append(item)
    if not options:
        return dict(status='planner_review_no_feasible_window',work_order_id=ref,finish_by=deadline.isoformat(),windows=checked)
    priced= all('estimated_outage_cost_mad' in item for item in options)
    best= min(options,key=lambda item:(item['estimated_outage_cost_mad'] if priced else 0,instant(item['start'])))
    return dict(status='candidate_window_for_planner',start=best['start'],finish=best['finish'],
                ranking='lowest_estimated_cost_then_earliest' if priced else 'earliest_feasible',
                windows=checked,preparation_minutes=lead,work_minutes=duration,work_order_id=ref,
                finish_by=deadline.isoformat(),basis='approved work order and available outage windows')


def bind_tool(database, site_id, authorize_component, clock, freshness_minutes, approved_job_lookup=None, *, lab_comparison=False):
    """Bind application-owned access checks, clock and optional CMMS reader to one request."""
    def get_component_prognosis(asset_id, component_id):
        asset_id,component_id= token(asset_id),token(component_id)
        if not authorize_component(site_id,asset_id,component_id):
            raise PermissionError('Component is outside the authorized scope')
        try:
            context= retrieve(database,site_id,asset_id,component_id,clock().isoformat(),freshness_minutes,
                              lab_comparison=lab_comparison)
        except sqlite3.OperationalError:
            return dict(status='evidence_store_unavailable',forecast=None,replacement_date=None,
                        next_action='restore access to the evidence store and retry')
        if approved_job_lookup:
            job= approved_job_lookup(site_id,asset_id,component_id)
            if job:
                context['work_order_planning']= plan_window(context,job)
        return context
    return get_component_prognosis


if __name__ == '__main__':
    parser= argparse.ArgumentParser()
    parser.add_argument('database',type=Path)
    sub= parser.add_subparsers(dest='operation',required=True)
    pub= sub.add_parser('publish')
    pub.add_argument('metadata',type=Path)
    pub.add_argument('--history',type=Path)
    get= sub.add_parser('get')
    for k in (*KEY,'as_of'):
        get.add_argument(k)
    get.add_argument('--freshness-minutes',type=int,required=True)
    get.add_argument('--approved-job',type=Path)
    get.add_argument('--lab-comparison',action='store_true',help='Include the retrospective conservative lab estimate')
    args= parser.parse_args()
    if args.operation == 'publish':
        history= None
        if args.history:
            import pandas as pd
            history= pd.read_csv(args.history)
        result= observation(json.loads(args.metadata.read_text()),history)
        publish(args.database,result)
    else:
        result= retrieve(args.database,*(getattr(args,k) for k in KEY),args.as_of,args.freshness_minutes,
                         lab_comparison=args.lab_comparison)
        if args.approved_job:
            result['work_order_planning']= plan_window(result,json.loads(args.approved_job.read_text()))
    print(json.dumps(result,indent=2,allow_nan=False))
