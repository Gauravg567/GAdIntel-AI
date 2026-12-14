"""Offline regression of actual planner; never imports the API client or writes scored output."""
from __future__ import annotations
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from gadintel.data import DataStore, load_data, parse_date, to_float, load_scored_requests
from gadintel.metrics import compute_secondary_evidence, compute_outcome_evidence
from gadintel.planner import build_plan
from gadintel.text import parse_patterns, parse_test_cost


def normalized(items):
    return sorted((a['ad_variant_id'], a['scope']['scope_id'], round(float(a['allocation_usd']), 2)) for a in items)


def test_edges():
    d = DataStore()
    date = parse_date('2026-01-10')
    d.delivery_by_id['d'] = {'delivery_date':'2026-01-01', 'spend_usd':100}
    d.secondaries_by_delivery['d'] = [{'report_id':'r','metric':'rate','numerator':3001,'denominator':20000,'window_days':7,'reported_on':'2026-01-08','settles_on':None}]
    req = {'secondary_metric':'rate','secondary_operator':'<=','secondary_limit_pct':15}
    assert compute_secondary_evidence(req,d,['d'],date)['meets_limit'] is False
    d.secondaries_by_delivery['d'][0]['numerator'] = 3000
    assert compute_secondary_evidence(req,d,['d'],date)['meets_limit'] is True
    d.secondaries_by_delivery['d'][0]['window_days'] = 14
    assert compute_secondary_evidence(req,d,['d'],date)['status'] == 'partial_window'
    d.outcomes_by_delivery['d'] = [{'report_id':'o','event':'target','count':7,'reported_on':'2026-01-08','settles_on':None}, {'report_id':'other','event':'other','count':999,'reported_on':'2026-01-08','settles_on':None}, {'report_id':'future','event':'target','count':999,'reported_on':'2026-01-11','settles_on':None}]
    assert compute_outcome_evidence({'success_event':'target'},d,['d'],date)['qualifying_outcomes']==7
    d.outcomes_by_delivery['d'].append({'report_id':'pending','event':'target','count':None,'reported_on':'2026-01-09','settles_on':'2026-01-15'})
    assert compute_outcome_evidence({'success_event':'target'},d,['d'],date)['status']=='pending'
    assert parse_test_cost('$25-per-arm minimum')['estimated_cost_usd']==50
    print('Synthetic boundary/cutoff/settlement/test-price checks: PASS')


def main():
    test_edges()
    d=load_data()
    assert len(d.briefs_by_campaign)==30, f'Expected 30 briefs, got {len(d.briefs_by_campaign)}'
    print('Campaign briefs retrieved:',len(d.briefs_by_campaign))
    with (ROOT/'dataset/sample_output.csv').open(encoding='utf-8-sig',newline='') as f:
        refs={r['case_id']:r for r in csv.DictReader(f)}
    with (ROOT/'dataset/sample_marketing_requests.csv').open(encoding='utf-8-sig',newline='') as f:
        requests=list(csv.DictReader(f))
    matches=0
    for r in requests:
        for k in ('budget_usd','secondary_limit_pct','outcome_value_usd','incentive_cost_usd'):
            r[k]=to_float(r[k]) if r[k] else None
        r['as_of_date']=parse_date(r['as_of']);r['decision_deadline_date']=parse_date(r['decision_deadline'])
        p=build_plan(r,d,parse_patterns(r['question'],r['as_of_date'],r['budget_usd']))
        actual=normalized(p['allocations_json']); expected=normalized(json.loads(refs[r['case_id']]['allocations_json']))
        matches+=actual==expected
        if actual!=expected: print('SAMPLE DIFFERENCE',r['case_id'],actual,expected)
    print(f'Official sample allocation matches: {matches}/{len(requests)}')
    assert matches==len(requests)==37
    errors=[]; comparisons=0; funded=0
    scored=load_scored_requests()
    for r in scored:
        patterns=parse_patterns(r['question'],r['as_of_date'],r['budget_usd'])
        p=build_plan(r,d,patterns)
        allocations=p['allocations_json']; budget=r['budget_usd']
        by_pair={(c['ad_variant_id'],c['scope']['scope_id']):c for c in p['_candidates']}
        if abs(sum(a['allocation_usd'] for a in allocations)+p['unallocated_budget_usd']-budget)>1e-7 or p['unallocated_budget_usd']<0:
            errors.append((r['case_id'],'budget'))
        totals=defaultdict(float)
        for a in allocations:
            c=by_pair[(a['ad_variant_id'],a['scope']['scope_id'])]; amount=a['allocation_usd']; totals[a['scope']['scope_id']]+=amount
            if amount<=0 or amount>c['ad_limit_cap']+1e-7 or (c['secondary']['status']!='confirmed' and not c.get('audit_bound',{}).get('authorized')) or c['secondary']['meets_limit'] is not True or c['outcome_status']!='confirmed' or not c['placement_ok']:
                errors.append((r['case_id'],'candidate cap/secondary/settlement gate'))
            if c['ad_row']['campaign_id']!=r['campaign_id'] or c['scope_row']['eligible']!=1:
                errors.append((r['case_id'],'scope/campaign'))
            if patterns['fixed_block'] and (len(allocations)>1 or abs(amount-c['block_amount_usd'])>1e-7):
                errors.append((r['case_id'],'fixed block'))
            if patterns['full_budget_alternative'] and (len(allocations)>1 or abs(amount-budget)>1e-7 or c['projected_net_value_usd']<=0):
                errors.append((r['case_id'],'full budget'))
        for sid,amt in totals.items():
            if amt>float(d.scope_by_id[sid]['max_spend_usd'])+1e-7:errors.append((r['case_id'],'scope aggregate'))
        shared=patterns.get('shared_cap')
        if shared and sum(a['allocation_usd'] for a in allocations if a['ad_variant_id'] in shared['ads'])>shared['amount']+1e-7: errors.append((r['case_id'],'shared cap'))
        comparisons+=sum(c['status']=='analyzed' for c in p['comparisons_json']); funded+=bool(allocations)
        json.dumps({k:v for k,v in p.items() if not k.startswith('_')},allow_nan=False)
    print('Scored deterministic plans tested:',len(scored))
    print('Cases with funded placements:',funded)
    print('Completed comparison objects with arm metrics:',comparisons)
    print('Checked quantitative invariant errors:',len(errors))
    for error in errors:print(error)
    print('API calls: 0 (API client not imported)')
    assert len(scored)==500 and not errors

if __name__=='__main__':main()
