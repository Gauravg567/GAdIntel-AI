"""Test current clearance integration against genuine model-run artifact. No API or CSV writes."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from gadintel.approval_gate_v3 import verified_index
from gadintel.approval_v3 import extract_rule
from gadintel.data import load_data,load_scored_requests
from gadintel.planner import build_plan
from gadintel.text import parse_patterns
from regression_v3_quantitative import normalized


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path.home()/'GAdIntel-V3-Approval-Results.json')
    args=parser.parse_args()
    data=load_data(); requests=load_scored_requests()
    report=json.loads(args.results.read_text(encoding='utf-8'))
    index,stats=verified_index(data,requests,report)
    print('Validated task bindings:',len(report['decisions']))
    print('Placement bindings:',len(index))
    print('Original model decisions:',report['status_counts'])
    print('Validated clearance decisions:',stats['rule_status_counts'])
    print('Clearance status changes:',stats['status_changes'])
    errors=[]; changes=0; funded=0; prior_funded=0; blocked=0; approved_funded=0; affected=set(); unresolved=[]
    for r in requests:
        patterns=parse_patterns(r['question'],r['as_of_date'],r['budget_usd'])
        baseline=build_plan(r,data,patterns)
        p=build_plan(r,data,patterns,approval_index=index)
        alloc=p['allocations_json']; prior_funded+=bool(baseline['allocations_json']);funded+=bool(alloc)
        changes+=normalized(baseline['allocations_json'])!=normalized(alloc)
        cands={(c['ad_variant_id'],c['scope']['scope_id']):c for c in p['_candidates']}
        if abs(sum(a['allocation_usd'] for a in alloc)+p['unallocated_budget_usd']-r['budget_usd'])>1e-7 or p['unallocated_budget_usd']<0:errors.append((r['case_id'],'budget'))
        totals=defaultdict(float)
        for a in alloc:
            key=(a['ad_variant_id'],a['scope']['scope_id']); c=cands[key]; amount=a['allocation_usd']; totals[key[1]]+=amount
            if amount<=0 or amount>c['ad_limit_cap']+1e-7 or (c['secondary']['status']!='confirmed' and not c.get('audit_bound',{}).get('authorized')) or c['secondary']['meets_limit'] is not True or c['outcome_status']!='confirmed' or not c['placement_ok']:
                errors.append((r['case_id'],'quantitative/placement gate',key))
            if c['ad_row']['campaign_id']!=r['campaign_id'] or c['scope_row']['eligible']!=1:errors.append((r['case_id'],'scope/campaign'))
            if extract_rule(r,c):
                if c.get('approval_v3',{}).get('status')!='approved':errors.append((r['case_id'],'unsupported clearance',key))
                else:approved_funded+=1
            if patterns['fixed_block'] and (len(alloc)>1 or abs(amount-c['block_amount_usd'])>1e-7):errors.append((r['case_id'],'fixed block'))
            if patterns['full_budget_alternative'] and (len(alloc)>1 or abs(amount-r['budget_usd'])>1e-7 or c['projected_net_value_usd']<=0):errors.append((r['case_id'],'full budget'))
        for sid,amount in totals.items():
            if amount>float(data.scope_by_id[sid]['max_spend_usd'])+1e-7:errors.append((r['case_id'],'scope aggregate'))
        shared=patterns.get('shared_cap')
        if shared and sum(a['allocation_usd'] for a in alloc if a['ad_variant_id'] in shared['ads'])>shared['amount']+1e-7:errors.append((r['case_id'],'shared cap'))
        for a in baseline['allocations_json']:
            key=(a['ad_variant_id'],a['scope']['scope_id']); c=cands[key]
            if c.get('approval_v3',{}).get('status') in {'unknown','rejected'}:
                blocked+=1;affected.add(r['case_id'])
        for c in p['_candidates']:
            a=c.get('approval_v3',{})
            if a.get('status')=='unknown' and a.get('task_id'):
                unresolved.append({'case_id':r['case_id'],'ad_id':c['ad_variant_id'],'scope_id':c['scope']['scope_id'],'task_id':a['task_id'],'reason':a['reason'],'potentially_fundable':c['scope_cap']>0 and c['ad_limit_cap']>0 and c['secondary'].get('meets_limit') is True and c['outcome_status']=='confirmed'})
        json.dumps({k:v for k,v in p.items() if not k.startswith('_')},allow_nan=False)
    print('Scored plans tested:',len(requests))
    print('Funded cases before/after clearance:',prior_funded,'/',funded)
    print('Cases with changed allocations:',changes)
    print('Prior funded placements blocked by clearance:',blocked,'across',len(affected),'cases')
    print('Funded placements with validated targeted clearance:',approved_funded)
    print('Unresolved task placements:')
    for item in unresolved:print(json.dumps(item,ensure_ascii=False))
    print('Checked invariant errors:',len(errors))
    for err in errors:print(err)
    print('API calls: 0 (API client not imported)')
    assert len(requests)==500 and not errors and 'gadintel.ai' not in sys.modules

if __name__=='__main__':main()
