"""Audit the generated scored CSV against the release records and recorded model run.

No model calls and no modifications to the scored CSV. The quantitative evidence
functions are reused for recomputation; the budget, scope, source, trace and
schema checks below are separate from the allocator. A PASS is not a judge score.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gadintel.config import OUTPUT_CSV, SCORED_TRACE_PATH, EVALUATION_MD_PATH, USAGE_REPORT
from gadintel.data import load_data,load_scored_requests,parse_date
from gadintel.metrics import build_candidates,compute_outcome_evidence,compute_secondary_evidence
from gadintel.approval_gate_v3 import verified_index
from gadintel.approval_v3 import extract_rule
from gadintel.text import parse_patterns
from gadintel.writer import HEADER
from gadintel.reasoning_v3 import apply_bounded_audit, conditional_target


def pair(a):return a['ad_variant_id'],a['scope']['scope_id']
def close(a,b):return a is None and b is None or isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7)
def load_array(row,k):
    v=json.loads(row[k]);assert isinstance(v,list) and all(isinstance(x,dict) for x in v),k
    return v


def audit(output=OUTPUT_CSV,trace=SCORED_TRACE_PATH,report_path=EVALUATION_MD_PATH):
    data=load_data();requests=load_scored_requests();by_case={r['case_id']:r for r in requests}
    events=[json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines() if line.strip()]
    model_runs=[e['report'] for e in events if e['event']=='approval_api_run']
    if len(model_runs)!=1:raise ValueError('Expected one recorded approval run')
    report=model_runs[0];index,stats=verified_index(data,requests,report)
    case_trace={e['case_id']:e for e in events if e['event']=='scored_case'}
    with output.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);rows=list(reader);header=reader.fieldnames
    raw=output.read_bytes();global_errors=[]
    if header!=HEADER:global_errors.append('Header differs from contract')
    if b'\r\n' in raw:global_errors.append('CSV is not LF-only')
    if len(rows)!=len(requests) or Counter(r['case_id'] for r in rows)!=Counter(by_case.keys()):global_errors.append('Missing, extra or duplicate case IDs')
    if set(case_trace)!=set(by_case) or sum(e['event']=='scored_case' for e in events)!=len(requests):global_errors.append('Scored trace coverage differs')
    terminal=[e for e in events if e['event']=='scored_complete']
    if len(terminal)!=1 or terminal[0]['output_sha256']!=hashlib.sha256(raw).hexdigest():global_errors.append('Output fingerprint differs from scored trace')
    if not report.get('batches') or not any(b.get('success') for b in report['batches']):global_errors.append('No successful genuine model evidence in recorded run')
    if output == OUTPUT_CSV:
        if not USAGE_REPORT.is_file():global_errors.append('Missing final-run usage report')
        else:
            usage=USAGE_REPORT.read_text(encoding='utf-8')
            delta=report.get('new_usage_delta',{})
            for label,key in [('Model calls','calls'),('Failed model calls','failed_calls'),('Input tokens','input_tokens'),('Output tokens','output_tokens'),('Total tokens','total_tokens'),('Cached responses served','cache_hits'),('API attempts','api_attempts_used')]:
                if f'- {label}: {int(delta.get(key,0))}\n' not in usage:global_errors.append(f'Final-run usage mismatch: {label}')
    source={**data.ads,**data.scope_by_id,**data.delivery_by_id,**data.outcome_by_id,**data.secondary_by_id,**data.ad_limit_by_id,**data.segment_by_id,**data.briefs_by_campaign,**data.ab_tests_by_comparison,**by_case}
    verdicts=[];counts=Counter();by_row={r['case_id']:r for r in rows}
    for req in requests:
        cid=req['case_id'];errors=[];warnings=[];steps=[];row=by_row.get(cid)
        if row is None:
            counts['FAIL']+=1;verdicts.append(f'- **FAIL {cid}** — missing scored record.');continue
        try:
            a,m,c,x,e=(load_array(row,k) for k in ('allocations_json','decision_metrics_json','creative_recommendations_json','comparisons_json','evidence_refs_json'))
            refs={i['source_id'] for i in e};cutoff=req['as_of_date'];patterns=parse_patterns(req['question'],cutoff,req['budget_usd'])
            candidates=build_candidates(req,data,patterns);apply_bounded_audit(req,data,candidates)
            cand={pair(z):z for z in candidates}
            metric={pair(z):z for z in m};total=0.;scope_spend=defaultdict(float);funded=set()
            if len(metric)!=len(m):errors.append('Duplicate metric placements')
            if not row['rationale'].strip():errors.append('Missing rationale')
            if req['campaign_id'] not in refs:errors.append('Campaign brief not cited')
            for z in e:
                sid=z['source_id'];record=source.get(sid)
                if record is None:errors.append(f'Unknown evidence ID {sid}');continue
                if not isinstance(z.get('detail'),str) or not z['detail'].strip():errors.append(f'Empty evidence detail {sid}')
                records=record if isinstance(record,list) else [record]
                if any(parse_date(s.get(k)) and parse_date(s.get(k))>cutoff for s in records for k in ('reported_on','effective_on','delivery_date')):errors.append(f'Future evidence {sid}')
            for key,z in metric.items():
                base=cand.get(key)
                if base is None:errors.append(f'Metric outside eligible candidate scope {key}');continue
                for t in ('primary','secondary'):
                    if not {'name','unit','status','value'}<=z[t].keys():errors.append(f'Missing {t} schema fields {key}')
                s=z['secondary'];expected=base['secondary'] if base.get('audit_bound') else compute_secondary_evidence(req,data,base['delivery_ids'],cutoff)
                if base.get('audit_bound') and s.get('audit_bound')!=base['audit_bound']:errors.append(f'Bound metadata differs from source handoff {key}')
                if any(s.get(k)!=expected.get(k) for k in ('name','status','operator','limit','meets_limit','numerator','denominator')) or not close(s.get('value'),expected.get('value')):errors.append(f'Secondary differs from source snapshots {key}')
                if z['primary']['status']!='projected' and (z['primary']['status']!=base['primary']['status'] or not close(z['primary']['value'],base['primary']['value'])):errors.append(f'Primary differs from source snapshots {key}')
            for z in a:
                key=pair(z);aid,sid=key;amount=z['allocation_usd'];base=cand.get(key)
                if key in funded:errors.append(f'Duplicate allocation {key}')
                funded.add(key)
                if not isinstance(amount,(int,float)) or not math.isfinite(amount) or amount<=0:errors.append(f'Invalid allocation {key}');continue
                total+=amount;scope_spend[sid]+=amount
                if base is None or key not in metric:errors.append(f'Unsupported placement {key}');continue
                if base['ad_row']['ad_source']!='campaign' or base['ad_row']['campaign_id']!=req['campaign_id'] or base['scope_row']['eligible']!=1:errors.append(f'Ineligible ad or scope {key}')
                if amount>base['ad_limit_cap']+1e-7:errors.append(f'Ad or capacity cap exceeded {key}')
                if base['outcome_status']!='confirmed' or (base['secondary']['status']!='confirmed' and not base.get('audit_bound',{}).get('authorized')) or base['secondary']['meets_limit'] is not True:errors.append(f'Unsettled or failed guardrail {key}')
                if base.get('extra_audit') and base['extra_audit'].get('meets_limit') is not True:errors.append(f'Failed independent safety audit {key}')
                if extract_rule(req,base):
                    clearance=index.get((cid,*key),{})
                    if clearance.get('status')!='approved':errors.append(f'No validated clearance {key}')
                    if clearance.get('basis')=='render_model' and not clearance.get('visual_inspection'):errors.append(f'Visual clearance without supported panel {key}')
                elif not base['placement_ok']:errors.append(f'Placement condition failed {key}')
                if aid not in refs or sid not in refs:errors.append(f'Missing funded placement citations {key}')
                prim=metric[key]['primary']
                if patterns['fixed_block'] and (len(a)!=1 or not close(amount,prim.get('block_amount_usd')) or prim.get('status')!='projected'):errors.append('Fixed-block contract')
                if patterns['full_budget_alternative'] and (len(a)!=1 or not close(amount,req['budget_usd']) or prim.get('status')!='projected' or (prim.get('value') or 0)<=0):errors.append('Full-budget alternative contract')
            for sid,amt in scope_spend.items():
                if amt>float(data.scope_by_id[sid]['max_spend_usd'])+1e-7:errors.append(f'Shared scope cap exceeded {sid}')
            shared=patterns.get('shared_cap')
            if shared and sum(z['allocation_usd'] for z in a if z['ad_variant_id'] in shared['ads'])>shared['amount']+1e-7:errors.append('Signed shared ad cap exceeded')
            remaining=float(row['unallocated_budget_usd'])
            if remaining<0 or not close(total+remaining,req['budget_usd']):errors.append('Budget reconciliation failed')
            tr=case_trace.get(cid,{})
            if tr.get('allocations')!=a or not close(tr.get('unallocated_budget_usd'),remaining) or tr.get('as_of')!=req['as_of'] or set(tr.get('evidence_source_ids',[]))!=refs:errors.append('Scored trace disagrees with CSV')
            for comp in x:
                if any(not isinstance(comp.get(k),list) or not all(isinstance(v,str) for v in comp[k]) for k in ('arms','varied','held_fixed')):errors.append('Malformed comparison lists');continue
                if comp['status']=='analyzed':
                    records=data.ab_tests_by_comparison.get(comp['comparison_id'],[])
                    if set(comp['arms'])!={r['arm_id'] for r in records} or len(comp.get('arm_results',[]))!=len(comp['arms']):errors.append('Completed test arm coverage')
                    for arm in comp.get('arm_results',[]):
                        ids=list(dict.fromkeys(r['delivery_id'] for r in records if r['arm_id']==arm['arm_id']))
                        expected=compute_outcome_evidence(req,data,ids,cutoff);sec=compute_secondary_evidence(req,data,ids,cutoff)
                        if set(ids)!=set(arm['delivery_ids']) or not close(arm['spend_usd'],expected['spend_usd']) or arm['qualifying_outcomes']!=expected['qualifying_outcomes'] or not close(arm['secondary']['value'],sec['value']):errors.append('Completed arm metric mismatch')
                elif comp['status']=='proposed':
                    if comp.get('comparison_id') is not None or not comp.get('decision_rule'):errors.append('Malformed proposed test')
                    if 'estimated_cost_usd' in comp and (not close(comp.get('available_for_test_usd'),remaining) or comp.get('fits_budget')!=(comp['estimated_cost_usd']<=remaining+1e-9)):errors.append('Test budget mismatch')
                    if any(v.casefold() in {u.casefold() for u in comp['held_fixed']} for v in comp['varied']):warnings.append('Proposed test may vary a held-fixed element')
                else:errors.append('Unsupported comparison status')
            conditional,target=conditional_target(req,candidates)
            if conditional and target is None and any(z['status']=='proposed' for z in x):errors.append('Proposed test before confirmed zero')
            for rec in c:
                if not {'ad_variant_id','element','proposed_change','reference'}<=rec.keys():errors.append('Malformed creative recommendation')
                if rec.get('source_id') and rec['source_id'] not in refs:errors.append('Creative recommendation source missing')
                if rec.get('element')=='opening shot' and rec.get('source_id') in data.segment_by_id and not any(z.get('visual_inspection') for z in tr.get('clearances',[]) if z['ad_variant_id']==rec.get('ad_variant_id')):warnings.append('Segment engagement supports a test; actual scene not independently established')
            unknown=[z for z in tr.get('clearances',[]) if z['status']=='unknown']
            if unknown:warnings.append(f'{len(unknown)} unresolved placement clearance(s); not approved for funding')
            if patterns.get('result_deadline') and any(z['status']=='proposed' for z in x):warnings.append('Test timing uses planner estimate; verify delivery and reporting assumptions')
            steps.append(f'{len(refs)} source IDs; {len(m)} candidate metrics; {len(a)} funded placements (${total:.2f}); ${remaining:.2f} unallocated; {len(x)} comparisons')
        except (ValueError,KeyError,TypeError,AssertionError) as exc:errors.append(f'Malformed row or missing audit input: {type(exc).__name__}: {exc}')
        status='FAIL' if errors else 'WARN' if warnings else 'PASS';counts[status]+=1
        verdicts.append(f'- **{status} {cid}** — '+('; '.join(steps+errors+list(dict.fromkeys(warnings))) or 'Checked source/metric/constraint invariants.'))
    lines=['# GAdIntel V3 scored evaluation','',f'Requests: {len(requests)}',f'PASS: {counts["PASS"]}; WARN: {counts["WARN"]}; FAIL: {counts["FAIL"]}',f'Global errors: {len(global_errors)}','',*global_errors,'','This is a local invariant audit, not an official score. Quantitative evidence is recomputed from SQLite with the agent evidence functions; allocation and trace checks are separate. The audit validates model provenance and clearance bindings, not the truth of every visual observation or every natural-language conclusion. Warnings remain visible.','',*verdicts]
    report_path.parent.mkdir(parents=True,exist_ok=True);report_path.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print('Case verdicts:',dict(counts));print('Global errors:',len(global_errors));print('Evaluation:',report_path)
    for err in global_errors:print(err)
    return int(bool(global_errors or counts['FAIL']))

if __name__=='__main__':sys.exit(audit())
