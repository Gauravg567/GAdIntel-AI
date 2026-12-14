"""Final scored agent: exact API-response replay or explicit live execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import OUTPUT_CSV, SCORED_TRACE_PATH, USAGE_REPORT, ensure_runtime_dirs
from .data import load_data, load_scored_requests
from .planner import build_plan
from .text import parse_patterns
from .approval_gate_v3 import verified_index
from .writer import write_output_csv


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(data, requests, report, *, output: Path, trace: Path):
    """Generate all rows from source data and model-run evidence, never from a previous CSV."""
    index, stats = verified_index(data, requests, report)
    plans=[]; events=[]
    for req in requests:
        patterns=parse_patterns(req['question'],req['as_of_date'],req['budget_usd'])
        plan=build_plan(req,data,patterns,approval_index=index)
        plans.append(plan)
        clearance=[]
        for c in plan['_candidates']:
            a=c.get('approval_v3')
            if a:
                clearance.append({'ad_variant_id':c['ad_variant_id'],'scope_id':c['scope']['scope_id'],**a})
        events.append({'event':'scored_case','timestamp_utc':now(),'case_id':req['case_id'],
                       'campaign_id':req['campaign_id'],'as_of':req['as_of'],
                       'candidate_count':len(plan['_candidates']), 'clearances':clearance,
                       'allocations':plan['allocations_json'],'unallocated_budget_usd':plan['unallocated_budget_usd'],
                       'evidence_source_ids':[e['source_id'] for e in plan['evidence_refs_json']],
                       'comparison_ids':[c['comparison_id'] for c in plan['comparisons_json'] if c.get('comparison_id')]})
        json.dumps({k:v for k,v in plan.items() if not k.startswith('_')},allow_nan=False)
    if len(plans)!=len(requests) or len({p['case_id'] for p in plans})!=len(plans):
        raise RuntimeError('Unexpected case count or duplicate case IDs')
    output.parent.mkdir(parents=True,exist_ok=True);trace.parent.mkdir(parents=True,exist_ok=True)
    outtmp=output.with_suffix('.csv.tmp');trtmp=trace.with_suffix('.jsonl.tmp')
    write_output_csv(plans,outtmp)
    with trtmp.open('w',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps({'event':'approval_api_run','timestamp_utc':now(),'report':report,'validated_stats':stats},ensure_ascii=False,allow_nan=False)+'\n')
        for e in events:f.write(json.dumps(e,ensure_ascii=False,allow_nan=False)+'\n')
        f.write(json.dumps({'event':'scored_complete','case_count':len(plans),'output_sha256':fingerprint(outtmp)},ensure_ascii=False)+'\n')
    outtmp.replace(output);trtmp.replace(trace)
    print('Scored cases generated:',len(plans))
    print('Funded cases:',sum(bool(p['allocations_json']) for p in plans))
    print('Validated clearance:',stats['rule_status_counts'])
    print('Output:',output)
    print('Trace:',trace)
    return plans


def usage_report(path, report, *, before_models, after_models, original, replay, count):
    start=report['usage_at_start'];end=report['usage_at_end'];delta=report['new_usage_delta']
    lines=['# Token Usage and Cost Analysis','',f'Run started: {report["started_at"]}',f'Requests in run: {count}',
           f'Execution mode: {"exact response-cache replay" if replay else "live API with cache"}',
           '', '## Final scored generation — incremental usage', '',
           f'- Model calls: {int(delta.get("calls",0))}',f'- Failed model calls: {int(delta.get("failed_calls",0))}',
           f'- Vision model calls succeeded: {int(delta.get("vision_calls",0))}',f'- Vision model calls failed: {int(delta.get("vision_failed_calls",0))}',
           f'- Cached responses served: {int(delta.get("cache_hits",0))}',f'- API attempts: {int(delta.get("api_attempts_used",0))}',
           f'- Input tokens: {int(delta.get("input_tokens",0))}',f'- Output tokens: {int(delta.get("output_tokens",0))}',
           f'- Total tokens: {int(delta.get("total_tokens",0))}',f'- Average new tokens per request: {delta.get("total_tokens",0)/max(count,1):.2f}',
           f'- Estimated known-price new cost: ${delta.get("estimated_cost_usd",0):.4f}',f'- Known-price new cost per request: ${delta.get("estimated_cost_usd",0)/max(count,1):.6f}',
           '', '| Provider | Model | New successful calls | New failed calls | Input tokens | Output tokens | Total tokens | Known-price cost USD |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for model,after in sorted(after_models.items()):
        before=before_models.get(model,{})
        def d(k):return after.get(k,0)-before.get(k,0)
        lines.append(f'| {after["provider"]} | {model} | {d("calls")} | {d("failed_calls")} | {d("input_tokens")} | {d("output_tokens")} | {d("total_tokens")} | {d("estimated_cost_usd"):.4f} |')
    lines+=['','## Model evidence reused in this run','',f'- Successful API/cache batch responses: {sum(b["success"] for b in report["batches"])}',
            f'- Cached batch responses: {sum(b["response_cached"] for b in report["batches"])}',
            '- Models: '+', '.join(sorted({f'{b["provider"]}/{b["model"]}' for b in report['batches']}))]
    if original:
        old=original['new_usage_delta'];lines+=['','### Matched historical render-approval execution','',
          'The preceding run created the exact prompt/image-bound responses replayed here. Its recorded usage is separate from incremental final-run usage.',
          f'- Successful calls: {old["calls"]}; failed attempts: {old["failed_calls"]}; total attempts: {old["api_attempts_used"]}',
          f'- Input tokens: {old["input_tokens"]}; output tokens: {old["output_tokens"]}; total tokens: {old["total_tokens"]}',
          f'- Historical approval tokens per scored request: {old["total_tokens"]/max(count,1):.2f}',
          f'- Historical known-price estimated cost: ${old["estimated_cost_usd"]:.4f}']
    else:
        lines+=['- Exact historical cost attribution unavailable for this replay; do not infer it from the incremental zero.']
    lines+=['','## Cumulative recovery ledger (includes earlier development runs)','',
            f'- Successful calls: {end["calls"]}; failed calls: {end["failed_calls"]}; vision failed attempts: {end["vision_failed_calls"]}',
            f'- Input tokens: {end["input_tokens"]}; output tokens: {end["output_tokens"]}; total tokens: {end["total_tokens"]}',
            f'- Attempts: {end["api_attempts_used"]}/{end["api_attempt_limit"]}',
            '', 'Unknown model rates are excluded from numerical cost estimates. Zero known-price cost is not evidence of free billing. Failed attempts without provider token metadata have unknown usage. Historical failed attempts remain recorded even after successful retries. The final planner uses validated approval observations, not old CSV rows. A missing or uncertain approval is never treated as authorization.']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')


def same_batches(a,b):
    keys=('prompt_sha256','image_sha256','task_ids','model','provider')
    return len(a.get('batches',[]))==len(b.get('batches',[])) and all(
        all(x.get(k)==y.get(k) for k in keys) for x,y in zip(a['batches'],b['batches']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--replay',action='store_true',help='Exact cached response lookup; no network calls')
    mode.add_argument('--live',action='store_true',help='Authorize bounded provider API requests')
    parser.add_argument('--state-dir',type=Path,default=Path.home()/'GAdIntel-V3-State')
    parser.add_argument('--max-attempts',type=int,default=60,help='New state cap only; existing state retains its recorded cap')
    args=parser.parse_args();state_dir=args.state_dir.resolve();state=state_dir/'ai_state.json'
    if args.replay and not state.exists():parser.error('Replay requires the saved V3 recovery state.')
    if args.live and not (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')):parser.error('Set your Gemini key in the environment first.')
    if os.getenv('OPENAI_API_KEY'):parser.error('Clear OPENAI_API_KEY for this Gemini run.')
    limit=int(json.loads(state.read_text(encoding='utf-8'))['attempt_limit']) if state.exists() else args.max_attempts
    if not 1<=limit<=400:parser.error('Invalid attempt cap')
    os.environ.update(GADINTEL_STATE_DIR=str(state_dir),GADINTEL_MAX_API_ATTEMPTS=str(limit),GADINTEL_PROVIDER='gemini',
                      OPENAI_BASE_URL='https://generativelanguage.googleapis.com/v1beta/openai/')
    from . import ai
    from .approval_v3 import collect_views
    from .approval_run_v3 import run_approval_jobs
    initial_hash=fingerprint(state) if state.exists() else None
    if args.replay:
        # Resolve the exact cache namespace, but never create an HTTP client.
        _,base,provider,text,vision=ai.AI_CLIENT._resolve_config()
        ai.AI_CLIENT.provider=provider;ai.AI_CLIENT.base_url=base
        ai.AI_CLIENT.default_text_model=text;ai.AI_CLIENT.default_vision_model=vision
        ai.AI_CLIENT._checked=True;ai.AI_CLIENT._client=None
        ai._API_BUDGET.blocked=True;ai._STATE_PATH=None
    ensure_runtime_dirs();data=load_data();requests=load_scored_requests()
    if len(requests)!=500:raise RuntimeError('Expected 500 scored requests; verify request path.')
    before={k:asdict(v) for k,v in ai.USAGE.by_model.items()}
    views=collect_views(data,requests)
    report=run_approval_jobs(views,ai.AI_CLIENT,ai.USAGE,checkpoint=state_dir/'final_approval_replay.json',progress=lambda s:print(s,flush=True))
    if not any(b.get('success') for b in report['batches']):
        raise RuntimeError('No successful model responses; existing output.csv preserved.')
    if args.replay and (report.get('media_errors') or any(not b['success'] or not b['response_cached'] for b in report['batches'])):
        raise RuntimeError('Exact replay incomplete; existing output.csv preserved. Check model, media, and render environment; no new API calls were made.')
    if args.replay and (report['new_usage_delta']['api_attempts_used']!=0 or fingerprint(state)!=initial_hash):
        raise RuntimeError('Replay changed protected state or attempted API call')
    old_path=Path.home()/'GAdIntel-V3-Approval-Results.json';original=None
    if old_path.exists():
        old=json.loads(old_path.read_text(encoding='utf-8'))
        if old.get('complete') and same_batches(old,report):original=old
    generate(data,requests,report,output=OUTPUT_CSV,trace=SCORED_TRACE_PATH)
    usage_report(USAGE_REPORT,report,before_models=before,after_models={k:asdict(v) for k,v in ai.USAGE.by_model.items()},original=original,replay=args.replay,count=len(requests))
    print('New API attempts:',report['new_usage_delta']['api_attempts_used'])
    print('Cache responses:',report['new_usage_delta']['cache_hits'])
    print('Usage report:',USAGE_REPORT)

if __name__=='__main__':main()
