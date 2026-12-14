"""Read-only V3 visual-evidence preflight. Never sends a model request.

Run from the checkout. Produces a diagnostic export outside the repository;
not a submission artifact, and not a placement approval or model result.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
# Do not restore or persist the live AI state from imported modules.
STATE = Path(os.environ.get('GADINTEL_STATE_DIR') or r'C:\GAdIntel-Recovery-State') / 'ai_state.json'
os.environ['GADINTEL_STATE_DIR'] = ''
from gadintel.ai import AI
from gadintel.data import load_data, load_scored_requests, parse_date, to_float
from gadintel.metrics import build_candidates
from gadintel.text import parse_patterns
from gadintel.media import get_media_images, DEFAULT_MEDIA_SYSTEM
from gadintel.phase3b import parse_approval_requirement, _generic_visual_prompt


def deny_network(*args, **kwargs):
    raise AssertionError('Diagnostic must never initialize a model client')

AI._get_client = deny_network

# Triage only, not eligibility judgments. Include explicit signed asset rules
# even when V1's question-only approval parser did not recognize them.
LIMIT_RULE = re.compile(r'signed trafficking|placement sign.off|cleared render|artwork must|approved presentation|placement requires|placement must|storefront photo|show a working pickup.time|artwork is excluded|swipe inventory|talent window for the live|served cocoa|provider.monitoring follow.up', re.I)
QUESTION_RULE = re.compile(r'placement approval|placement review|signed (?:creative|placement|storefront|conditions)|production rule|production is locked|inventory (?:note|requirement|reservation)|actual (?:art|clips|product image|shoe still)|what can go live|what must be displayed|actual(?:ly)? (?:ran|played)|served window|approved context', re.I)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lookup_legacy(ad, state, images):
    if not images:
        return []
    cache = state['responses']
    usage = state['usage']
    key_builder = AI()
    key_builder.provider = usage['provider']
    key_builder.base_url = usage['base_url']
    models = sorted({x['model'] for x in cache.values() if x.get('ok') and x.get('modality') == 'vision' and x.get('visual_inspection') and not x.get('fallback')})
    matches = []
    # Exact legacy input hash. A successful visual result may have been saved
    # under either policy mode; no metadata-only result is accepted.
    for model in models:
        for required, fallback in ((True, False), (False, True), (False, False)):
            key = key_builder._cache_key(system=DEFAULT_MEDIA_SYSTEM, user=_generic_visual_prompt(ad), images=images, model=model, max_tokens=1200, temperature=0.0, require_visual=required, allow_text_fallback=fallback)
            r = cache.get(key)
            if r and r.get('ok') is True and r.get('modality') == 'vision' and r.get('visual_inspection') is True and not r.get('fallback') and isinstance(r.get('data'), dict):
                matches.append({'cache_key':key, 'model':r['model'], 'provider':r.get('provider'), 'require_visual':required, 'allow_text_fallback':fallback, 'images_sent':len(images), 'input_image_hashes':[sha(x.encode('utf-8')) for x in images], 'data':r['data']})
    return matches


def samples():
    with (ROOT/'dataset/sample_marketing_requests.csv').open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('budget_usd','secondary_limit_pct','outcome_value_usd','incentive_cost_usd'):
            r[k]=to_float(r[k]) if r[k] else None
        r['as_of_date']=parse_date(r['as_of']); r['decision_deadline_date']=parse_date(r['decision_deadline'])
    return rows


def select_candidates(data, requests):
    chosen=[]
    for r in requests:
        p=parse_patterns(r['question'],r['as_of_date'],r['budget_usd'])
        approval=parse_approval_requirement(r['question'])
        for c in build_candidates(r,data,p):
            reason=c.get('ad_limit_reason') or ''
            if not (approval.raw or p.get('placement_approval_cue') or LIMIT_RULE.search(reason) or QUESTION_RULE.search(r['question'])):
                continue
            # Retain candidate alternatives even if legacy keyword matching
            # rejected them. The actual approval stage must decide later.
            if c['scope_cap']<=0 or c['ad_limit_cap']<=0 or c['secondary'].get('meets_limit') is not True or c['secondary'].get('status')!='confirmed' or c['outcome_status']!='confirmed' or not c['qualifying_outcomes'] or c['spend_usd']<=0:
                continue
            segs=[]
            for did in c['delivery_ids']:
                segs.extend(s for s in data.segments_by_delivery.get(did,[]) if parse_date(s.get('reported_on')) is not None and parse_date(s.get('reported_on'))<=r['as_of_date'])
            chosen.append({'case_id':r['case_id'],'campaign_id':r['campaign_id'],'as_of':r['as_of'],'question':r['question'],'ad_id':c['ad_variant_id'],'scope_id':c['scope']['scope_id'],'scope':c['scope_row'],'ad_limit_id':c['ad_limit_id'],'ad_limit_reason':reason,'legacy_approval_requirement':approval.raw,'legacy_placement_ok':c['placement_ok'],'scope_cap':c['scope_cap'],'ad_limit_cap':c['ad_limit_cap'] if c['ad_limit_cap']!=float('inf') else None,'primary':c['primary'],'secondary':c['secondary'],'delivery_ids':c['delivery_ids'],'video_segments':segs})
    return chosen


def main():
    if not STATE.is_file():
        raise SystemExit(f'Recovery state not found: {STATE}. No files modified.')
    before=sha(STATE.read_bytes())
    state=json.loads(STATE.read_text(encoding='utf-8'))
    if state.get('version')!=1 or not isinstance(state.get('responses'),dict):
        raise SystemExit('Unexpected recovery-state format; no files modified.')
    data=load_data()
    requests=load_scored_requests()+samples()
    candidates=select_candidates(data,requests)
    ids=sorted({r['ad_id'] for r in candidates})
    assets={}
    counts=Counter()
    for i, aid in enumerate(ids,1):
        ad=data.ads[aid]
        raw=str(ad.get('media_path') or '')
        images=get_media_images(ad) if raw.strip() else []
        matches=lookup_legacy(ad,state,images)
        status='no_media' if not raw.strip() else 'media_unavailable' if not images else 'exact_visual_cache_hit' if matches else 'no_exact_visual_cache_hit'
        counts[status]+=1
        assets[aid]={'ad':ad,'status':status,'legacy_images_count':len(images),'legacy_matches':matches}
        if i%10==0 or i==len(ids): print(f'Checked {i}/{len(ids)} candidate ads; exact visual cache hits: {counts["exact_visual_cache_hit"]}',flush=True)
    assert sha(STATE.read_bytes())==before, 'Recovery state changed unexpectedly'
    out=Path.home()/'GAdIntel-V3-Visual-Diagnostics.json'
    payload={'note':'Read-only triage and exact legacy cache lookup; not an approval decision. Successful full-asset inspections may not establish a served crop or playback window. No model calls made.','recovery_state_sha256':before,'saved_attempts':state.get('attempts_used'),'saved_attempt_limit':state.get('attempt_limit'),'saved_response_count':len(state['responses']),'settings':{k:os.getenv(k,v) for k,v in {'GADINTEL_MAX_IMAGES_PER_CASE':'2','GADINTEL_VIDEO_FRAMES':'2','GADINTEL_MAX_IMAGE_DIMENSION':'768','GADINTEL_JPEG_QUALITY':'80'}.items()},'candidate_count':len(candidates),'case_count':len({r['case_id'] for r in candidates}),'asset_counts':dict(counts),'assets':assets,'candidates':candidates}
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Candidate placements:',len(candidates))
    print('Cases requiring review:',payload['case_count'])
    print('Unique ads:',len(ids))
    print('Asset status counts:',dict(counts))
    print('Saved API attempts:',state.get('attempts_used'),'/',state.get('attempt_limit'))
    print('Recovery state unchanged: YES')
    print('API calls: 0 (model client initialization blocked)')
    print('Diagnostic file:',out)

if __name__=='__main__': main()
